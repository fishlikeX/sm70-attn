// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright 2026 the llama.cpp authors
//
// sm70-attn port adapter for the 1CatRT D=256 prefill kernel
// (sm70-1cat-d256-prefill-kernel.cuh, LicenseRef-MITNC-1.0, see
// sm70-1cat-LICENSE.txt / sm70-1cat-NOTICE.txt).
//
// The 1CatRT kernel consumes a paged-attention descriptor: per-sequence
// block_table, seq_lens and query_start_loc. ggml flash-attn hands us dense
// views, so this adapter synthesizes that metadata on the device:
//   block_size = 1, block_table = [0, 1, ...], num_seqs = 1,
//   query_start_loc = {0, q_len}, seq_lens[0] = live key count.
// The live count is probed from the last mask row (same monotone probe as
// fattn-sm70-d256-kernel.cuh: mask->ne[0] is padded up to the graph
// template quantum, trailing entries are -inf).
//
// Engine gate: LLAMA_SM70_D256_ENGINE=1cat-bm96 (or "1cat").
// Default off: the existing fattn-sm70-d256.cu Split-D engine is used.

#include "common.cuh"
#include "fattn-common.cuh"
#include "sm70-1cat-d256-prefill-kernel.cuh"

#include <cstdlib>
#include <cstring>

#define SM70_1CAT_BM96_D 256
#define SM70_1CAT_BM96_THREADS 384

static size_t sm70_1cat_bm96_align128(const size_t n) {
    return (n + 127u) & ~static_cast<size_t>(127u);
}

static bool sm70_1cat_bm96_engine_enabled() {
    static const bool on = [] {
        const char * e = getenv("LLAMA_SM70_D256_ENGINE");
        return e != nullptr && (strcmp(e, "1cat-bm96") == 0 || strcmp(e, "1cat") == 0);
    }();
    return on;
}

// 1CatRT kernels address KV through the paged ABI with a fixed layout of
// [token][kv_head][256] halves (block_size=1 + identity block_table below).
// Native f16 KV cache views match that layout; q4_0/q8_0 caches are staged
// into the same layout by to_fp16_nc (the stock f16 mirror).
static bool sm70_1cat_bm96_kv_layout_ok(const ggml_tensor * K, const ggml_tensor * V) {
    const int64_t hkv = K->ne[2];
    auto ok_one = [&](const ggml_tensor * t) -> bool {
        if (t->type == GGML_TYPE_F16) {
            return t->nb[0] == sizeof(half)
                && t->nb[1] == (size_t) hkv * SM70_1CAT_BM96_D * sizeof(half)
                && t->nb[2] == (size_t) SM70_1CAT_BM96_D * sizeof(half);
        }
        return t->type == GGML_TYPE_Q4_0 || t->type == GGML_TYPE_Q8_0;
    };
    return ok_one(K) && ok_one(V);
}

struct Sm70_1catBm96Scratch {
    size_t f16_bytes;
    size_t q_bytes;
    size_t out_bytes;
    size_t meta_bytes;
    size_t total_extra;
};

static Sm70_1catBm96Scratch sm70_1cat_bm96_plan(const ggml_tensor * dst) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    const bool V_is_K_view = V->view_src &&
        (V->view_src == K || (V->view_src == K->view_src && V->view_offs == K->view_offs));
    const bool need_f16_K = K->type != GGML_TYPE_F16;
    const bool need_f16_V = !(V_is_K_view && K->type == GGML_TYPE_F16) && V->type != GGML_TYPE_F16;
    const ggml_cuda_flash_attn_ext_f16_extra_data f16_extra =
        ggml_cuda_flash_attn_ext_get_f16_extra_data(dst, need_f16_K, need_f16_V);

    const uintptr_t base = (uintptr_t) dst->data + ggml_nbytes(dst);

    Sm70_1catBm96Scratch s{};
    s.f16_bytes = sm70_1cat_bm96_align128((size_t) (f16_extra.end - base));
    const size_t q_bytes = (size_t) Q->ne[1] * (size_t) Q->ne[2] * SM70_1CAT_BM96_D * sizeof(half);
    s.q_bytes   = sm70_1cat_bm96_align128(q_bytes);
    s.out_bytes = s.q_bytes;
    // block_table[mask->ne[0]] + seq_lens[1] + query_start_loc[2]
    s.meta_bytes = sm70_1cat_bm96_align128(((size_t) mask->ne[0] + 4u) * sizeof(int32_t));
    s.total_extra = s.f16_bytes + s.q_bytes + s.out_bytes + s.meta_bytes;
    return s;
}

bool ggml_cuda_sm70_1cat_supported(int cc, const ggml_tensor * dst) {
    if (!sm70_1cat_bm96_engine_enabled()) {
        return false;
    }
    if (cc != GGML_CUDA_CC_VOLTA) {
        return false;
    }
    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    if (!Q || !K || !V || !mask) {
        return false;
    }
    if (Q->type != GGML_TYPE_F32) {
        return false;
    }
    if (Q->ne[0] != SM70_1CAT_BM96_D || K->ne[0] != SM70_1CAT_BM96_D || V->ne[0] != SM70_1CAT_BM96_D) {
        return false;
    }
    if (Q->ne[1] < 256) { // prefill only; decode/MTP/small batches stay on stock
        return false;
    }
    if (mask->type != GGML_TYPE_F16 || mask->ne[3] != 1) {
        return false;
    }
    if (Q->ne[3] != 1 || K->ne[3] != 1 || V->ne[3] != 1) {
        return false;
    }
    if (Q->ne[2] % K->ne[2] != 0) {
        return false;
    }
    if (Q->ne[1] > mask->ne[0]) { // kv_len (mask->ne[0]) must cover q_len
        return false;
    }
    if (K->ne[1] < mask->ne[0] || V->ne[1] < mask->ne[0]) {
        return false;
    }
    if (!sm70_1cat_bm96_kv_layout_ok(K, V)) {
        return false;
    }
    return true;
}

size_t ggml_cuda_sm70_1cat_alloc_size(const ggml_tensor * dst) {
    const Sm70_1catBm96Scratch s = sm70_1cat_bm96_plan(dst);
    return ggml_nbytes(dst) + s.total_extra;
}

// Parity with fattn-sm70-d256.cu: dequant q4_0/q8_0 K/V into the stock f16
// extra buffers with the same to_fp16 / to_fp16_nc code paths.
static void sm70_1cat_bm96_dequant_kv(
        ggml_tensor * K, ggml_tensor * V,
        const ggml_cuda_flash_attn_ext_f16_extra_data & f16_extra,
        const bool V_is_K_view, cudaStream_t stream) {
    if (K->type != GGML_TYPE_F16) {
        const char * K_data = (const char *) K->data;
        half * K_f16 = (half *) f16_extra.K;
        GGML_ASSERT(f16_extra.K != 0);
        if (ggml_is_contiguously_allocated(K)) {
            to_fp16_cuda_t to_fp16 = ggml_get_to_fp16_cuda(K->type);
            to_fp16(K_data, K_f16, ggml_nelements(K), stream);
        } else {
            const size_t ts = ggml_type_size(K->type);
            to_fp16_nc_cuda_t to_fp16 = ggml_get_to_fp16_nc_cuda(K->type);
            to_fp16(K_data, K_f16, K->ne[0], K->ne[1], K->ne[2], K->ne[3],
                    K->nb[1] / ts, K->nb[2] / ts, K->nb[3] / ts, stream);
        }
    }
    if (!V_is_K_view && V->type != GGML_TYPE_F16) {
        const char * V_data = (const char *) V->data;
        half * V_f16 = (half *) f16_extra.V;
        GGML_ASSERT(f16_extra.V != 0);
        if (ggml_is_contiguously_allocated(V)) {
            to_fp16_cuda_t to_fp16 = ggml_get_to_fp16_cuda(V->type);
            to_fp16(V_data, V_f16, ggml_nelements(V), stream);
        } else {
            const size_t ts = ggml_type_size(V->type);
            to_fp16_nc_cuda_t to_fp16 = ggml_get_to_fp16_nc_cuda(V->type);
            to_fp16(V_data, V_f16, V->ne[0], V->ne[1], V->ne[2], V->ne[3],
                    V->nb[1] / ts, V->nb[2] / ts, V->nb[3] / ts, stream);
        }
    }
}

// ggml Q f32 [D, q_len, heads, 1] -> 1CatRT q f16 [token][head][256].
// grid = (q_len, heads), block = 128 (one float2/half2 per thread).
__global__ void sm70_1cat_bm96_stage_q_kernel(
        const float2 * __restrict__ src, half2 * __restrict__ dst,
        const int heads, const int64_t src_row, const int64_t src_head) {
    const int r = (int) blockIdx.x;
    const int h = (int) blockIdx.y;
    const float2 v = src[threadIdx.x + (int64_t) r * src_row + (int64_t) h * src_head];
    dst[((int64_t) r * heads + (int64_t) h) * 128 + threadIdx.x] = __float22half2_rn(v);
}

// Synthesize paged metadata for the single-sequence ggml case: block_size=1
// identity block_table over mask->ne[0] columns, seq_lens[0] = live key count
// probed from the last query row's mask, query_start_loc = {0, q_len}.
__global__ void sm70_1cat_bm96_prep_meta_kernel(
        const half * __restrict__ mask_last_q, const int kv_pad, const int q_len,
        int32_t * __restrict__ block_table, int32_t * __restrict__ seq_lens,
        int32_t * __restrict__ qsl) {
    for (int i = (int) threadIdx.x; i < kv_pad; i += (int) blockDim.x) {
        block_table[i] = i;
    }
    if (threadIdx.x == 0) {
        int lo = 0;
        int hi = kv_pad;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (__half2float(mask_last_q[mid]) > -30000.0f) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        seq_lens[0] = lo;
        qsl[0] = 0;
        qsl[1] = q_len;
    }
}

// 1CatRT f16 output [token][head][256] -> ggml f32 [D, heads, q_len].
// grid = (q_len, heads), block = 128 (one half2 -> float2 per thread).
__global__ void sm70_1cat_bm96_scatter_kernel(
        const half2 * __restrict__ src, float2 * __restrict__ dst,
        const int heads, const int64_t dst_row, const int64_t dst_head) {
    const int r = (int) blockIdx.x;
    const int h = (int) blockIdx.y;
    const int64_t si = ((int64_t) r * heads + (int64_t) h) * 128 + threadIdx.x;
    dst[threadIdx.x + (int64_t) r * dst_row + (int64_t) h * dst_head] = __half22float2(src[si]);
}

void ggml_cuda_flash_attn_ext_sm70_1cat(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    const int hkv     = (int) K->ne[2];
    const int gqa     = (int) (Q->ne[2] / K->ne[2]);
    const int q_len   = (int) Q->ne[1];
    const int heads_q = (int) Q->ne[2];
    const int kv_pad  = (int) mask->ne[0];

    float scale = 1.0f;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));

    cudaStream_t stream = ctx.stream();

    const Sm70_1catBm96Scratch s = sm70_1cat_bm96_plan(dst);
    char * base = (char *) dst->data + ggml_nbytes(dst);

    const bool V_is_K_view = V->view_src &&
        (V->view_src == K || (V->view_src == K->view_src && V->view_offs == K->view_offs));
    const bool need_f16_K = K->type != GGML_TYPE_F16;
    const bool need_f16_V = !(V_is_K_view && K->type == GGML_TYPE_F16) && V->type != GGML_TYPE_F16;
    const ggml_cuda_flash_attn_ext_f16_extra_data f16_extra =
        ggml_cuda_flash_attn_ext_get_f16_extra_data(dst, need_f16_K, need_f16_V);
    sm70_1cat_bm96_dequant_kv((ggml_tensor *) K, (ggml_tensor *) V, f16_extra, V_is_K_view, stream);

    const half * K_h2 = (K->type == GGML_TYPE_F16) ? (const half *) K->data : (const half *) f16_extra.K;
    const half * V_h2 = (V->type == GGML_TYPE_F16) ? (const half *) V->data
                        : (V_is_K_view ? K_h2 : (const half *) f16_extra.V);

    char * cur = base + s.f16_bytes;
    half * Qs_f16 = (half *) cur; cur += s.q_bytes;
    half * Os_f16 = (half *) cur; cur += s.out_bytes;
    int32_t * meta = (int32_t *) cur;
    int32_t * block_table = meta;       // [kv_pad]
    int32_t * seq_lens    = meta + kv_pad; // [1]
    int32_t * qsl         = seq_lens + 1;  // [2]

    // Stage Q: ggml f32 [D, q_len, heads, 1] -> 1CatRT f16 [token][head][D].
    {
        const dim3 grid((unsigned) q_len, (unsigned) heads_q);
        sm70_1cat_bm96_stage_q_kernel<<<grid, 128, 0, stream>>>(
            (const float2 *) Q->data, (half2 *) Qs_f16, heads_q,
            Q->nb[1] / 8, Q->nb[2] / 8);
        CUDA_CHECK(cudaGetLastError());
    }

    // Synthesize paged metadata (block_size=1 identity, single sequence).
    {
        const half * mask_last_q = (const half *) mask->data
            + (int64_t) (q_len - 1) * mask->ne[0];
        sm70_1cat_bm96_prep_meta_kernel<<<1, 256, 0, stream>>>(
            mask_last_q, kv_pad, q_len, block_table, seq_lens, qsl);
        CUDA_CHECK(cudaGetLastError());
    }

    // Launch the 1CatRT kernel.
    const int dev = ggml_cuda_get_device();
    sm70_1cat_bm96::ensure_bm96_prefill_smem<ONECAT_KV_FP16>(dev);
    {
        static bool logged = false;
        if (!logged) {
            logged = true;
            fprintf(stderr, "[sm70-1cat] bm96 prefill: q_len=%d heads_q=%d hkv=%d kv_pad=%d scale=%g\n",
                    q_len, heads_q, hkv, kv_pad, (double) scale);
        }
    }
    const int64_t num_q_tiles = ((int64_t) q_len * gqa + 95) / 96;
    const dim3 grid((unsigned) num_q_tiles, (unsigned) hkv, 1u);
    constexpr size_t kSmem = sizeof(sm70_1cat_bm96::FlashPrefillD256Bm96Smem);
    sm70_1cat_bm96::flash_v100_paged_prefill_d256_bm96_bn32_kernel<ONECAT_KV_FP16>
        <<<grid, SM70_1CAT_BM96_THREADS, kSmem, stream>>>(
            Qs_f16, (const void *) K_h2, (const void *) V_h2,
            nullptr, nullptr, block_table, seq_lens, qsl, Os_f16,
            kv_pad, heads_q, hkv, 1 /*block_size*/, 0 /*block_size_shift*/,
            0 /*sliding_window*/, scale, true /*is_causal*/);
    CUDA_CHECK(cudaGetLastError());

    // Scatter f16 output [token][head][D] -> ggml f32 [D, heads, q_len].
    // Q is the view [D, q_len, heads] of the same data, so Q->nb[1] is the
    // token stride and Q->nb[2] the head stride (bytes), matching dst's
    // contiguous [D, heads, q_len] layout.
    {
        const dim3 grid((unsigned) q_len, (unsigned) heads_q);
        sm70_1cat_bm96_scatter_kernel<<<grid, 128, 0, stream>>>(
            (const half2 *) Os_f16, (float2 *) dst->data, heads_q,
            Q->nb[1] / 8, Q->nb[2] / 8);
        CUDA_CHECK(cudaGetLastError());
    }
}
