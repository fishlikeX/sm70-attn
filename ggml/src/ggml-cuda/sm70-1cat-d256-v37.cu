// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright 2026 the llama.cpp authors
//
// sm70-attn port adapter for the 1CatRT v37 D=256 prefill engine
// (sm70-1cat-d256-v37-kernel.cuh, LicenseRef-MITNC-1.0, see
// sm70-1cat-LICENSE.txt / sm70-1cat-NOTICE.txt).
//
// Engine gate: LLAMA_SM70_D256_ENGINE=1cat-v37. Default off.
// Same adapter strategy as sm70-1cat-d256-prefill.cu: single sequence,
// block_size=1 + identity block_table synthesized on the device, live KV
// length probed from the last mask row, Q staged f32 -> f16, output f16
// scattered back to ggml's f32 layout.

#include "common.cuh"
#include "fattn-common.cuh"
#include "sm70-1cat-d256-v37-kernel.cuh"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>

#define SM70_1CAT_V37_D 256

static size_t sm70_1cat_v37_align128(const size_t n) {
    return (n + 127u) & ~static_cast<size_t>(127u);
}

static size_t sm70_1cat_v37_align256(const size_t n) {
    return (n + 255u) & ~static_cast<size_t>(255u);
}

static bool sm70_1cat_v37_engine_enabled() {
    static const bool on = [] {
        const char * e = getenv("LLAMA_SM70_D256_ENGINE");
        return e != nullptr && strcmp(e, "1cat-v37") == 0;
    }();
    return on;
}

static bool sm70_1cat_v37_kv_layout_ok(const ggml_tensor * K, const ggml_tensor * V) {
    const int64_t hkv = K->ne[2];
    auto ok_one = [&](const ggml_tensor * t) -> bool {
        if (t->type == GGML_TYPE_F16) {
            return t->nb[0] == sizeof(half)
                && t->nb[1] == (size_t) hkv * SM70_1CAT_V37_D * sizeof(half)
                && t->nb[2] == (size_t) SM70_1CAT_V37_D * sizeof(half);
        }
        return t->type == GGML_TYPE_Q4_0 || t->type == GGML_TYPE_Q8_0;
    };
    return ok_one(K) && ok_one(V);
}

// Split-K planner from the 1CatRT v37 launcher (80-SM V100 wave model),
// capped at 8 splits; workspace is reserved for the chosen split count.
static int sm70_1cat_v37_pick_splits(const int q_len, const int gqa, const int kv_len) {
    const int64_t m_rows = (int64_t) q_len * gqa;
    const int64_t m_tiles = (m_rows + 127) / 128;
    const int64_t kv_tiles = ((int64_t) kv_len + 127) / 128;
    const int64_t q_tiles = ((int64_t) q_len + 127) / 128;
    const int64_t eff_tiles = std::max<int64_t>(1, kv_tiles - (q_tiles >> 1));
    const int64_t max_kv_splits = std::max<int64_t>(1, kv_tiles / 8);
    const int max_sk = (int) std::min<int64_t>(8, max_kv_splits);
    int split_k = 1;
    double best_cost = 1e30;
    for (int sk = 1; sk <= max_sk; ++sk) {
        const int64_t ctas = m_tiles * sk;
        const double waves = (double) ((ctas + 79) / 80);
        const double cost = waves * ((double) eff_tiles / (double) sk + 2.5) + 1.5 * (double) sk;
        if (cost < best_cost) {
            best_cost = cost;
            split_k = sk;
        }
    }
    return split_k;
}

struct Sm70_1catV37Plan {
    size_t f16_bytes;
    size_t q_all_bytes;
    size_t q_h_bytes;
    size_t out_bytes;
    size_t o_bytes;
    size_t vec_bytes;
    size_t meta_bytes;
    size_t total_extra;
    int split_k;
    bool need_extract_q;
};

static Sm70_1catV37Plan sm70_1cat_v37_plan(const ggml_tensor * dst) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    const int64_t q_len    = Q->ne[1];
    const int64_t heads_q  = Q->ne[2];
    const int64_t gqa      = Q->ne[2] / K->ne[2];
    const int64_t hkv      = K->ne[2];
    const int64_t kv_pad   = mask->ne[0];
    const int64_t m_rows   = q_len * gqa;
    const int64_t m_rows_padded = (m_rows + 127) & ~(int64_t) 127;

    const bool V_is_K_view = V->view_src &&
        (V->view_src == K || (V->view_src == K->view_src && V->view_offs == K->view_offs));
    const bool need_f16_K = K->type != GGML_TYPE_F16;
    const bool need_f16_V = !(V_is_K_view && K->type == GGML_TYPE_F16) && V->type != GGML_TYPE_F16;
    const ggml_cuda_flash_attn_ext_f16_extra_data f16_extra =
        ggml_cuda_flash_attn_ext_get_f16_extra_data(dst, need_f16_K, need_f16_V);
    const uintptr_t base = (uintptr_t) dst->data + ggml_nbytes(dst);

    Sm70_1catV37Plan p{};
    p.f16_bytes = sm70_1cat_v37_align128((size_t) (f16_extra.end - base));
    p.q_all_bytes = sm70_1cat_v37_align128((size_t) q_len * (size_t) heads_q * SM70_1CAT_V37_D * sizeof(half));
    p.need_extract_q = (hkv > 1) || ((m_rows & 127) != 0);
    p.q_h_bytes = p.need_extract_q
        ? sm70_1cat_v37_align128((size_t) m_rows_padded * SM70_1CAT_V37_D * sizeof(half)) : 0u;
    p.out_bytes = p.q_all_bytes;
    p.split_k = sm70_1cat_v37_pick_splits((int) q_len, (int) gqa, (int) kv_pad);
    p.o_bytes = sm70_1cat_v37_align256((size_t) p.split_k * (size_t) m_rows * SM70_1CAT_V37_D * sizeof(float));
    p.vec_bytes = sm70_1cat_v37_align256((size_t) p.split_k * (size_t) m_rows * sizeof(float));
    p.meta_bytes = sm70_1cat_v37_align128(((size_t) kv_pad + 4u) * sizeof(int32_t));
    p.total_extra = p.f16_bytes + p.q_all_bytes + p.q_h_bytes + p.out_bytes
                  + p.o_bytes + 2u * p.vec_bytes + p.meta_bytes;
    return p;
}

bool ggml_cuda_sm70_1cat_v37_supported(int cc, const ggml_tensor * dst) {
    if (!sm70_1cat_v37_engine_enabled()) {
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
    if (Q->ne[0] != SM70_1CAT_V37_D || K->ne[0] != SM70_1CAT_V37_D || V->ne[0] != SM70_1CAT_V37_D) {
        return false;
    }
    if (Q->ne[1] < 64) { // v37 long-prefill window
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
    if (mask->ne[0] < 512 || Q->ne[1] > mask->ne[0]) {
        return false;
    }
    if ((int64_t) Q->ne[1] * (Q->ne[2] / K->ne[2]) < 256) {
        return false;
    }
    if (K->ne[1] < mask->ne[0] || V->ne[1] < mask->ne[0]) {
        return false;
    }
    if (!sm70_1cat_v37_kv_layout_ok(K, V)) {
        return false;
    }
    return true;
}

size_t ggml_cuda_sm70_1cat_v37_alloc_size(const ggml_tensor * dst) {
    const Sm70_1catV37Plan p = sm70_1cat_v37_plan(dst);
    return ggml_nbytes(dst) + p.total_extra;
}

// Same dequant parity as the other SM70 engines: q4_0/q8_0 K/V are staged
// into the stock f16 extra buffers via to_fp16 / to_fp16_nc.
static void sm70_1cat_v37_dequant_kv(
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

__global__ void sm70_1cat_v37_stage_q_kernel(
        const float2 * __restrict__ src, half2 * __restrict__ dst,
        const int heads, const int64_t src_row, const int64_t src_head) {
    const int r = (int) blockIdx.x;
    const int h = (int) blockIdx.y;
    const float2 v = src[threadIdx.x + (int64_t) r * src_row + (int64_t) h * src_head];
    dst[((int64_t) r * heads + (int64_t) h) * 128 + threadIdx.x] = __float22half2_rn(v);
}

__global__ void sm70_1cat_v37_prep_meta_kernel(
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

__global__ void sm70_1cat_v37_scatter_kernel(
        const half2 * __restrict__ src, float2 * __restrict__ dst,
        const int heads, const int64_t dst_row, const int64_t dst_head) {
    const int r = (int) blockIdx.x;
    const int h = (int) blockIdx.y;
    const int64_t si = ((int64_t) r * heads + (int64_t) h) * 128 + threadIdx.x;
    dst[threadIdx.x + (int64_t) r * dst_row + (int64_t) h * dst_head] = __half22float2(src[si]);
}

void ggml_cuda_flash_attn_ext_sm70_1cat_v37(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    const int q_len   = (int) Q->ne[1];
    const int heads_q = (int) Q->ne[2];
    const int hkv     = (int) K->ne[2];
    const int gqa     = heads_q / hkv;
    const int kv_pad  = (int) mask->ne[0];
    const int m_rows  = q_len * gqa;
    const int m_rows_padded = (m_rows + 127) & ~127;

    float scale = 1.0f;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));
    const float scale_log2 = scale * 1.44269504088896340736f;

    cudaStream_t stream = ctx.stream();
    const Sm70_1catV37Plan p = sm70_1cat_v37_plan(dst);
    char * base = (char *) dst->data + ggml_nbytes(dst);

    const bool V_is_K_view = V->view_src &&
        (V->view_src == K || (V->view_src == K->view_src && V->view_offs == K->view_offs));
    const bool need_f16_K = K->type != GGML_TYPE_F16;
    const bool need_f16_V = !(V_is_K_view && K->type == GGML_TYPE_F16) && V->type != GGML_TYPE_F16;
    const ggml_cuda_flash_attn_ext_f16_extra_data f16_extra =
        ggml_cuda_flash_attn_ext_get_f16_extra_data(dst, need_f16_K, need_f16_V);
    sm70_1cat_v37_dequant_kv((ggml_tensor *) K, (ggml_tensor *) V, f16_extra, V_is_K_view, stream);

    const half * K_h2 = (K->type == GGML_TYPE_F16) ? (const half *) K->data : (const half *) f16_extra.K;
    const half * V_h2 = (V->type == GGML_TYPE_F16) ? (const half *) V->data
                        : (V_is_K_view ? K_h2 : (const half *) f16_extra.V);

    char * cur = base + p.f16_bytes;
    half * q_all     = (half *) cur; cur += p.q_all_bytes;
    half * q_h       = p.need_extract_q ? (half *) cur : nullptr; cur += p.q_h_bytes;
    half * out_f16   = (half *) cur; cur += p.out_bytes;
    float * o_partial = (float *) cur; cur += p.o_bytes;
    float * m_partial = (float *) cur; cur += p.vec_bytes;
    float * l_partial = (float *) cur; cur += p.vec_bytes;
    int32_t * meta        = (int32_t *) cur;
    int32_t * block_table = meta;          // [kv_pad]
    int32_t * seq_lens    = meta + kv_pad; // [1]
    int32_t * qsl         = seq_lens + 1;  // [2]

    {
        const dim3 grid((unsigned) q_len, (unsigned) heads_q);
        sm70_1cat_v37_stage_q_kernel<<<grid, 128, 0, stream>>>(
            (const float2 *) Q->data, (half2 *) q_all, heads_q,
            Q->nb[1] / 8, Q->nb[2] / 8);
        CUDA_CHECK(cudaGetLastError());
    }
    {
        const half * mask_last_q = (const half *) mask->data
            + (int64_t) (q_len - 1) * mask->ne[0];
        sm70_1cat_v37_prep_meta_kernel<<<1, 256, 0, stream>>>(
            mask_last_q, kv_pad, q_len, block_table, seq_lens, qsl);
        CUDA_CHECK(cudaGetLastError());
    }

    constexpr size_t kSmemBytes = sizeof(sm70_1cat_v37::V37Fa2D256Smem);
    {
        static std::atomic<uint32_t> configured{0u};
        const int dev = ggml_cuda_get_device();
        const uint32_t bit = 1u << (dev & 31);
        if ((configured.load(std::memory_order_acquire) & bit) == 0u) {
            CUDA_CHECK(cudaFuncSetAttribute(
                (const void *) sm70_1cat_v37::flash_v100_v37_fa2_d256_128x128_kernel<ONECAT_KV_FP16>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kSmemBytes));
            CUDA_CHECK(cudaFuncSetAttribute(
                (const void *) sm70_1cat_v37::flash_v100_v37_fa2_d256_128x128_kernel<ONECAT_KV_FP16>,
                cudaFuncAttributePreferredSharedMemoryCarveout, 50));
            configured.fetch_or(bit, std::memory_order_release);
        }
    }

    const int64_t m_tiles = m_rows_padded / 128;
    const unsigned extract_grid = (unsigned) ((m_rows_padded + 7) / 8);
    const unsigned comb_grid = (unsigned) ((m_rows + 7) / 8);
    const dim3 fa2_grid((unsigned) m_tiles, (unsigned) p.split_k);

    {
        static int last_q = -1;
        if (q_len != last_q) {
            last_q = q_len;
            fprintf(stderr, "[sm70-1cat-v37] q_len=%d heads_q=%d hkv=%d gqa=%d kv_pad=%d m_rows=%d split_k=%d extract=%d\n",
                    q_len, heads_q, hkv, gqa, kv_pad, m_rows, p.split_k, (int) p.need_extract_q);
        }
    }

    for (int kv_head = 0; kv_head < hkv; ++kv_head) {
        const half * q_ptr = q_all;
        if (p.need_extract_q) {
            sm70_1cat_v37::sm70_v37_extract_q_head_kernel<false>
                <<<extract_grid, 256, 0, stream>>>(q_all, q_h, q_len, gqa, kv_head, heads_q, m_rows_padded);
            q_ptr = q_h;
        }
        sm70_1cat_v37::flash_v100_v37_fa2_d256_128x128_kernel<ONECAT_KV_FP16>
            <<<fa2_grid, 256, kSmemBytes, stream>>>(
                q_ptr, (const void *) K_h2, (const void *) V_h2, nullptr, nullptr,
                block_table, seq_lens, qsl, o_partial, m_partial, l_partial,
                m_rows, gqa, kv_head, hkv, kv_pad, 0 /*block_size_shift*/, p.split_k,
                scale_log2, true /*is_causal*/);
        sm70_1cat_v37::sm70_v37_splitk_combine_kernel<false>
            <<<comb_grid, 256, 0, stream>>>(o_partial, m_partial, l_partial, out_f16,
                m_rows, p.split_k, gqa, kv_head, heads_q, hkv);
    }
    CUDA_CHECK(cudaGetLastError());

    {
        const dim3 grid((unsigned) q_len, (unsigned) heads_q);
        sm70_1cat_v37_scatter_kernel<<<grid, 128, 0, stream>>>(
            (const half2 *) out_f16, (float2 *) dst->data, heads_q,
            Q->nb[1] / 8, Q->nb[2] / 8);
        CUDA_CHECK(cudaGetLastError());
    }
}
