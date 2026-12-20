// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// SPDX-FileCopyrightText: Copyright (c) 2025-2026 1CatAI and contributors
// Modified by 1CatAI. Incorporated vLLM portions retain Apache-2.0. See
// sm70-1cat-LICENSE.txt / sm70-1cat-NOTICE.txt.
//
// sm70-attn port: kernel section extracted verbatim from 1CatRT
// csrc/sm70/kernels/attention/paged_attn_prefill_d256.cu
// (No-Split-D double-buffered 12-warp HMMA884 FlashAttention-2 BM=96/BN=32,
// D=256, FP16 KV). Only the device kernel and its device helpers are kept;
// the cuBLASLt fallback, other KV codecs and the 1CatRT runtime ABI are not
// ported. The ggml adapter lives in sm70-1cat-d256-prefill.cu.

#pragma once

#include "sm70-1cat-paged-attn.cuh"

#include <cuda_runtime.h>

#include <atomic>
#include <cfloat>
#include <mutex>
#include <stdint.h>

namespace sm70_1cat_bm96 {
static __device__ __forceinline__ uint4 load_half8_u4(const __half* p) {
  if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
    return __ldg(reinterpret_cast<const uint4*>(p));
  }
  const half2 h01 = __halves2half2(__ldg(p + 0), __ldg(p + 1));
  const half2 h23 = __halves2half2(__ldg(p + 2), __ldg(p + 3));
  const half2 h45 = __halves2half2(__ldg(p + 4), __ldg(p + 5));
  const half2 h67 = __halves2half2(__ldg(p + 6), __ldg(p + 7));
  return make_uint4(*reinterpret_cast<const uint32_t*>(&h01),
                    *reinterpret_cast<const uint32_t*>(&h23),
                    *reinterpret_cast<const uint32_t*>(&h45),
                    *reinterpret_cast<const uint32_t*>(&h67));
}

static __device__ __forceinline__ void store_half8_u4(__half* p, uint4 val) {
  if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
    *reinterpret_cast<uint4*>(p) = val;
  } else {
    const __half* s = reinterpret_cast<const __half*>(&val);
#pragma unroll
    for (int32_t j = 0; j < 8; ++j) p[j] = s[j];
  }
}

// Unified No-Split-D D=256 Paged Prefill (BM=96, BN=32, 384t = 12 warps =
// 3 warps/SMSP, separate s_k/s_v, 2 barriers/tile, 96 KiB SMEM, lmem == 0).
struct __align__(16) FlashPrefillD256Bm96Smem {
  __half s_q[96][264];          // 50,688 B (16B aligned, 0-conflict LDS.128)
  __half s_k[32][256];          // 16,384 B (swizzle_c4, separate K buffer)
  __half s_v[32][256];          // 16,384 B (swizzle_c4, separate V buffer)
  __half s_p[96][40];           //  7,680 B (16B aligned, warp-private 8 rows/warp)
  int64_t s_slot_head[2][32];   //    512 B (double-buffered KV slot addresses)
  float s_ks[2][32];            //    256 B
  float s_vs[2][32];            //    256 B
  int32_t s_q_lo[96];           //    384 B
  int32_t s_q_hi[96];           //    384 B
  uint8_t s_valid[2][32];       //     64 B
  uint32_t s_valid_all[2];      //      8 B (1 if all 32 lanes valid)
  int32_t s_max_q_lo;           //      4 B (CTA-uniform fast-interior lower bound)
  int32_t s_min_q_hi;           //      4 B (CTA-uniform fast-interior upper bound)
};  // Total = 93,008 B <= 98,304 B (96 KiB opt-in SM70 SMEM)

static_assert(sizeof(FlashPrefillD256Bm96Smem) <= 98304u,
              "FlashPrefillD256Bm96Smem exceeds 96 KiB SM70 SMEM");

static __device__ __forceinline__ uint32_t
prefill_biased_u8x2_to_half2(uint32_t w_biased, uint32_t sel) {
  const uint32_t biased = __byte_perm(w_biased, 0x64646464u, sel);
  const uint32_t bias_bits = 0x64806480u;
  const half2 h2 = __hsub2(*reinterpret_cast<const half2*>(&biased),
                           *reinterpret_cast<const half2*>(&bias_bits));
  return *reinterpret_cast<const uint32_t*>(&h2);
}

static __device__ __forceinline__ uint32_t pick_u4_word(uint4 raw,
                                                        int32_t idx) {
  const uint32_t lo = (idx & 1) ? raw.y : raw.x;
  const uint32_t hi = (idx & 1) ? raw.w : raw.z;
  return (idx & 2) ? hi : lo;
}

template <OnecatKvCodec kCodec>
struct KvBuf32 {
  uint4 r0, r1;

  __device__ __forceinline__ void load(const void* __restrict__ cache,
                                       const int64_t* __restrict__ s_slot_head,
                                       const uint8_t* __restrict__ s_valid,
                                       int32_t wid, int32_t lane) {
    const uint8_t* base = static_cast<const uint8_t*>(cache);
    const int32_t row0 = (wid << 1) | (lane >> 4), col = (lane & 15) << 4;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    r0 = s_valid[row0] ? __ldg(reinterpret_cast<const uint4*>(base + (s_slot_head[row0] << 8) + col)) : z4;
    if (wid < 4) {
      const int32_t row1 = 24 + row0;
      r1 = s_valid[row1] ? __ldg(reinterpret_cast<const uint4*>(base + (s_slot_head[row1] << 8) + col)) : z4;
    }
  }

  static __device__ __forceinline__ uint2 unpack_word(uint32_t w) {
    if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
      return make_uint2(prefill_biased_u8x2_to_half2(w, 0x4140u),
                        prefill_biased_u8x2_to_half2(w, 0x4342u));
    } else {
      return make_uint2(e4m3x2_to_half2_div256(w, 0x4140u),
                        e4m3x2_to_half2_div256(w, 0x4342u));
    }
  }

  static __device__ __forceinline__ void unpack_store_row(
      __half* __restrict__ s_kv, int32_t row, uint4 raw, int32_t c4_base, int32_t j0) {
    if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
      raw.x ^= 0x80808080u; raw.y ^= 0x80808080u;
      raw.z ^= 0x80808080u; raw.w ^= 0x80808080u;
    }
    __half* dst = s_kv + (row << 8);
    const int32_t m = swizzle_c4(row, 0);
#pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
      const int32_t kj = j0 ^ j;
      *reinterpret_cast<uint2*>(dst + (((c4_base | kj) ^ m) << 2)) =
          unpack_word(pick_u4_word(raw, kj));
    }
  }

  __device__ __forceinline__ void store_swizzled(__half* __restrict__ s_kv,
                                                 int32_t wid, int32_t lane) const {
    const int32_t row0 = (wid << 1) | (lane >> 4), c16 = lane & 15;
    const int32_t c4_base = c16 << 2, j0 = (c16 >> 2) & 3;
    unpack_store_row(s_kv, row0, r0, c4_base, j0);
    if (wid < 4) unpack_store_row(s_kv, 24 + row0, r1, c4_base, j0);
  }
};

template <>
struct KvBuf32<ONECAT_KV_FP16> {
  uint4 r0, r1, r2;

  __device__ __forceinline__ void load(const void* __restrict__ cache,
                                       const int64_t* __restrict__ s_slot_head,
                                       const uint8_t* __restrict__ s_valid,
                                       int32_t wid, int32_t lane) {
    const __half* base = static_cast<const __half*>(cache);
    const int32_t col = lane << 3;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    auto ld = [&](int32_t r) -> uint4 {
      return s_valid[r] ? __ldg(reinterpret_cast<const uint4*>(base + (s_slot_head[r] << 8) + col)) : z4;
    };
    r0 = ld(wid + 0); r1 = ld(wid + 12);
    if (wid < 8) r2 = ld(wid + 24);
  }

  static __device__ __forceinline__ void store_row(__half* __restrict__ s_kv,
                                                   int32_t row, uint4 raw,
                                                   int32_t flip, int32_t c4_a, int32_t c4_b) {
    __half* dst = s_kv + (row << 8);
    const int32_t m = swizzle_c4(row, 0);
    *reinterpret_cast<uint2*>(dst + ((c4_a ^ m) << 2)) =
        flip ? make_uint2(raw.z, raw.w) : make_uint2(raw.x, raw.y);
    *reinterpret_cast<uint2*>(dst + ((c4_b ^ m) << 2)) =
        flip ? make_uint2(raw.x, raw.y) : make_uint2(raw.z, raw.w);
  }

  __device__ __forceinline__ void store_swizzled(__half* __restrict__ s_kv,
                                                 int32_t wid, int32_t lane) const {
    const int32_t flip = (lane >> 3) & 1, c4_a = (lane << 1) | flip, c4_b = c4_a ^ 1;
    store_row(s_kv, wid + 0, r0, flip, c4_a, c4_b);
    store_row(s_kv, wid + 12, r1, flip, c4_a, c4_b);
    if (wid < 8) store_row(s_kv, wid + 24, r2, flip, c4_a, c4_b);
  }
};

// Software-pipelined QK^T (8 x 32 x 256): overlaps next LDS.128/LDS.64 with
// current 24-cycle (3 warps/SMSP) HMMA884 using only 10 operand registers.
static __device__ __forceinline__ void qk_accumulate_d256_bm96(
    MmaTile8x32& s_tile, const __half* __restrict__ q_ptr,
    const __half* __restrict__ k_ptr, int32_t km) {
  uint4 qa = *reinterpret_cast<const uint4*>(q_ptr + 0);
  uint2 kba = *reinterpret_cast<const uint2*>(k_ptr + ((0 ^ km) << 2));
#pragma unroll 1
  for (int32_t k_u4 = 0; k_u4 < 31; ++k_u4) {
    const int32_t dc4 = k_u4 << 1;
    const uint2 kbb = *reinterpret_cast<const uint2*>(k_ptr + (((dc4 + 1) ^ km) << 2));
    s_tile.mma_rc(qa.x, qa.y, kba.x, kba.y);
    const uint32_t qz = qa.z, qw = qa.w;
    qa = *reinterpret_cast<const uint4*>(q_ptr + ((k_u4 + 1) << 3));
    kba = *reinterpret_cast<const uint2*>(k_ptr + (((dc4 + 2) ^ km) << 2));
    s_tile.mma_rc(qz, qw, kbb.x, kbb.y);
  }
  const uint2 kbb = *reinterpret_cast<const uint2*>(k_ptr + ((63 ^ km) << 2));
  s_tile.mma_rc(qa.x, qa.y, kba.x, kba.y);
  s_tile.mma_rc(qa.z, qa.w, kbb.x, kbb.y);
}

// Software-pipelined PV (8 x 256 x 32): 2-MMA-ahead (48-cycle) rolling LDS.64
// window hides full SM70 SMEM latency while holding only 3 uint2 (6 regs) live.
static __device__ __forceinline__ void pv_accumulate_d256_bm96(
    FlashOAccum<256>& o_acc, const __half* __restrict__ p_row,
    const __half* __restrict__ s_v, int32_t lane) {
  const int32_t v_k_sub = lane & 3;
  const int32_t pv_base_c4 = ((lane >> 2) & 3) * 2 + ((lane & 16) >> 4);
  auto ld_v = [&](const __half* vp, int32_t vm, int32_t base_c4) -> uint2 {
    return *reinterpret_cast<const uint2*>(vp + (((base_c4 + pv_base_c4) ^ vm) << 2));
  };
  auto pv_step05 = [&](uint32_t p0, uint32_t p1, const __half* vp, int32_t vm,
                       uint2 vb0, uint2 vb1, uint2& vb6, uint2& vb7) {
    const uint2 vb2 = ld_v(vp, vm, 16); o_acc.t0.mma_rr(p0, p1, vb0.x, vb0.y);
    const uint2 vb3 = ld_v(vp, vm, 24); o_acc.t1.mma_rr(p0, p1, vb1.x, vb1.y);
    const uint2 vb4 = ld_v(vp, vm, 32); o_acc.t2.mma_rr(p0, p1, vb2.x, vb2.y);
    const uint2 vb5 = ld_v(vp, vm, 40); o_acc.t3.mma_rr(p0, p1, vb3.x, vb3.y);
    vb6 = ld_v(vp, vm, 48);             o_acc.t4.mma_rr(p0, p1, vb4.x, vb4.y);
    vb7 = ld_v(vp, vm, 56);             o_acc.t5.mma_rr(p0, p1, vb5.x, vb5.y);
  };

  uint4 pa = *reinterpret_cast<const uint4*>(p_row + 0);
  const __half* vp = s_v + (v_k_sub << 8);
  int32_t vm = swizzle_c4(v_k_sub, 0);
  uint2 vb0 = ld_v(vp, vm, 0), vb1 = ld_v(vp, vm, 8);

#pragma unroll 1
  for (int32_t kt = 0; kt < 32; kt += 8) {
    uint2 vb6, vb7;
    pv_step05(pa.x, pa.y, vp, vm, vb0, vb1, vb6, vb7);
    const int32_t v_row_b = kt + 4 + v_k_sub;
    vp = s_v + (v_row_b << 8);
    vm = swizzle_c4(v_row_b, 0);
    vb0 = ld_v(vp, vm, 0); o_acc.t6.mma_rr(pa.x, pa.y, vb6.x, vb6.y);
    vb1 = ld_v(vp, vm, 8); o_acc.t7.mma_rr(pa.x, pa.y, vb7.x, vb7.y);

    const uint32_t pz = pa.z, pw = pa.w;
    pv_step05(pz, pw, vp, vm, vb0, vb1, vb6, vb7);
    if (kt < 24) {
      pa = *reinterpret_cast<const uint4*>(p_row + kt + 8);
      const int32_t v_row_n = kt + 8 + v_k_sub;
      vp = s_v + (v_row_n << 8);
      vm = swizzle_c4(v_row_n, 0);
      vb0 = ld_v(vp, vm, 0); o_acc.t6.mma_rr(pz, pw, vb6.x, vb6.y);
      vb1 = ld_v(vp, vm, 8); o_acc.t7.mma_rr(pz, pw, vb7.x, vb7.y);
    } else {
      o_acc.t6.mma_rr(pz, pw, vb6.x, vb6.y);
      o_acc.t7.mma_rr(pz, pw, vb7.x, vb7.y);
    }
  }
}

template <OnecatKvCodec kCodec, bool kFastInterior>
static __device__ __forceinline__ float run_online_softmax_row_bn32(
    FlashPrefillD256Bm96Smem& sm, int32_t row, int32_t c0, int32_t kv_tile,
    int32_t cur_slot, float scale_log2, float a0, float a1, float a4, float a5,
    float& m_cur, float& l_cur) {
  (void)kv_tile;
  (void)scale_log2;
  const uint8_t* cur_valid = sm.s_valid[cur_slot];
  const int32_t lo = kFastInterior ? 0 : sm.s_q_lo[row];
  const int32_t hi = kFastInterior ? 0 : sm.s_q_hi[row];
  auto col_ok = [&](int32_t c) -> bool {
    if constexpr (kFastInterior) { (void)c; return true; }
    else { const int32_t kp = kv_tile + c; return (cur_valid[c] != 0u) && (kp >= lo) && (kp < hi); }
  };
  const bool ok0 = col_ok(c0 + 0), ok1 = col_ok(c0 + 1);
  const bool ok4 = col_ok(c0 + 4), ok5 = col_ok(c0 + 5);
  auto sc_col = [&](float v, int32_t c, bool ok) -> float {
    if (!kFastInterior && !ok) return -FLT_MAX;
    if constexpr (kCodec == ONECAT_KV_FP16) { (void)c; return v * scale_log2; }
    else { return v * sm.s_ks[cur_slot][c]; }
  };
  const float s0 = sc_col(a0, c0 + 0, ok0), s1 = sc_col(a1, c0 + 1, ok1);
  const float s4 = sc_col(a4, c0 + 4, ok4), s5 = sc_col(a5, c0 + 5, ok5);

  const float tile_max = row_reduce_max_8(fmaxf(fmaxf(s0, s1), fmaxf(s4, s5)));
  const bool has = (tile_max > -1e30f);
  const float m_new = has ? fmaxf(m_cur, tile_max) : m_cur;
  const float alpha =
      has ? ((l_cur > 0.0f) ? ((m_new > m_cur) ? fast_exp2(m_cur - m_new) : 1.0f) : 0.0f)
          : 1.0f;
  auto mk_p = [&](float s, bool ok) -> float {
    return (has && (kFastInterior || ok)) ? fast_exp2(s - m_new) : 0.0f;
  };
  const float p0 = mk_p(s0, ok0), p1 = mk_p(s1, ok1);
  const float p4 = mk_p(s4, ok4), p5 = mk_p(s5, ok5);

  const float tile_l = row_reduce_sum_8((p0 + p1) + (p4 + p5));
  if (has) { l_cur = fmaf(l_cur, alpha, tile_l); m_cur = m_new; }

  auto store_p2 = [&](int32_t col, float pa, float pb, bool oka, bool okb) {
    if constexpr (kCodec == ONECAT_KV_FP16) {
      (void)oka; (void)okb;
      *reinterpret_cast<half2*>(&sm.s_p[row][col]) = __floats2half2_rn(pa, pb);
    } else {
      const float* cur_vs = sm.s_vs[cur_slot];
      const float va = (has && (kFastInterior || oka)) ? (pa * cur_vs[col + 0]) : 0.0f;
      const float vb = (has && (kFastInterior || okb)) ? (pb * cur_vs[col + 1]) : 0.0f;
      *reinterpret_cast<half2*>(&sm.s_p[row][col]) = __floats2half2_rn(va, vb);
    }
  };
  store_p2(c0 + 0, p0, p1, ok0, ok1);
  store_p2(c0 + 4, p4, p5, ok4, ok5);
  return alpha;
}

template <OnecatKvCodec kCodec>
__global__ __launch_bounds__(384, 1) void
flash_v100_paged_prefill_d256_bm96_bn32_kernel(
    const __half* __restrict__ q, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const float* __restrict__ k_scales,
    const float* __restrict__ v_scales, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_start_loc, __half* __restrict__ output,
    int32_t max_blocks_per_seq, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t block_size, int32_t block_size_shift, int32_t sliding_window,
    float softmax_scale, bool is_causal) {
  extern __shared__ __align__(16) char raw_smem[];
  auto& sm = *reinterpret_cast<FlashPrefillD256Bm96Smem*>(raw_smem);

  constexpr int32_t kBM = 96;
  constexpr int32_t kBN = 32;
  constexpr float kLog2E = 1.44269504088896340736f;

  // LPT tile order along blockIdx.x so heaviest late causal tiles launch first
  // and all 80 SMs share the same kv_head in L2 cache lockstep.
  const int32_t q_tile_base =
      ((static_cast<int32_t>(gridDim.x) - 1) - static_cast<int32_t>(blockIdx.x)) * kBM;
  const int32_t kv_head = static_cast<int32_t>(blockIdx.y);
  const int32_t seq = static_cast<int32_t>(blockIdx.z);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wid = tid >> 5, lane = tid & 31;

  const int32_t gqa_ratio = num_q_heads / num_kv_heads;
  const int32_t q_start = __ldg(query_start_loc + seq);
  const int32_t q_len = __ldg(query_start_loc + seq + 1) - q_start;
  const int32_t num_group_queries = q_len * gqa_ratio;
  if (q_tile_base >= num_group_queries) return;

  const int32_t kv_len = __ldg(seq_lens + seq);
  const int32_t prefix_len = kv_len - q_len;
  const int32_t gq_tile_end = min(num_group_queries, q_tile_base + kBM);
  const int32_t q_pos_min = prefix_len + (q_tile_base / gqa_ratio);
  const int32_t q_pos_max = prefix_len + ((gq_tile_end - 1) / gqa_ratio);

  const int32_t tile_kv_lo =
      (sliding_window > 0) ? max(0, q_pos_min - sliding_window + 1) : 0;
  int32_t tile_kv_hi = kv_len;
  if (is_causal) tile_kv_hi = min(kv_len, q_pos_max + 1);
  else if (sliding_window > 0) tile_kv_hi = min(kv_len, q_pos_max + sliding_window);

  // Stage per-row q_lo/q_hi and temporary flat q_row into dead sm.s_v[0]
  // (768 B, disjoint from s_q & s_k) so prologue needs only 2 barriers.
  int64_t* s_q_row_tmp = reinterpret_cast<int64_t*>(&sm.s_v[0][0]);
  if (tid < kBM) {
    const int32_t gq = q_tile_base + tid;
    if (gq < num_group_queries) {
      const int32_t qi = gq / gqa_ratio;
      const int32_t qh = kv_head * gqa_ratio + (gq - qi * gqa_ratio);
      const int32_t q_pos = prefix_len + qi;
      s_q_row_tmp[tid] = static_cast<int64_t>(q_start + qi) * num_q_heads + qh;
      sm.s_q_lo[tid] = (sliding_window > 0) ? max(0, q_pos - sliding_window + 1) : 0;
      sm.s_q_hi[tid] = is_causal ? min(kv_len, q_pos + 1)
                                 : ((sliding_window > 0) ? min(kv_len, q_pos + sliding_window) : kv_len);
    } else {
      s_q_row_tmp[tid] = -1; sm.s_q_lo[tid] = 0; sm.s_q_hi[tid] = 0;
    }
  }
  if (tid == 0) {
    sm.s_max_q_lo = (sliding_window > 0) ? max(0, q_pos_max - sliding_window + 1) : 0;
    sm.s_min_q_hi = is_causal ? min(kv_len, q_pos_min + 1)
                              : ((sliding_window > 0) ? min(kv_len, q_pos_min + sliding_window) : kv_len);
  }

  auto resolve_kv_meta = [&](int32_t kv_t, int32_t slot) {
    if (wid == 0) {
      const int32_t kv_pos = kv_t + lane;
      const int32_t kvh = static_cast<int32_t>(blockIdx.y);
      const int32_t* seq_blk =
          block_table + static_cast<int64_t>(blockIdx.z) * max_blocks_per_seq;
      uint8_t valid = 0u;
      int64_t sh = 0;
      float ks = softmax_scale * kLog2E, vs = 1.0f;
      if (kv_pos < tile_kv_hi) {
        int32_t lblk = 0, boff = 0;
        kv_pos_to_block_off(kv_pos, block_size, block_size_shift, lblk, boff);
        const int32_t pblk = (lblk >= 0 && lblk < max_blocks_per_seq) ? __ldg(seq_blk + lblk) : -1;
        if (pblk >= 0) {
          valid = 1u;
          sh = (static_cast<int64_t>(pblk) * block_size + boff) * num_kv_heads + kvh;
          if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
            ks = __ldg(k_scales + sh) * (softmax_scale * kLog2E);
            vs = __ldg(v_scales + sh) * 128.0f;
          } else if constexpr (kCodec == ONECAT_KV_FP8_E4M3) {
            ks = __ldg(k_scales + sh) * (256.0f * softmax_scale * kLog2E);
            vs = __ldg(v_scales + sh) * 256.0f;
          }
        }
      }
      sm.s_valid[slot][lane] = valid;
      sm.s_slot_head[slot][lane] = sh;
      if constexpr (kCodec != ONECAT_KV_FP16) {
        sm.s_ks[slot][lane] = ks;
        sm.s_vs[slot][lane] = vs;
      }
      const uint32_t all_ok = __all_sync(0xFFFFFFFFu, valid != 0u) ? 1u : 0u;
      if (lane == 0) sm.s_valid_all[slot] = all_ok;
    }
  };

  if (tile_kv_lo < tile_kv_hi) resolve_kv_meta(tile_kv_lo, 0);
  __syncthreads();  // Prologue barrier #1: s_q_row_tmp (in s_v) & meta[0] ready

  // Cooperatively stage Q[96, 256] into 16B-aligned sm.s_q[96][264]
  // (8 rows/warp = 100% coalesced 128B loads, 0-conflict STS.128, zero divides).
#pragma unroll
  for (int32_t k = 0; k < 8; ++k) {
    const int32_t r = wid + k * 12;
    const int64_t qr = s_q_row_tmp[r];
    *reinterpret_cast<uint4*>(&sm.s_q[r][lane << 3]) =
        (qr >= 0) ? load_half8_u4(q + (qr << 8) + (lane << 3))
                  : make_uint4(0u, 0u, 0u, 0u);
  }

  FlashOAccum<256> o_acc;
  o_acc.zero();
  float m_e = -FLT_MAX, l_e = 0.0f, m_o = -FLT_MAX, l_o = 0.0f;

  KvBuf32<kCodec> kv_buf{};
  if (tile_kv_lo < tile_kv_hi) {
    kv_buf.load(k_cache, sm.s_slot_head[0], sm.s_valid[0], wid, lane);
    kv_buf.store_swizzled(&sm.s_k[0][0], wid, lane);
  }
  __syncthreads();  // Prologue barrier #2: s_q & s_k (K_0) ready; s_v dead!

  if (tile_kv_lo < tile_kv_hi) {
    int32_t cur_slot = 0;
    for (int32_t kv_tile = tile_kv_lo; kv_tile < tile_kv_hi; kv_tile += kBN) {
      const int32_t next_slot = cur_slot ^ 1;
      const int32_t next_kv_tile = kv_tile + kBN;

      // 1. Issue V_cur global load into registers before QK^T HMMA.
      kv_buf.load(v_cache, sm.s_slot_head[cur_slot], sm.s_valid[cur_slot], wid, lane);

      // 2. Compute QK^T (8 x 32 x 256) from s_q & s_k into s_tile.
      const int32_t in_quad = (lane & 3) | ((lane & 16) >> 2);
      const int32_t q_row_smem = wid * 8 + in_quad;
      const int32_t k_row = ((lane >> 2) & 3) * 8 + in_quad;
      MmaTile8x32 s_tile;
      s_tile.zero();
      qk_accumulate_d256_bm96(s_tile, &sm.s_q[q_row_smem][0], &sm.s_k[k_row][0],
                              swizzle_c4(k_row, 0));

      // 3. Commit V_cur to swizzled s_v (dead since prev Barrier #2) & free kv_buf.
      kv_buf.store_swizzled(&sm.s_v[0][0], wid, lane);

      // 4. Resolve next tile's KV metadata into dead meta[next_slot].
      if (next_kv_tile < tile_kv_hi) resolve_kv_meta(next_kv_tile, next_slot);

      // 5. In-warp Online Softmax for both r_e & r_o (warp-private s_p) + O rescale.
      {
        const int32_t r_e = wid * 8 + ((lane & 16) >> 2) + (lane & 1);
        const int32_t c0 = ((lane >> 2) & 3) * 8 + (lane & 2);
        const float scale_log2 = softmax_scale * kLog2E;
        const bool is_fast = (sm.s_valid_all[cur_slot] != 0u) &&
                             (kv_tile >= sm.s_max_q_lo) &&
                             (kv_tile + kBN <= sm.s_min_q_hi);
        float alpha_e, alpha_o;
        if (is_fast) {
          alpha_e = run_online_softmax_row_bn32<kCodec, true>(
              sm, r_e, c0, kv_tile, cur_slot, scale_log2,
              s_tile.v0, s_tile.v1, s_tile.v4, s_tile.v5, m_e, l_e);
          alpha_o = run_online_softmax_row_bn32<kCodec, true>(
              sm, r_e + 2, c0, kv_tile, cur_slot, scale_log2,
              s_tile.v2, s_tile.v3, s_tile.v6, s_tile.v7, m_o, l_o);
        } else {
          alpha_e = run_online_softmax_row_bn32<kCodec, false>(
              sm, r_e, c0, kv_tile, cur_slot, scale_log2,
              s_tile.v0, s_tile.v1, s_tile.v4, s_tile.v5, m_e, l_e);
          alpha_o = run_online_softmax_row_bn32<kCodec, false>(
              sm, r_e + 2, c0, kv_tile, cur_slot, scale_log2,
              s_tile.v2, s_tile.v3, s_tile.v6, s_tile.v7, m_o, l_o);
        }
        if (alpha_e != 1.0f || alpha_o != 1.0f) o_acc.scale_rows(alpha_e, alpha_o);
      }

      // 6. BARRIER #1 of 2: s_v (V_cur), s_p, and meta[next] ready; s_k dead!
      __syncthreads();

      // 7. Issue K_next global load into registers overlapped with PV HMMA.
      if (next_kv_tile < tile_kv_hi) {
        kv_buf.load(k_cache, sm.s_slot_head[next_slot], sm.s_valid[next_slot], wid, lane);
      }

      // 8. Compute PV (8 x 256 x 32) from warp-private s_p & s_v into o_acc.
      pv_accumulate_d256_bm96(o_acc, &sm.s_p[q_row_smem][0], &sm.s_v[0][0], lane);

      // 9. Commit K_next to dead s_k + BARRIER #2 of 2: s_k ready, s_v dead!
      if (next_kv_tile < tile_kv_hi) {
        kv_buf.store_swizzled(&sm.s_k[0][0], wid, lane);
        __syncthreads();
      }
      cur_slot = next_slot;
    }
  }

  // Epilogue: s_q & s_k are dead after Barrier #1 (or Prologue Barrier #2 when
  // 0 tiles ran). Normalize O into s_q[96][264], stage output row indices into
  // dead s_k[0], sync once, and emit 8 coalesced uint4 stores/warp.
  constexpr float kVDiv = (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) ? 128.0f : 1.0f;
  const float inv_l_e = (l_e > 0.0f) ? (1.0f / (l_e * kVDiv)) : 0.0f;
  const float inv_l_o = (l_o > 0.0f) ? (1.0f / (l_o * kVDiv)) : 0.0f;
  const int32_t r_e = wid * 8 + ((lane & 16) >> 2) + (lane & 1), r_o = r_e + 2;
  const int32_t c0 = ((lane >> 2) & 3) * 8 + (lane & 2);
  o_acc.t0.store_half_smem(&sm.s_q[0][0], 264, r_e, r_o, 0 + c0, inv_l_e, inv_l_o);
  o_acc.t1.store_half_smem(&sm.s_q[0][0], 264, r_e, r_o, 32 + c0, inv_l_e, inv_l_o);
  o_acc.t2.store_half_smem(&sm.s_q[0][0], 264, r_e, r_o, 64 + c0, inv_l_e, inv_l_o);
  o_acc.t3.store_half_smem(&sm.s_q[0][0], 264, r_e, r_o, 96 + c0, inv_l_e, inv_l_o);
  o_acc.t4.store_half_smem(&sm.s_q[0][0], 264, r_e, r_o, 128 + c0, inv_l_e, inv_l_o);
  o_acc.t5.store_half_smem(&sm.s_q[0][0], 264, r_e, r_o, 160 + c0, inv_l_e, inv_l_o);
  o_acc.t6.store_half_smem(&sm.s_q[0][0], 264, r_e, r_o, 192 + c0, inv_l_e, inv_l_o);
  o_acc.t7.store_half_smem(&sm.s_q[0][0], 264, r_e, r_o, 224 + c0, inv_l_e, inv_l_o);

  int64_t* s_q_row_ep = reinterpret_cast<int64_t*>(&sm.s_k[0][0]);
  const int32_t tid_ep = (wid << 5) | lane;
  if (tid_ep < kBM) {
    const int32_t seq_ep = static_cast<int32_t>(blockIdx.z);
    const int32_t kv_head_ep = static_cast<int32_t>(blockIdx.y);
    const int32_t gqa_ep = num_q_heads / num_kv_heads;
    const int32_t q_start_ep = __ldg(query_start_loc + seq_ep);
    const int32_t q_len_ep = __ldg(query_start_loc + seq_ep + 1) - q_start_ep;
    const int32_t gq =
        ((static_cast<int32_t>(gridDim.x) - 1) - static_cast<int32_t>(blockIdx.x)) * kBM + tid_ep;
    if (gq < q_len_ep * gqa_ep) {
      const int32_t qi = gq / gqa_ep;
      const int32_t qh = kv_head_ep * gqa_ep + (gq - qi * gqa_ep);
      s_q_row_ep[tid_ep] = static_cast<int64_t>(q_start_ep + qi) * num_q_heads + qh;
    } else {
      s_q_row_ep[tid_ep] = -1;
    }
  }
  __syncthreads();

#pragma unroll
  for (int32_t k = 0; k < 8; ++k) {
    const int32_t r = wid + k * 12;
    const int64_t qr = s_q_row_ep[r];
    if (qr >= 0) {
      store_half8_u4(output + (qr << 8) + (lane << 3),
                     *reinterpret_cast<const uint4*>(&sm.s_q[r][lane << 3]));
    }
  }
}

template <OnecatKvCodec kCodec>
static void ensure_bm96_prefill_smem(int dev) {
  constexpr size_t kSmem = sizeof(FlashPrefillD256Bm96Smem);
  static std::mutex mu;
  static std::atomic<uint32_t> mask{0u};
  const uint32_t bit = 1u << (dev & 31);
  if ((mask.load(std::memory_order_acquire) & bit) != 0u) return;
  std::lock_guard<std::mutex> lk(mu);
  if ((mask.load(std::memory_order_relaxed) & bit) == 0u) {
    cudaFuncSetAttribute(
        flash_v100_paged_prefill_d256_bm96_bn32_kernel<kCodec>,
        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(
        flash_v100_paged_prefill_d256_bm96_bn32_kernel<kCodec>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmem));
    mask.fetch_or(bit, std::memory_order_release);
  }
}

} // namespace sm70_1cat_bm96
