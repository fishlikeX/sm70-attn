// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// SPDX-FileCopyrightText: Copyright (c) 2025-2026 1CatAI and contributors
// Modified by 1CatAI. Incorporated vLLM portions retain Apache-2.0. See
// sm70-1cat-LICENSE.txt / sm70-1cat-NOTICE.txt.
//
// sm70-attn port: device helpers extracted verbatim from 1CatRT
// csrc/sm70/kernels/attention/paged_attn_common.cuh + sm70_common (device
// subset only; runtime/ABI headers removed). Used by the 1CatRT D=256
// prefill kernels ported into sm70-1cat-*.cu.

#pragma once

#include <cuda_fp16.h>
#include <stdint.h>

// OnecatKvCodec (1CatRT include/onecat/types.h). Only FP16 is instantiated
// by the sm70-attn port; the remaining enumerators keep the template code
// identical to the upstream kernel source.
typedef enum OnecatKvCodec {
  ONECAT_KV_FP16 = 0,
  ONECAT_KV_INT8_PER_TOKEN_HEAD = 1,
  ONECAT_KV_FP8_E4M3 = 2,
  ONECAT_KV_NVFP4_PLANAR = 3,
  ONECAT_KV_TQ4_NC = 4
} OnecatKvCodec;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
static __device__ __forceinline__ void mma_m8n8k4_rc(float& c0, float& c1, float& c2,
                                              float& c3, float& c4, float& c5,
                                              float& c6, float& c7, uint32_t a0,
                                              uint32_t a1, uint32_t b0,
                                              uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3), "+f"(c4), "+f"(c5), "+f"(c6),
        "+f"(c7)
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ void mma_m8n8k4_rr(float& c0, float& c1, float& c2,
                                              float& c3, float& c4, float& c5,
                                              float& c6, float& c7, uint32_t a0,
                                              uint32_t a1, uint32_t b0,
                                              uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3), "+f"(c4), "+f"(c5), "+f"(c6),
        "+f"(c7)
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
#else
static __device__ __forceinline__ void mma_m8n8k4_rc(float&, float&, float&, float&,
                                              float&, float&, float&, float&,
                                              uint32_t, uint32_t, uint32_t,
                                              uint32_t) {}
static __device__ __forceinline__ void mma_m8n8k4_rr(float&, float&, float&, float&,
                                              float&, float&, float&, float&,
                                              uint32_t, uint32_t, uint32_t,
                                              uint32_t) {}
#endif

static __device__ __forceinline__ float fast_exp2(float x) {
#if defined(__CUDA_ARCH__)
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
#else
  return exp2f(x);
#endif
}

static __device__ __forceinline__ void kv_pos_to_block_off(
    int32_t kv_pos, int32_t block_size, int32_t block_size_shift,
    int32_t& logical_block, int32_t& block_off) {
  if (block_size_shift >= 0) {
    logical_block = kv_pos >> block_size_shift;
    block_off = kv_pos & (block_size - 1);
  } else {
    logical_block = kv_pos / block_size;
    block_off = kv_pos - logical_block * block_size;
  }
}

static __host__ __forceinline__ int32_t compute_pow2_shift(int32_t val) {
  if (val <= 0 || (val & (val - 1)) != 0) {
    return -1;
  }
  int32_t s = 0;
  while ((val >> s) > 1) {
    ++s;
  }
  return s;
}

// Proven SOTA SM70 branchless E4M3FNx2 -> FP16x2 / 256.0 (NaN-safe, absorbed
// from flashnext_prefill_sm70.cu). Caller folds * 256.0f into scale.
static __device__ __forceinline__ uint32_t e4m3x2_to_half2_div256(uint32_t word,
                                                           uint32_t sel) {
  uint32_t x = __byte_perm(word, 0u, sel);
  if ((x & 0x0000007Fu) == 0x0000007Fu) x &= 0xFFFF0000u;
  if ((x & 0x007F0000u) == 0x007F0000u) x &= 0x0000FFFFu;
  return ((x << 8) & 0x80008000u) | ((x << 7) & 0x3F803F80u);
}

// 4-half (8-byte) XOR swizzle: zero bank conflicts for uint2/uint4 writes,
// QK row.col K reads, and PV row.row V reads across D_chunk in {64, 128, 256}.
static __device__ __forceinline__ int32_t swizzle_c4(int32_t row, int32_t c4) {
  const int32_t m =
      (row & 1) | ((row & 2) << 2) | ((row & 8) >> 2) | ((row & 16) >> 2);
  return c4 ^ m;
}

static __device__ __forceinline__ float row_reduce_max_8(float val) {
  val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, 2));
  val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, 4));
  val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, 8));
  return val;
}

static __device__ __forceinline__ float row_reduce_sum_8(float val) {
  val += __shfl_xor_sync(0xFFFFFFFFu, val, 2);
  val += __shfl_xor_sync(0xFFFFFFFFu, val, 4);
  val += __shfl_xor_sync(0xFFFFFFFFu, val, 8);
  return val;
}

struct MmaTile8x32 {
  float v0, v1, v2, v3, v4, v5, v6, v7;

  __device__ __forceinline__ void zero() {
    v0 = 0.0f;
    v1 = 0.0f;
    v2 = 0.0f;
    v3 = 0.0f;
    v4 = 0.0f;
    v5 = 0.0f;
    v6 = 0.0f;
    v7 = 0.0f;
  }

  __device__ __forceinline__ void mma_rc(uint32_t a0, uint32_t a1, uint32_t b0,
                                         uint32_t b1) {
    mma_m8n8k4_rc(v0, v1, v2, v3, v4, v5, v6, v7, a0, a1, b0, b1);
  }

  __device__ __forceinline__ void mma_rr(uint32_t a0, uint32_t a1, uint32_t b0,
                                         uint32_t b1) {
    mma_m8n8k4_rr(v0, v1, v2, v3, v4, v5, v6, v7, a0, a1, b0, b1);
  }

  __device__ __forceinline__ void scale_rows(float a_even, float a_odd) {
    v0 *= a_even;
    v1 *= a_even;
    v4 *= a_even;
    v5 *= a_even;
    v2 *= a_odd;
    v3 *= a_odd;
    v6 *= a_odd;
    v7 *= a_odd;
  }

  __device__ __forceinline__ void store_half_smem(__half* dst, int32_t stride,
                                                  int32_t r_e, int32_t r_o,
                                                  int32_t col_base,
                                                  float inv_l_e,
                                                  float inv_l_o) const {
    *reinterpret_cast<half2*>(dst + r_e * stride + col_base + 0) =
        __floats2half2_rn(v0 * inv_l_e, v1 * inv_l_e);
    *reinterpret_cast<half2*>(dst + r_e * stride + col_base + 4) =
        __floats2half2_rn(v4 * inv_l_e, v5 * inv_l_e);
    *reinterpret_cast<half2*>(dst + r_o * stride + col_base + 0) =
        __floats2half2_rn(v2 * inv_l_o, v3 * inv_l_o);
    *reinterpret_cast<half2*>(dst + r_o * stride + col_base + 4) =
        __floats2half2_rn(v6 * inv_l_o, v7 * inv_l_o);
  }

  __device__ __forceinline__ void store_fp32_global(
      float* dst_e, float* dst_o, bool active_e, bool active_o,
      int32_t col_base, float inv_l_e, float inv_l_o) const {
    if (active_e) {
      *reinterpret_cast<float2*>(dst_e + col_base + 0) =
          make_float2(v0 * inv_l_e, v1 * inv_l_e);
      *reinterpret_cast<float2*>(dst_e + col_base + 4) =
          make_float2(v4 * inv_l_e, v5 * inv_l_e);
    }
    if (active_o) {
      *reinterpret_cast<float2*>(dst_o + col_base + 0) =
          make_float2(v2 * inv_l_o, v3 * inv_l_o);
      *reinterpret_cast<float2*>(dst_o + col_base + 4) =
          make_float2(v6 * inv_l_o, v7 * inv_l_o);
    }
  }
};

template <int kHeadDim>
struct FlashOAccum;

template <>
struct FlashOAccum<256> {
  MmaTile8x32 t0, t1, t2, t3, t4, t5, t6, t7;
  __device__ __forceinline__ void zero() {
    t0.zero();
    t1.zero();
    t2.zero();
    t3.zero();
    t4.zero();
    t5.zero();
    t6.zero();
    t7.zero();
  }
  __device__ __forceinline__ void scale_rows(float a_e, float a_o) {
    t0.scale_rows(a_e, a_o);
    t1.scale_rows(a_e, a_o);
    t2.scale_rows(a_e, a_o);
    t3.scale_rows(a_e, a_o);
    t4.scale_rows(a_e, a_o);
    t5.scale_rows(a_e, a_o);
    t6.scale_rows(a_e, a_o);
    t7.scale_rows(a_e, a_o);
  }
  __device__ __forceinline__ void store_half_smem(__half* dst, int32_t r_e,
                                                  int32_t r_o, int32_t c0,
                                                  float inv_e,
                                                  float inv_o) const {
    t0.store_half_smem(dst, 256, r_e, r_o, 0 + c0, inv_e, inv_o);
    t1.store_half_smem(dst, 256, r_e, r_o, 32 + c0, inv_e, inv_o);
    t2.store_half_smem(dst, 256, r_e, r_o, 64 + c0, inv_e, inv_o);
    t3.store_half_smem(dst, 256, r_e, r_o, 96 + c0, inv_e, inv_o);
    t4.store_half_smem(dst, 256, r_e, r_o, 128 + c0, inv_e, inv_o);
    t5.store_half_smem(dst, 256, r_e, r_o, 160 + c0, inv_e, inv_o);
    t6.store_half_smem(dst, 256, r_e, r_o, 192 + c0, inv_e, inv_o);
    t7.store_half_smem(dst, 256, r_e, r_o, 224 + c0, inv_e, inv_o);
  }
  __device__ __forceinline__ void store_fp32_global(float* dst_e, float* dst_o,
                                                    bool active_e,
                                                    bool active_o, int32_t c0,
                                                    float inv_e,
                                                    float inv_o) const {
    t0.store_fp32_global(dst_e, dst_o, active_e, active_o, 0 + c0, inv_e,
                         inv_o);
    t1.store_fp32_global(dst_e, dst_o, active_e, active_o, 32 + c0, inv_e,
                         inv_o);
    t2.store_fp32_global(dst_e, dst_o, active_e, active_o, 64 + c0, inv_e,
                         inv_o);
    t3.store_fp32_global(dst_e, dst_o, active_e, active_o, 96 + c0, inv_e,
                         inv_o);
    t4.store_fp32_global(dst_e, dst_o, active_e, active_o, 128 + c0, inv_e,
                         inv_o);
    t5.store_fp32_global(dst_e, dst_o, active_e, active_o, 160 + c0, inv_e,
                         inv_o);
    t6.store_fp32_global(dst_e, dst_o, active_e, active_o, 192 + c0, inv_e,
                         inv_o);
    t7.store_fp32_global(dst_e, dst_o, active_e, active_o, 224 + c0, inv_e,
                         inv_o);
  }
};
