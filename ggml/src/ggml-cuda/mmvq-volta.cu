// Volta (SM70) narrow-batch MMVQ with decode-once / multi-column-shared weights.
// Independent implementation; upstream mmvq.cu and vecdotq.cuh are left untouched.
// Weight decode and integer dot math mirror vecdotq.cuh's vec_dot_*_q8_1 (dp4a + int32 sums);
// only float accumulation order across columns/warps differs (measured l2rel ~1e-7 vs stock).

#include "common.cuh"
#include "common-context.cuh"
#include "mmvq-volta.cuh"
#include "quantize.cuh"
#include "vecdotq.cuh"
#include "quantize-unpack.cuh"
#include "quantize-types.cuh"

#include <cstdint>
#include <cstdlib>

namespace {

template <ggml_type T> struct vdr_of;
// Expand 4 sign bits (bits 0..3 of nibble) into 4 byte masks 0x00/0xFF using 1 IMAD + 1 PRMT
// (replaces __vcmpne4, which is emulated with ~11 SASS instructions on Volta).
static __device__ __forceinline__ int sign_mask4(uint32_t nib4) {
    uint32_t r;
    const uint32_t t = nib4 * 0x10204080u;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(t), "r"(0u), "r"(0xBA98u));
    return (int) r;
}

template <ggml_type T> struct vdr_of;
template <> struct vdr_of<GGML_TYPE_IQ3_S>   { static constexpr int value = VDR_IQ3_S_Q8_1_MMVQ; };
template <> struct vdr_of<GGML_TYPE_IQ3_XXS> { static constexpr int value = VDR_IQ3_XXS_Q8_1_MMVQ; };
template <> struct vdr_of<GGML_TYPE_IQ4_XS>  { static constexpr int value = VDR_IQ4_XS_Q8_1_MMVQ; };
template <> struct vdr_of<GGML_TYPE_Q4_K>    { static constexpr int value = VDR_Q4_K_Q8_1_MMVQ; };
template <> struct vdr_of<GGML_TYPE_Q2_K>    { static constexpr int value = VDR_Q2_K_Q8_1_MMVQ; };
template <> struct vdr_of<GGML_TYPE_Q3_K>    { static constexpr int value = VDR_Q3_K_Q8_1_MMVQ; };
template <> struct vdr_of<GGML_TYPE_Q6_K>    { static constexpr int value = VDR_Q6_K_Q8_1_MMVQ; };
template <> struct vdr_of<GGML_TYPE_Q8_0>    { static constexpr int value = VDR_Q8_0_Q8_1_MMVQ; };

template <ggml_type T> struct TypeOps;

// ---------------- IQ3_S ----------------
template <>
struct TypeOps<GGML_TYPE_IQ3_S> {
    static constexpr int lut_ints = 512; // iq3s_grid is 512 uint32
    using block_t = block_iq3_s;

    struct Dec {
        int wl[4];
        int wh[4];
        int isc;
        float dw;
    };

    static __device__ __forceinline__ void stage_lut(int * s_lut) {
        if constexpr (true) {
            const int4 * src = (const int4 *) iq3s_grid;
            int4 * dst = (int4 *) s_lut;
            for (int i = threadIdx.x; i < lut_ints / 4; i += blockDim.x) {
                dst[i] = src[i];
            }
        }
    }

    static __device__ __forceinline__ void decode(Dec & d, const void * vx_base, const int kbx_idx, const int iqs, const int * lut) {
        const block_iq3_s * bq3 = (const block_iq3_s *) vx_base + kbx_idx;
        const int2 qs_packed = make_int2(get_int_b2(bq3->qs, iqs + 0), get_int_b2(bq3->qs, iqs + 1));
        const uint8_t * qs = (const uint8_t *) &qs_packed;
        const int qh = bq3->qh[iqs/2];
        const int signs_packed_32 = get_int_b2(bq3->signs, iqs/2);
        const uint32_t sgn32 = (uint32_t) signs_packed_32;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int g0 = lut[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)];
            const int g1 = lut[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)];
            const uint32_t n0 = (sgn32 >> (4 * l0)) & 0xFu;
            const uint32_t n1 = (sgn32 >> (4 * (l0 + 1))) & 0xFu;
            const int signs0 = sign_mask4(n0);
            const int signs1 = sign_mask4(n1);
            d.wl[l0/2] = __vsub4(g0 ^ signs0, signs0);
            d.wh[l0/2] = __vsub4(g1 ^ signs1, signs1);
        }
        d.isc = 1 + 2*((bq3->scales[iqs/4] >> ((iqs << 1) & 0x04)) & 0x0F);
        d.dw = __half2float(bq3->d);
    }

    struct Act { int u[8]; float dq8; };
    static __device__ __forceinline__ void load_act(Act & a, const block_q8_1 * bq8_1, int iqs) {
#pragma unroll
        for (int l = 0; l < 8; ++l) a.u[l] = get_int_b4(bq8_1[iqs/2].qs, l);
        a.dq8 = __low2float(bq8_1[iqs/2].ds);
    }
    static __device__ __forceinline__ float dot_act(const Dec & d, const Act & a) {
        int sumi = 0;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            sumi = ggml_cuda_dp4a(d.wl[t], a.u[2*t + 0], sumi);
            sumi = ggml_cuda_dp4a(d.wh[t], a.u[2*t + 1], sumi);
        }
        sumi *= d.isc;
        const float df = d.dw * a.dq8;
        return df * (float) sumi;
    }
};

// ---------------- IQ3_XXS ----------------
template <>
struct TypeOps<GGML_TYPE_IQ3_XXS> {
    static constexpr int lut_ints = 256; // iq3xxs_grid is 256 uint32
    using block_t = block_iq3_xxs;

    struct Dec {
        int wl[4];
        int wh[4];
        int ls;
        float dw;
    };

    static __device__ __forceinline__ void stage_lut(int * s_lut) {
        const int4 * src = (const int4 *) iq3xxs_grid;
        int4 * dst = (int4 *) s_lut;
        for (int i = threadIdx.x; i < lut_ints / 4; i += blockDim.x) {
            dst[i] = src[i];
        }
    }

    static __device__ __forceinline__ void decode(Dec & d, const void * vx_base, const int kbx_idx, const int iqs, const int * lut) {
        const block_iq3_xxs * bq3 = (const block_iq3_xxs *) vx_base + kbx_idx;
        const int2 q3_packed = make_int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs+1));
        const uint8_t * q3 = (const uint8_t *) &q3_packed;
        const uint32_t aux32 = get_int_b2(bq3->qs, QK_K/16 + iqs/2);
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int gp0 = lut[q3[l0 + 0]];
            const int gp1 = lut[q3[l0 + 1]];
            const uint8_t vk = aux32 >> (7*l0/2);
            const uint32_t sb = (uint32_t) vk ^ ((uint32_t) (__popc(vk) & 1) << 7);
            const int signs0 = sign_mask4(sb & 0xFu);
            const int signs1 = sign_mask4((sb >> 4) & 0xFu);
            d.wl[l0/2] = __vsub4(gp0 ^ signs0, signs0);
            d.wh[l0/2] = __vsub4(gp1 ^ signs1, signs1);
        }
        d.ls = aux32 >> 28;
        d.dw = __half2float(bq3->d);
    }

    struct Act { int u[8]; float dq8; };
    static __device__ __forceinline__ void load_act(Act & a, const block_q8_1 * bq8_1, int iqs) {
#pragma unroll
        for (int l = 0; l < 8; ++l) a.u[l] = get_int_b4(bq8_1[iqs/2].qs, l);
        a.dq8 = __low2float(bq8_1[iqs/2].ds);
    }
    static __device__ __forceinline__ float dot_act(const Dec & d, const Act & a) {
        int sumi = 0;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            sumi = ggml_cuda_dp4a(d.wl[t], a.u[2*t + 0], sumi);
            sumi = ggml_cuda_dp4a(d.wh[t], a.u[2*t + 1], sumi);
        }
        sumi = (d.ls*sumi + sumi/2)/2;
        const float df = d.dw * a.dq8;
        return df * (float) sumi;
    }
};

// ---------------- IQ4_XS ----------------
template <>
struct TypeOps<GGML_TYPE_IQ4_XS> {
    using block_t = block_iq4_xs;
    static constexpr int lut_ints = 0; // uses get_int_from_table_16 directly

    struct Dec {
        int vx[4];
        int vy[4];
        int lsm;
        float dw;
    };

    static __device__ __forceinline__ void stage_lut(int * /*s_lut*/) {}

    static __device__ __forceinline__ void decode(Dec & d, const void * vx_base, const int kbx_idx, const int iqs, const int * /*lut*/) {
        const block_iq4_xs * bq4 = (const block_iq4_xs *) vx_base + kbx_idx;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int aux_q4 = get_int_b4(bq4->qs, iqs + j);
            const int2 v = get_int_from_table_16(aux_q4, kvalues_iq4nl);
            d.vx[j] = v.x;
            d.vy[j] = v.y;
        }
        const int ls = ((bq4->scales_l[iqs/8] >> (iqs & 0x04)) & 0x0F) | (((bq4->scales_h >> (iqs/2)) & 0x03) << 4);
        d.lsm = ls - 32;
        d.dw = __half2float(bq4->d);
    }

    struct Act { int u[8]; float dq8; };
    static __device__ __forceinline__ void load_act(Act & a, const block_q8_1 * bq8_1, int iqs) {
#pragma unroll
        for (int l = 0; l < 8; ++l) a.u[l] = get_int_b4(bq8_1[iqs/4].qs, l);
        a.dq8 = __low2float(bq8_1[iqs/4].ds);
    }
    static __device__ __forceinline__ float dot_act(const Dec & d, const Act & a) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sumi = ggml_cuda_dp4a(d.vx[j], a.u[j + 0], sumi);
            sumi = ggml_cuda_dp4a(d.vy[j], a.u[j + 4], sumi);
        }
        sumi *= d.lsm;
        const float df = d.dw * a.dq8;
        return df * (float) sumi;
    }
};

// ---------------- Q4_K ----------------
template <>
struct TypeOps<GGML_TYPE_Q4_K> {
    using block_t = block_q4_K;
    static constexpr int lut_ints = 0;

    struct Dec {
        int vw0[QR4_K];
        int vw1[QR4_K];
        int sc[QR4_K];
        int m[QR4_K];
        float dm0, dm1;
        int bq8_offset;
    };

    static __device__ __forceinline__ void stage_lut(int * /*s_lut*/) {}

    static __device__ __forceinline__ void decode(Dec & d, const void * vx_base, const int kbx_idx, const int iqs, const int * /*lut*/) {
        const block_q4_K * bq4_K = (const block_q4_K *) vx_base + kbx_idx;
        const int bq8_offset = QR4_K * ((iqs/2) / (QI8_1/2));
        d.bq8_offset = bq8_offset;
        const int * q4 = (const int *)(bq4_K->qs + 16 * bq8_offset + 4 * ((iqs/2)%4));
        const int v[2] = { q4[0], q4[4] };

        const uint16_t * scales = (const uint16_t *)bq4_K->scales;
        const int j  = bq8_offset/2;
        const int jm = j & 1;
        const uint32_t s0 = scales[jm + 0];
        const uint32_t s2 = scales[jm + 2];
        const uint32_t s4 = scales[jm + 4];
        const uint32_t hi = (uint32_t) -(int32_t) (j >= 2);
        uint16_t aux[2];
        aux[0] = (uint16_t) (((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        aux[1] = (uint16_t) (((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        const uint8_t * sc = (const uint8_t *)aux;
        const uint8_t * m  = sc + 2;
#pragma unroll
        for (int i = 0; i < QR4_K; ++i) {
            d.sc[i]  = (int) sc[i];
            d.m[i]   = (int) m[i];
            d.vw0[i] = (v[0] >> (4*i)) & 0x0F0F0F0F;
            d.vw1[i] = (v[1] >> (4*i)) & 0x0F0F0F0F;
        }
        const float2 dm2 = __half22float2(bq4_K->dm);
        d.dm0 = dm2.x;
        d.dm1 = dm2.y;
    }

    struct Act { int u[2*QR4_K]; float d8[QR4_K]; };
    static __device__ __forceinline__ void load_act(Act & a, const block_q8_1 * bq8_1, int iqs, int bq8_offset) {
#pragma unroll
        for (int i = 0; i < QR4_K; ++i) {
            const block_q8_1 * bq8i = bq8_1 + bq8_offset + i;
            a.d8[i] = __low2float(bq8i->ds);
            const int * q8 = (const int *)bq8i->qs + ((iqs/2)%4);
            a.u[2*i+0] = q8[0];
            a.u[2*i+1] = q8[4];
        }
    }
    static __device__ __forceinline__ float dot_act(const Dec & d, const Act & a) {
        float sumf_d = 0.0f;
        float sumf_m = 0.0f;
#pragma unroll
        for (int i = 0; i < QR4_K; ++i) {
            const int dot1 = ggml_cuda_dp4a(d.vw1[i], a.u[2*i+1], ggml_cuda_dp4a(d.vw0[i], a.u[2*i+0], 0));
            const int dot2 = ggml_cuda_dp4a(0x01010101, a.u[2*i+1], ggml_cuda_dp4a(0x01010101, a.u[2*i+0], 0));
            sumf_d += a.d8[i] * (dot1 * d.sc[i]);
            sumf_m += a.d8[i] * (dot2 * d.m[i]);
        }
        return d.dm0*sumf_d - d.dm1*sumf_m;
    }
};

// ---------------- Q2_K ----------------
template <>
struct TypeOps<GGML_TYPE_Q2_K> {
    using block_t = block_q2_K;
    static constexpr int lut_ints = 0;

    struct Dec {
        int vw[QR2_K][2];
        int scales[2];
        float dm0, dm1;
        int bq8_offset;
        int iqs8;
    };

    static __device__ __forceinline__ void stage_lut(int * /*s_lut*/) {}

    static __device__ __forceinline__ void decode(Dec & d, const void * vx_base, const int kbx_idx, const int iqs, const int * /*lut*/) {
        const block_q2_K * bq2_K = (const block_q2_K *) vx_base + kbx_idx;
        d.bq8_offset = QR2_K * (iqs / QI8_1);
        d.iqs8 = iqs % QI8_1;
        const int sc_shift = 8 * (d.iqs8 / (QI8_1/2));
        d.scales[0] = get_int_b4(bq2_K->scales, 2*(iqs / QI8_1) + 0) >> sc_shift;
        d.scales[1] = get_int_b4(bq2_K->scales, 2*(iqs / QI8_1) + 1) >> sc_shift;
        int v[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) { v[j] = get_int_b4(bq2_K->qs, iqs + j); }
#pragma unroll
        for (int i = 0; i < QR2_K; ++i) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                d.vw[i][j] = (v[j] >> (2*i)) & 0x03030303;
            }
        }
        const float2 dm2 = __half22float2(bq2_K->dm);
        d.dm0 = dm2.x;
        d.dm1 = dm2.y;
    }

    struct Act { int u[2*QR2_K]; float d8[QR2_K]; };
    static __device__ __forceinline__ void load_act(Act & a, const block_q8_1 * bq8_1, int iqs, int bq8_offset, int iqs8) {
#pragma unroll
        for (int i = 0; i < QR2_K; ++i) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                a.u[2*i + j] = get_int_b4(bq8_1[bq8_offset + i].qs, iqs8 + j);
            }
            a.d8[i] = __low2float(bq8_1[bq8_offset + i].ds);
        }
    }
    static __device__ __forceinline__ float dot_act(const Dec & d, const Act & a) {
        float sumf_d = 0.0f;
        float sumf_m = 0.0f;
#pragma unroll
        for (int i = 0; i < QR2_K; ++i) {
            const int sc = d.scales[i/2] >> (16*(i%2));
            int sumi_d = 0;
            int sumi_m = 0;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                sumi_d = ggml_cuda_dp4a(d.vw[i][j], a.u[2*i + j], sumi_d);
                sumi_m = ggml_cuda_dp4a(0x01010101, a.u[2*i + j], sumi_m);
            }
            sumf_d += a.d8[i] * (sumi_d * (sc & 0xF));
            sumf_m += a.d8[i] * (sumi_m * ((sc >> 4) & 0xF));
        }
        return d.dm0*sumf_d - d.dm1*sumf_m;
    }
};

// ---------------- Q3_K ----------------
template <>
struct TypeOps<GGML_TYPE_Q3_K> {
    using block_t = block_q3_K;
    static constexpr int lut_ints = 0;

    struct Dec {
        int vw[4][2];
        int sc[4];
        float d;
    };

    static __device__ __forceinline__ void stage_lut(int * /*s_lut*/) {}

    static __device__ __forceinline__ void decode(Dec & d, const void * vx_base, const int kbx_idx, const int iqs, const int * /*lut*/) {
        const block_q3_K * bq3_K = (const block_q3_K *) vx_base + kbx_idx;
        const int bq8_offset = QR3_K * (iqs / (QI3_K / 2));
        const int iqs8 = iqs % QI8_1;
        int vl[2], vh[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            vl[j] = get_int_b2(bq3_K->qs, iqs + j);
            vh[j] = get_int_b2(bq3_K->hmask, iqs8 + j) >> bq8_offset;
        }
        const int sc_shift = 8 * (iqs8 / (QI8_1 / 2)) + 4 * (iqs / (QI3_K / 2));
        int scales[3];
#pragma unroll
        for (int l = 0; l < 3; ++l) {
            scales[l] = get_int_b2(bq3_K->scales, l) >> sc_shift;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int sc_low  = (scales[i / 2] >> (16 * (i % 2))) & 0x0F;
            const int sc_high = (scales[2] >> (16 * (i % 2) + 2 * (i / 2))) & 0x03;
            d.sc[i] = (sc_low | (sc_high << 4)) - 32;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int vil = (vl[j] >> (2 * i)) & 0x03030303;
                const int vih = ((vh[j] >> i) << 2) & 0x04040404;
                d.vw[i][j] = vil | vih;
            }
        }
        d.d = __half2float(bq3_K->d);
    }

    // Precompute the -32 offset sum per q8_1 group once per activation column (instead of once per row).
    struct Act { int u[8]; float d8[4]; int bias[4]; };
    static __device__ __forceinline__ void load_act(Act & a, const block_q8_1 * bq8_1, int iqs) {
        const int bq8_offset = QR3_K * (iqs / (QI3_K / 2));
        const int iqs8 = iqs % QI8_1;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            a.u[2 * i + 0] = get_int_b4(bq8_1[bq8_offset + i].qs, iqs8 + 0);
            a.u[2 * i + 1] = get_int_b4(bq8_1[bq8_offset + i].qs, iqs8 + 1);
            a.d8[i] = __low2float(bq8_1[bq8_offset + i].ds);
            a.bias[i] = ggml_cuda_dp4a(0xFCFCFCFC, a.u[2 * i + 1], ggml_cuda_dp4a(0xFCFCFCFC, a.u[2 * i + 0], 0));
        }
    }
    static __device__ __forceinline__ float dot_act(const Dec & d, const Act & a) {
        float sumf = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int sumi = ggml_cuda_dp4a(d.vw[i][0], a.u[2 * i + 0], 0);
            sumi = ggml_cuda_dp4a(d.vw[i][1], a.u[2 * i + 1], sumi);
            sumi += a.bias[i];
            sumf += a.d8[i] * (sumi * d.sc[i]);
        }
        return d.d * sumf;
    }
};

// ---------------- Q6_K ----------------
template <>
struct TypeOps<GGML_TYPE_Q6_K> {
    using block_t = block_q6_K;
    static constexpr int lut_ints = 0;

    struct Dec { int vw[2][2]; int sc[2]; float d; };
    static __device__ __forceinline__ void stage_lut(int * /*s_lut*/) {}

    static __device__ __forceinline__ void decode(Dec & d, const void * vx_base, const int kbx_idx, const int iqs, const int * /*lut*/) {
        const block_q6_K * bq6_K = (const block_q6_K *) vx_base + kbx_idx;
        const int scale_offset = (QI6_K/4) * (iqs / (QI6_K/2)) + (iqs % (QI6_K/2)) / (QI6_K/8);
        const int vh_shift = 2 * ((iqs % (QI6_K/2)) / (QI6_K/4));
        const int8_t * scales = bq6_K->scales + scale_offset;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int vl = get_int_b2(bq6_K->ql, iqs + j);
            const int vh = get_int_b2(bq6_K->qh, (QI6_K/4) * (iqs / (QI6_K/2)) + iqs % (QI6_K/4) + j) >> vh_shift;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int vil = (vl >> (4*i)) & 0x0F0F0F0F;
                const int vih = ((vh >> (4*i)) << 4) & 0x30303030;
                d.vw[i][j] = vil | vih;
            }
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) d.sc[i] = scales[4*i];
        d.d = __half2float(bq6_K->d);
    }

    struct Act { int u[4]; float d8[2]; int bias[2]; };
    static __device__ __forceinline__ void load_act(Act & a, const block_q8_1 * bq8_1, int iqs) {
        const int bq8_offset = 2 * QR6_K * (iqs / (QI6_K/2)) + (iqs % (QI6_K/2)) / (QI6_K/4);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            a.u[2*i+0] = get_int_b4(bq8_1[bq8_offset + 2*i].qs, iqs % QI8_1 + 0);
            a.u[2*i+1] = get_int_b4(bq8_1[bq8_offset + 2*i].qs, iqs % QI8_1 + 1);
            a.d8[i] = __low2float(bq8_1[bq8_offset + 2*i].ds);
            a.bias[i] = ggml_cuda_dp4a(0xE0E0E0E0, a.u[2*i+1], ggml_cuda_dp4a(0xE0E0E0E0, a.u[2*i+0], 0));
        }
    }
    static __device__ __forceinline__ float dot_act(const Dec & d, const Act & a) {
        float sumf = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int sumi = ggml_cuda_dp4a(d.vw[i][0], a.u[2*i+0], 0);
            sumi = ggml_cuda_dp4a(d.vw[i][1], a.u[2*i+1], sumi);
            sumi += a.bias[i];
            sumf += a.d8[i] * (sumi * d.sc[i]);
        }
        return d.d * sumf;
    }
};

// ---------------- Q8_0 ----------------
template <>
struct TypeOps<GGML_TYPE_Q8_0> {
    using block_t = block_q8_0;
    static constexpr int lut_ints = 0;

    struct Dec { int v0, v1; float d; };
    static __device__ __forceinline__ void stage_lut(int * /*s_lut*/) {}

    static __device__ __forceinline__ void decode(Dec & d, const void * vx_base, const int kbx_idx, const int iqs, const int * /*lut*/) {
        const block_q8_0 * bq = (const block_q8_0 *) vx_base + kbx_idx;
        d.v0 = get_int_b2(bq->qs, iqs + 0);
        d.v1 = get_int_b2(bq->qs, iqs + 1);
        d.d = __half2float(bq->d);
    }

    struct Act { int u0, u1; float dq8; };
    static __device__ __forceinline__ void load_act(Act & a, const block_q8_1 * bq8_1, int iqs) {
        a.u0 = get_int_b4(bq8_1[0].qs, iqs + 0);
        a.u1 = get_int_b4(bq8_1[0].qs, iqs + 1);
        a.dq8 = __low2float(bq8_1[0].ds);
    }
    static __device__ __forceinline__ float dot_act(const Dec & d, const Act & a) {
        int sumi = ggml_cuda_dp4a(d.v1, a.u1, ggml_cuda_dp4a(d.v0, a.u0, 0));
        return (d.d * a.dq8) * (float) sumi;
    }
};

template <ggml_type T, typename Ops>
static __device__ __forceinline__ void load_act_dispatch(typename Ops::Act & a, const block_q8_1 * bq8_col, int iqs) {
    if constexpr (T == GGML_TYPE_Q4_K) {
        const int bq8_offset = QR4_K * ((iqs/2) / (QI8_1/2));
        Ops::load_act(a, bq8_col, iqs, bq8_offset);
    } else if constexpr (T == GGML_TYPE_Q2_K) {
        const int bq8_offset = QR2_K * (iqs / QI8_1);
        const int iqs8 = iqs % QI8_1;
        Ops::load_act(a, bq8_col, iqs, bq8_offset, iqs8);
    } else {
        Ops::load_act(a, bq8_col, iqs);
    }
}

template <typename T>
static __device__ __forceinline__ T warp_sum(T v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

// Clean 32-bit CTA MMVQ skeleton (matches mmvq.cu addressing and STACK:0 codegen)
template <ggml_type TYPE, int NC, int NWARPS, int RPB, bool SMEM_LUT>
__launch_bounds__(32 * NWARPS, 1)
__global__ void mmvq_volta_kernel(
        const void * __restrict__ vx_ptr,
        const void * __restrict__ vy_ptr,
        float * __restrict__ dst_ptr,
        const uint32_t ncols_x,
        const uint32_t nrows_x,
        const uint32_t stride_row_x,
        const uint32_t stride_col_y,
        const uint32_t stride_col_dst) {
    using Ops = TypeOps<TYPE>;
    constexpr int qk = ggml_cuda_type_traits<TYPE>::qk;
    constexpr int qi = ggml_cuda_type_traits<TYPE>::qi;
    constexpr int vdr = vdr_of<TYPE>::value;

    const int * lut_ptr = nullptr;
    if constexpr (SMEM_LUT && Ops::lut_ints > 0) {
        __shared__ __align__(16) int s_lut[Ops::lut_ints];
        Ops::stage_lut(s_lut);
        __syncthreads();
        lut_ptr = s_lut;
    } else if constexpr (!SMEM_LUT) {
        if constexpr (TYPE == GGML_TYPE_IQ3_S) { lut_ptr = (const int *) iq3s_grid; }
        if constexpr (TYPE == GGML_TYPE_IQ3_XXS) { lut_ptr = (const int *) iq3xxs_grid; }
    }

    const int tid = 32 * threadIdx.y + threadIdx.x;
    const int row0 = RPB * (int) blockIdx.x;
    const int nrows_dst = (int) nrows_x;
    const int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * NWARPS * 32 / qi;
    static_assert(qi % vdr == 0 && (vdr * NWARPS * 32) % qi == 0, "bad K partition");

    const block_q8_1 * GGML_CUDA_RESTRICT y = (const block_q8_1 *) vy_ptr;
    int row_off[RPB];
#pragma unroll
    for (int i = 0; i < RPB; ++i) {
        const int r = row0 + i < nrows_dst ? row0 + i : nrows_dst - 1;
        row_off[i] = (int) ((uint32_t) r * stride_row_x);
    }

    float tmp[NC][RPB] = {{0.0f}};

    for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        const int kqs = vdr * (tid % (qi/vdr));

        typename Ops::Dec dec[RPB];
#pragma unroll
        for (int i = 0; i < RPB; ++i) {
            Ops::decode(dec[i], vx_ptr, row_off[i] + kbx, kqs, lut_ptr);
        }
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            typename Ops::Act a;
            load_act_dispatch<TYPE, Ops>(a, &y[j * (int) stride_col_y + kby], kqs);
#pragma unroll
            for (int i = 0; i < RPB; ++i) {
                tmp[j][i] += Ops::dot_act(dec[i], a);
            }
        }
    }

    __shared__ float tmp_shared[NWARPS > 1 ? NWARPS - 1 : 1][NC][RPB][32];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < NC; ++j) {
#pragma unroll
            for (int i = 0; i < RPB; ++i) tmp_shared[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) return;

#pragma unroll
    for (int j = 0; j < NC; ++j) {
#pragma unroll
        for (int i = 0; i < RPB; ++i) {
#pragma unroll
            for (int l = 0; l < NWARPS - 1; ++l) tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == (uint32_t) i && (row0 + i) < nrows_dst) {
                dst_ptr[j * (size_t) stride_col_dst + row0 + i] = tmp[j][i];
            }
        }
    }
}


// Exact (type, nc, K, M) extension table for wider verify batches (nc 2..12, targeting MMQ cross-over points).
// Each entry beat stock dispatch in same-run interleaved benchmarks on V100-SXM2 (>=3% margin); the single macro list keeps matching and launch in sync.
#define VOLTA_EXT_RULES(M) \
    M(GGML_TYPE_IQ3_S,  7, 4096, 6656, 2, 2, true) \
    M(GGML_TYPE_IQ3_S,  7, 6656, 4096, 2, 2, true) \
    M(GGML_TYPE_IQ3_S,  7, 6656, 19968, 2, 2, true) \
    M(GGML_TYPE_IQ3_S,  7, 19968, 6656, 2, 4, true) \
    M(GGML_TYPE_IQ3_S,  8, 4096, 6656, 2, 2, true) \
    M(GGML_TYPE_IQ3_S,  8, 6656, 4096, 2, 2, true) \
    M(GGML_TYPE_IQ3_S,  8, 6656, 19968, 2, 2, true) \
    M(GGML_TYPE_IQ3_S,  8, 19968, 6656, 2, 4, true) \
    M(GGML_TYPE_IQ3_S,  9, 4096, 6656, 2, 2, true) \
    M(GGML_TYPE_IQ3_S,  9, 6656, 4096, 2, 2, true) \
    M(GGML_TYPE_IQ3_S,  9, 19968, 6656, 2, 2, true) \
    M(GGML_TYPE_IQ3_S, 10, 4096, 6656, 2, 2, true) \
    M(GGML_TYPE_IQ3_S, 10, 6656, 4096, 2, 2, true) \
    M(GGML_TYPE_IQ3_S, 10, 19968, 6656, 2, 2, true) \
    M(GGML_TYPE_IQ3_XXS,  7, 4096, 6656, 2, 4, true) \
    M(GGML_TYPE_IQ3_XXS,  7, 6656, 4096, 2, 2, true) \
    M(GGML_TYPE_IQ3_XXS,  7, 6656, 19968, 2, 2, true) \
    M(GGML_TYPE_IQ3_XXS,  7, 19968, 6656, 2, 4, true) \
    M(GGML_TYPE_IQ3_XXS,  8, 4096, 6656, 2, 2, true) \
    M(GGML_TYPE_IQ3_XXS,  8, 6656, 4096, 2, 2, true) \
    M(GGML_TYPE_IQ3_XXS,  8, 6656, 19968, 2, 2, true) \
    M(GGML_TYPE_IQ3_XXS,  8, 19968, 6656, 2, 4, true) \
    M(GGML_TYPE_IQ3_XXS,  9, 4096, 6656, 2, 2, true) \
    M(GGML_TYPE_IQ3_XXS,  9, 6656, 4096, 2, 2, true) \
    M(GGML_TYPE_IQ3_XXS,  9, 6656, 19968, 2, 2, true) \
    M(GGML_TYPE_IQ3_XXS,  9, 19968, 6656, 2, 2, true) \
    M(GGML_TYPE_IQ3_XXS, 10, 4096, 6656, 2, 2, true) \
    M(GGML_TYPE_IQ3_XXS, 10, 6656, 4096, 2, 2, true) \
    M(GGML_TYPE_IQ3_XXS, 10, 19968, 6656, 2, 2, true) \
    M(GGML_TYPE_IQ4_XS,  7, 4096, 6656, 2, 4, false) \
    M(GGML_TYPE_IQ4_XS,  7, 6656, 19968, 2, 4, false) \
    M(GGML_TYPE_IQ4_XS,  7, 6656, 202048, 2, 4, false) \
    M(GGML_TYPE_IQ4_XS,  7, 19968, 6656, 2, 4, false) \
    M(GGML_TYPE_IQ4_XS,  8, 6656, 19968, 2, 4, false) \
    M(GGML_TYPE_IQ4_XS,  8, 19968, 6656, 2, 4, false) \
    M(GGML_TYPE_IQ4_XS,  9, 4096, 6656, 2, 2, false) \
    M(GGML_TYPE_IQ4_XS,  9, 6656, 4096, 2, 2, false) \
    M(GGML_TYPE_IQ4_XS,  9, 6656, 19968, 2, 2, false) \
    M(GGML_TYPE_IQ4_XS,  9, 6656, 202048, 2, 2, false) \
    M(GGML_TYPE_IQ4_XS,  9, 19968, 6656, 2, 2, false) \
    M(GGML_TYPE_IQ4_XS, 10, 4096, 6656, 2, 2, false) \
    M(GGML_TYPE_IQ4_XS, 10, 6656, 4096, 2, 2, false) \
    M(GGML_TYPE_IQ4_XS, 10, 6656, 202048, 2, 2, false) \
    M(GGML_TYPE_IQ4_XS, 10, 19968, 6656, 2, 2, false) \
    M(GGML_TYPE_Q2_K,  5, 6656, 4096, 2, 2, false) \
    M(GGML_TYPE_Q2_K,  6, 6656, 4096, 2, 4, false) \
    M(GGML_TYPE_Q3_K,  2, 4096, 6656, 2, 4, false) \
    M(GGML_TYPE_Q3_K,  2, 6656, 19968, 2, 4, false) \
    M(GGML_TYPE_Q3_K,  2, 19968, 6656, 2, 4, false) \
    M(GGML_TYPE_Q3_K,  3, 4096, 6656, 2, 4, false) \
    M(GGML_TYPE_Q3_K,  3, 6656, 4096, 2, 4, false) \
    M(GGML_TYPE_Q3_K,  3, 6656, 19968, 2, 4, false) \
    M(GGML_TYPE_Q3_K,  3, 19968, 6656, 2, 4, false) \
    M(GGML_TYPE_Q3_K,  4, 4096, 6656, 2, 4, false) \
    M(GGML_TYPE_Q3_K,  4, 6656, 19968, 2, 4, false) \
    M(GGML_TYPE_Q3_K,  4, 19968, 6656, 2, 4, false) \
    M(GGML_TYPE_Q3_K,  5, 4096, 6656, 2, 4, false) \
    M(GGML_TYPE_Q3_K,  5, 6656, 19968, 2, 4, false) \
    M(GGML_TYPE_Q3_K,  5, 19968, 6656, 2, 4, false) \
    M(GGML_TYPE_Q3_K,  6, 4096, 6656, 2, 4, false) \
    M(GGML_TYPE_Q3_K,  6, 6656, 19968, 2, 4, false) \
    M(GGML_TYPE_Q3_K,  6, 19968, 6656, 2, 4, false) \
    M(GGML_TYPE_Q3_K,  7, 4096, 6656, 2, 4, false) \
    M(GGML_TYPE_Q3_K,  7, 6656, 4096, 2, 4, false) \
    M(GGML_TYPE_Q3_K,  7, 19968, 6656, 2, 4, false) \
    M(GGML_TYPE_Q3_K,  8, 4096, 6656, 2, 4, false) \
    M(GGML_TYPE_Q3_K,  8, 19968, 6656, 2, 4, false) \
    M(GGML_TYPE_Q4_K,  6, 4096, 6656, 2, 2, false) \
    M(GGML_TYPE_Q4_K,  6, 6656, 4096, 2, 2, false) \
    M(GGML_TYPE_Q4_K,  6, 19968, 6656, 2, 2, false) \
    M(GGML_TYPE_Q4_K,  7, 4096, 6656, 2, 2, false) \
    M(GGML_TYPE_Q4_K,  7, 6656, 4096, 2, 2, false) \
    M(GGML_TYPE_Q4_K,  7, 19968, 6656, 2, 2, false) \
    M(GGML_TYPE_Q4_K,  8, 4096, 6656, 2, 2, false) \
    M(GGML_TYPE_Q4_K,  8, 6656, 4096, 2, 2, false) \
    M(GGML_TYPE_Q4_K,  9, 4096, 6656, 2, 2, false) \
    M(GGML_TYPE_Q6_K,  8, 6656, 202048, 2, 2, false) \
    M(GGML_TYPE_Q6_K,  9, 6656, 202048, 2, 2, false) \
    M(GGML_TYPE_Q8_0,  3, 6656, 256, 4, 1, false) \
    M(GGML_TYPE_Q8_0,  5, 6656, 256, 4, 1, false) \
    M(GGML_TYPE_Q8_0,  6, 6656, 256, 4, 1, false) \
    M(GGML_TYPE_Q8_0,  7, 6656, 256, 4, 1, false) \
    M(GGML_TYPE_Q8_0,  8, 6656, 256, 4, 1, false) \
    M(GGML_TYPE_Q8_0,  9, 6656, 256, 4, 1, false) \
    M(GGML_TYPE_Q8_0, 10, 6656, 256, 4, 1, false) \
    M(GGML_TYPE_IQ3_S, 11, 19968, 6656, 2, 2, true) \
    M(GGML_TYPE_IQ3_S, 11, 4096, 6656, 2, 2, true) \
    M(GGML_TYPE_IQ3_S, 11, 6656, 4096, 2, 2, true) \
    M(GGML_TYPE_IQ3_S, 12, 19968, 6656, 2, 2, true) \
    M(GGML_TYPE_IQ3_S, 12, 4096, 6656, 2, 2, true) \
    M(GGML_TYPE_IQ3_XXS, 11, 19968, 6656, 2, 2, true) \
    M(GGML_TYPE_IQ3_XXS, 11, 4096, 6656, 2, 2, true) \
    M(GGML_TYPE_IQ3_XXS, 11, 6656, 4096, 2, 2, true) \
    M(GGML_TYPE_IQ3_XXS, 12, 19968, 6656, 2, 2, true) \
    M(GGML_TYPE_IQ3_XXS, 12, 4096, 6656, 2, 2, true) \
    M(GGML_TYPE_IQ4_XS, 11, 4096, 6656, 2, 2, false) \
    M(GGML_TYPE_IQ4_XS, 11, 19968, 6656, 2, 2, false) \
    M(GGML_TYPE_IQ4_XS, 11, 6656, 4096, 2, 2, false) \
    M(GGML_TYPE_IQ4_XS, 12, 4096, 6656, 2, 2, false) \
    M(GGML_TYPE_Q8_0, 11, 6656, 256, 4, 1, false) \
    M(GGML_TYPE_Q8_0, 12, 6656, 256, 4, 1, false)

static bool try_volta_ext(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    const ggml_type type = src0->type;
    const int K  = (int) src0->ne[0];
    const int M  = (int) dst->ne[0];
    const int nc = (int) src1->ne[1];

    bool hit = false;
#define VOLTA_EXT_MATCH(T, NC, KK, MM, NW, RPB, SM) if (type == (T) && nc == (NC) && K == (KK) && M == (MM)) { hit = true; }
    VOLTA_EXT_RULES(VOLTA_EXT_MATCH)
#undef VOLTA_EXT_MATCH
    if (!hit) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    const int64_t ne10_padded = GGML_PAD(src1->ne[0], MATRIX_ROW_PADDING);
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
    src1_q8_1.alloc((size_t) src1->ne[1] * ne10_padded * sizeof(block_q8_1) / QK8_1);
    quantize_row_q8_1_cuda(src1->data, src1->type, src1_q8_1.get(),
            src1->ne[0], src1->nb[1] / (int64_t) sizeof(float), src1->nb[2] / (int64_t) sizeof(float), src1->nb[3] / (int64_t) sizeof(float),
            ne10_padded, src1->ne[1], 1, 1, stream);

    const int64_t ts0 = ggml_type_size(type);
    const int64_t s01 = src0->nb[1] / (int64_t) ts0;
    const int64_t s11 = ne10_padded / QK8_1;
    const int64_t s1  = dst->nb[1] / (int64_t) sizeof(float);
    const void * vx = src0->data;
    const block_q8_1 * vy = (const block_q8_1 *) src1_q8_1.get();
    float * dst_d = (float *) dst->data;

#define VOLTA_EXT_LAUNCH(T, NC, KK, MM, NW, RPB, SM) \
    if (type == (T) && nc == (NC) && K == (KK) && M == (MM)) { \
        dim3 grid((unsigned) ((M + (RPB) - 1) / (RPB)), 1, 1); \
        dim3 block(32, (NW), 1); \
        mmvq_volta_kernel<T, NC, NW, RPB, SM><<<grid, block, 0, stream>>>( \
                vx, vy, dst_d, (uint32_t) K, (uint32_t) M, (uint32_t) s01, (uint32_t) s11, (uint32_t) s1); \
        return true; \
    }
    VOLTA_EXT_RULES(VOLTA_EXT_LAUNCH)
#undef VOLTA_EXT_LAUNCH

    return false;
}

} // namespace

// Supported Volta narrow-batch dispatch table (verified against stock MMVQ (nw=4, rpb=2) for nc 2..4, (nw=2, rpb=2) for nc=5).
// Each case launches one fixed template configuration tuned on V100-SXM2; every admitted shape beat stock in microbenchmarks.
bool ggml_cuda_mul_mat_vec_q_volta(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    static const int enabled = [] {
        const char * e = std::getenv("GGML_SM70_MMVQ_VOLTA");
        return (e && e[0] == '0') ? 0 : 1;
    }();
    if (!enabled) {
        return false;
    }

    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }
    if (src1->nb[0] != (int64_t) sizeof(float) || dst->nb[0] != (int64_t) sizeof(float)) {
        return false;
    }

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (cc != GGML_CUDA_CC_VOLTA) {
        return false;
    }

    const ggml_type type = src0->type;
    const int K  = (int) src0->ne[0];
    const int M  = (int) dst->ne[0];
    const int nc = (int) src1->ne[1];

    if (K <= 0 || (K % QK_K) != 0 || M <= 0) {
        return false;
    }
    const size_t ts0 = ggml_type_size(type);
    if (src0->nb[1] % (int64_t) ts0 != 0) {
        return false;
    }

    if (try_volta_ext(ctx, src0, src1, dst)) {
        return true;
    }

    switch (type) {
        case GGML_TYPE_IQ3_S:
            if (M < 2048 || nc < 2 || nc > 6) { return false; }
            break;
        case GGML_TYPE_IQ3_XXS:
            if (M < 2048 || nc < 2 || nc > 6) { return false; }
            break;
        case GGML_TYPE_IQ4_XS:
            if (nc == 4 && M >= 4096) { break; }
            if (nc == 3 && M >= 8192) { break; }
            if ((nc == 5 || nc == 6) && M >= 4096) { break; }
            return false;
        case GGML_TYPE_Q2_K:
            if ((nc == 2 || nc == 4) && M >= 4096) { break; }
            return false;
        case GGML_TYPE_Q4_K:
            if (nc == 4 && M >= 8192) { break; }
            return false;
        default:
            return false;
    }

    cudaStream_t stream = ctx.stream();
    const int64_t ne10_padded = GGML_PAD(src1->ne[0], MATRIX_ROW_PADDING);

    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
    src1_q8_1.alloc((size_t) src1->ne[1] * ne10_padded * sizeof(block_q8_1) / QK8_1);
    quantize_row_q8_1_cuda(src1->data, src1->type, src1_q8_1.get(),
            src1->ne[0], src1->nb[1] / (int64_t) sizeof(float), src1->nb[2] / (int64_t) sizeof(float), src1->nb[3] / (int64_t) sizeof(float),
            ne10_padded, src1->ne[1], 1, 1, stream);

    const int64_t s01 = src0->nb[1] / (int64_t) ts0;
    const int64_t s11 = ne10_padded / QK8_1;
    const int64_t s1  = dst->nb[1] / (int64_t) sizeof(float);
    const void * vx = src0->data;
    const block_q8_1 * vy = (const block_q8_1 *) src1_q8_1.get();
    float * dst_d = (float *) dst->data;

#define MMVQ_VOLTA_LAUNCH(T, NC, NW, RPB, SM) \
    if (type == (T) && nc == (NC)) { \
        dim3 grid((unsigned) ((M + (RPB) - 1) / (RPB)), 1, 1); \
        dim3 block(32, (NW), 1); \
        mmvq_volta_kernel<T, NC, NW, RPB, SM><<<grid, block, 0, stream>>>( \
                vx, vy, dst_d, (uint32_t) K, (uint32_t) M, (uint32_t) s01, (uint32_t) s11, (uint32_t) s1); \
        return true; \
    }

    // IQ3_S: NW=2, RPB=4, SMEM for nc 2..4; NW=2, RPB=2, SMEM for nc 5..6
    MMVQ_VOLTA_LAUNCH(GGML_TYPE_IQ3_S,   2, 2, 4, true)
    MMVQ_VOLTA_LAUNCH(GGML_TYPE_IQ3_S,   3, 2, 4, true)
    MMVQ_VOLTA_LAUNCH(GGML_TYPE_IQ3_S,   4, 2, 4, true)
    MMVQ_VOLTA_LAUNCH(GGML_TYPE_IQ3_S,   5, 2, 2, true)
    MMVQ_VOLTA_LAUNCH(GGML_TYPE_IQ3_S,   6, 2, 2, true)

    // IQ3_XXS: NW=2, RPB=4, SMEM for nc 2..4; NW=2, RPB=2, SMEM for nc 5..6
    MMVQ_VOLTA_LAUNCH(GGML_TYPE_IQ3_XXS, 2, 2, 4, true)
    MMVQ_VOLTA_LAUNCH(GGML_TYPE_IQ3_XXS, 3, 2, 4, true)
    MMVQ_VOLTA_LAUNCH(GGML_TYPE_IQ3_XXS, 4, 2, 4, true)
    MMVQ_VOLTA_LAUNCH(GGML_TYPE_IQ3_XXS, 5, 2, 2, true)
    MMVQ_VOLTA_LAUNCH(GGML_TYPE_IQ3_XXS, 6, 2, 2, true)

    // IQ4_XS: NW=2, RPB=4, global LUT-free table lookup
    MMVQ_VOLTA_LAUNCH(GGML_TYPE_IQ4_XS,  3, 2, 4, false)
    MMVQ_VOLTA_LAUNCH(GGML_TYPE_IQ4_XS,  4, 2, 4, false)
    MMVQ_VOLTA_LAUNCH(GGML_TYPE_IQ4_XS,  5, 2, 4, false)
    MMVQ_VOLTA_LAUNCH(GGML_TYPE_IQ4_XS,  6, 2, 4, false)

    // Q2_K: NW=2, RPB=4 for nc 2, 4, 6
    MMVQ_VOLTA_LAUNCH(GGML_TYPE_Q2_K,    2, 2, 4, false)
    MMVQ_VOLTA_LAUNCH(GGML_TYPE_Q2_K,    4, 2, 4, false)
    MMVQ_VOLTA_LAUNCH(GGML_TYPE_Q2_K,    6, 2, 4, false)

    // Q4_K: NW=2, RPB=2 for large M (lm_head etc.) at nc=4
    MMVQ_VOLTA_LAUNCH(GGML_TYPE_Q4_K,    4, 2, 2, false)

#undef MMVQ_VOLTA_LAUNCH

    return false;
}
