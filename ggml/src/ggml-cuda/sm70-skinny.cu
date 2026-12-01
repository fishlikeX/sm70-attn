#include "sm70-skinny.cuh"

#include "ggml-cuda/iq-skinny.cuh"
#include "ggml-cuda/q4k-skinny.cuh"
#include "ggml-cuda/q8-skinny.cuh"

// skinny fallback wrappers (ported from llama.cpp-v100 v100-1.1.1, MIT): repacked weights
// that the small-M skinny kernels cannot handle are expanded to dense F16 and sent back
// through the regular path.
static void ggml_cuda_mul_mat_q8_skinny(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                                        const ggml_tensor * src1, ggml_tensor * dst) {
    if (ggml_cuda_q8_skinny_mul_mat(ctx, src0, src1, dst)) {
        return;
    }

    const int64_t k = src0->ne[0];
    const int64_t n = src0->ne[1];
    ggml_cuda_pool_alloc<half> src0_f16(ctx.pool(), ggml_nelements(src0));
    ggml_cuda_q8_skinny_to_f16(src0, src0_f16.get(), ctx.stream());

    ggml_tensor src0_tmp = *src0;
    src0_tmp.type = GGML_TYPE_F16;
    src0_tmp.data = src0_f16.get();
    src0_tmp.extra = nullptr;
    src0_tmp.nb[0] = sizeof(half);
    src0_tmp.nb[1] = src0_tmp.nb[0] * k;
    src0_tmp.nb[2] = src0_tmp.nb[1] * n;
    src0_tmp.nb[3] = src0_tmp.nb[2];

    ggml_cuda_mul_mat(ctx, &src0_tmp, src1, dst);
}

static void ggml_cuda_mul_mat_q4k_skinny(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                                         const ggml_tensor * src1, ggml_tensor * dst) {
    if (ggml_cuda_q4k_skinny_mul_mat(ctx, src0, src1, dst)) {
        return;
    }

    const int64_t k = src0->ne[0];
    const int64_t n = src0->ne[1];
    ggml_cuda_pool_alloc<half> src0_f16(ctx.pool(), ggml_nelements(src0));
    ggml_cuda_q4k_skinny_to_f16(src0, src0_f16.get(), ctx.stream());

    ggml_tensor src0_tmp = *src0;
    src0_tmp.type = GGML_TYPE_F16;
    src0_tmp.data = src0_f16.get();
    src0_tmp.extra = nullptr;
    src0_tmp.nb[0] = sizeof(half);
    src0_tmp.nb[1] = src0_tmp.nb[0] * k;
    src0_tmp.nb[2] = src0_tmp.nb[1] * n;
    src0_tmp.nb[3] = src0_tmp.nb[2];

    ggml_cuda_mul_mat(ctx, &src0_tmp, src1, dst);
}

// debug isolation switch (temporary): force a class of repacked tensors back onto the
// stock path, so a failure can be attributed to the IQ codecs, the k-quant codecs, or
// the presence of the side buffers themselves
static bool sm70_skinny_debug_stock(const ggml_tensor * t) {
    static const int mode = [] {
        const char * e = getenv("LLAMA_SM70_SKINNY_DEBUG_STOCK");
        return e ? atoi(e) : 0; // 1 = IQ types stock, 2 = k-quant types stock, 3 = both
    }();
    if (mode == 0) {
        return false;
    }
    const bool iq = t->type == GGML_TYPE_IQ3_S || t->type == GGML_TYPE_IQ3_XXS ||
                    t->type == GGML_TYPE_IQ2_XS || t->type == GGML_TYPE_IQ2_S;
    return (mode & 1) ? iq : (mode & 2) ? !iq : false;
}

static void ggml_cuda_mul_mat_iq_skinny(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                                        const ggml_tensor * src1, ggml_tensor * dst) {
    if (sm70_skinny_debug_stock(src0)) {
        ggml_tensor src0_tmp = *src0;
        src0_tmp.extra = nullptr;
        ggml_cuda_mul_mat(ctx, &src0_tmp, src1, dst);
        return;
    }
    // Hybrid policy (measured 2026-10-13): the M>64 expansion path is much faster than
    // the stock mmq/DP4A path (single-V100 pp512 938.8 vs 653.8 t/s with design B) while
    // the small-M skinny kernels do not beat mmq for the IQ types (tg128 24.5-29.8 vs
    // 29.8 t/s). So: M > 64 takes the expansion, M <= 64 stays on the stock path with
    // the ORIGINAL tensor bytes (out-of-place repack keeps them intact).
    const int64_t m = src1->ne[1];
    if (m <= 64) {
        ggml_tensor src0_tmp = *src0;
        src0_tmp.extra = nullptr; // route around the slim wrapper; data is the original tensor
        ggml_cuda_mul_mat(ctx, &src0_tmp, src1, dst);
        return;
    }

    if (ggml_cuda_iq_skinny_mul_mat(ctx, src0, src1, dst)) {
        return;
    }

    // the small-M kernel did not take it: expand the side buffer to dense F16 and use
    // the regular path (same fallback model as the q8/q4k skinny wrappers)
    const int64_t k = src0->ne[0];
    const int64_t n = src0->ne[1];
    ggml_cuda_pool_alloc<half> src0_f16(ctx.pool(), ggml_nelements(src0));
    ggml_cuda_iq_skinny_to_f16(src0, src0_f16.get(), ctx.stream());

    ggml_tensor src0_tmp = *src0;
    src0_tmp.type = GGML_TYPE_F16;
    src0_tmp.data = src0_f16.get();
    src0_tmp.extra = nullptr;
    src0_tmp.nb[0] = sizeof(half);
    src0_tmp.nb[1] = src0_tmp.nb[0] * k;
    src0_tmp.nb[2] = src0_tmp.nb[1] * n;
    src0_tmp.nb[3] = src0_tmp.nb[2];

    ggml_cuda_mul_mat(ctx, &src0_tmp, src1, dst);
}

bool sm70_skinny_try(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                     const ggml_tensor * src1, ggml_tensor * dst) {
    if (ggml_cuda_q8_skinny_is_repacked(src0)) {
        ggml_cuda_mul_mat_q8_skinny(ctx, src0, src1, dst);
        return true;
    }
    if (ggml_cuda_q4k_skinny_is_repacked(src0)) {
        ggml_cuda_mul_mat_q4k_skinny(ctx, src0, src1, dst);
        return true;
    }
    if (ggml_cuda_iq_skinny_is_repacked(src0)) {
        ggml_cuda_mul_mat_iq_skinny(ctx, src0, src1, dst);
        return true;
    }
    return false;
}
