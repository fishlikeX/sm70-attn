#include "sm70-gdn.cuh"

#include "gated_delta_net.cuh"

// GDN l2-norm prologue fusion (P1): the q/k chains feeding a gated_delta_net
// (build_gdn_l2_norm = rms_norm(eps/n) -> scale(1/sqrt(n)), models.h) can be
// executed inside the recurrent GDN kernel (Prologue template). The reduce was
// fixed to the 8-lane column segment (verify/prologue_microtest.cu: full warp
// over-counts ss by cols_per_warp=4, rel err 5e-1; segment reduce is ulp-level,
// 3.3e-7 vs the rms_norm+scale chain). NOTE: ulp-level, NOT bit-exact -- the
// summation tree differs from rms_norm_f32's block_reduce, so greedy output can
// diverge (measured: acceptance 91% -> 66% at 174k). OFF by default; opt in with
// LLAMA_SM70_GDN_PROLOGUE=1 (A/B above: ON 45.19 tok/s vs OFF 56.77 tok/s).
// Matches the canonical qwen35/qwen3next GDN layer pattern:
//   q_rms = RMS_NORM(view(conv_silu));  q_sc = SCALE(q_rms)  [use 1 -> gdn src0]
//   k_rms = RMS_NORM(view(conv_silu,k));k_sc = SCALE(k_rms)  [use 1 -> gdn src1]
//   gdn   = GATED_DELTA_NET(q_sc, k_sc, ...) as the very next node
// [P1] GDN l2-norm prologue fusion: the q_rms/q_sc/k_rms/k_sc chain feeding a
// gated_delta_net can run inside the recurrent GDN kernel (bit-exact in-kernel
// l2norm, see verify/sm70_gdn_prologue_bitexact.cu). The graph interleaves the
// alpha/beta/gate chain between k_sc and the GDN, so the kernels are not one
// contiguous range: the q_rms node marks the chain as elided, the GDN node
// launches the fused kernel once its g/beta/state inputs have been computed.
struct ggml_cuda_sm70_gdn_pending {
    const ggml_cgraph * graph = nullptr;
    const ggml_tensor *  elide[6] = {};
    int                  n_elide = 0;
    const ggml_tensor *  gdn = nullptr;
    ggml_cuda_gdn_prologue pro;
};
static thread_local ggml_cuda_sm70_gdn_pending g_sm70_gdn_pending;

// match at q_rms; on success records the pending launch (gdn runs later)
bool sm70_gdn_match_prologue(const ggml_cgraph * cgraph, int i) {
    // TODO(sm70): re-port the fusion onto the replay kernel. Upstream replaced
    // the Prologue template argument of gated_delta_net_cuda with replay and
    // dropped ggml_cuda_op_gated_delta_net_fused, so the fused launch has no
    // implementation to call yet. The matching code below lived in ggml-cuda.cu
    // and is intentionally left out until the kernel side exists again; the
    // pending state is kept so the dispatch hook keeps its shape.
    GGML_UNUSED(cgraph);
    GGML_UNUSED(i);

    g_sm70_gdn_pending = ggml_cuda_sm70_gdn_pending{};
    return false;
}

// dispatch hook: skips the elided rms/scale nodes and launches the fused GDN
bool sm70_gdn_dispatch(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, ggml_tensor * node) {
    ggml_cuda_sm70_gdn_pending & p = g_sm70_gdn_pending;

    if (p.graph != cgraph) {
        p = ggml_cuda_sm70_gdn_pending{};
        p.graph = cgraph;
        return false;
    }

    for (int k = 0; k < p.n_elide; k++) {
        if (p.elide[k] == node) {
            return true; // rms/scale elided into the fused GDN
        }
    }

    if (p.gdn != node) {
        return false;
    }

    GGML_UNUSED(ctx);

    // TODO(sm70): launch the fused kernel here once it is re-ported; the state
    // is cleared first so a failed launch does not leak into the next graph.
    p = ggml_cuda_sm70_gdn_pending{};
    return false;
}
