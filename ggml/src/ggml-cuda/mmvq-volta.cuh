#pragma once

#include "common-context.cuh"
#include "mm.cuh"

// Volta-specific multi-column shared-decode MMVQ for narrow batches (MTP verify / speculative verify).
// Returns true if the matmul was handled and launched; returns false (without touching dst) to let the
// caller fall back to stock MMVQ. Controlled by env GGML_SM70_MMVQ_VOLTA (default 1; set 0 to disable).
bool ggml_cuda_mul_mat_vec_q_volta(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst);
