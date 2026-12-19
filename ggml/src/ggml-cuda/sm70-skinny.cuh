#pragma once

#include "common.cuh"
#include "common-context.cuh"

// The skinny wrappers (v100-skinny port) and their dispatch live in
// sm70-skinny.cu so that ggml-cuda.cu keeps a single call site instead of three
// branches inside ggml_cuda_mul_mat.
//
// The wrappers expand a repacked weight to dense F16 and hand it back to the
// regular matmul, so ggml_cuda_mul_mat is declared here; it must not be static
// in ggml-cuda.cu.
bool ggml_cuda_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                       const ggml_tensor * src1, ggml_tensor * dst);

// Returns true when src0 is a repacked skinny weight and the product has been
// computed through the skinny path (or through its F16 fallback).
bool sm70_skinny_try(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                     const ggml_tensor * src1, ggml_tensor * dst);
