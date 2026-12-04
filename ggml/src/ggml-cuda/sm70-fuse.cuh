#pragma once

#include "ggml.h"

// Fusion predicates for the mul_mat / GLU chains, kept apart from the fusion
// itself because they only read tensor metadata.
//
// They are prefixed sm70_ on purpose: upstream has its own copies in fusion.cu,
// and should_fuse_mul_mat_vec_q is even exported there. These two differ - the
// upstream mul_mat_vec_f takes an extra gate argument, and neither upstream
// copy skips repacked skinny weights - so they cannot be merged yet.
bool sm70_should_fuse_mul_mat_vec_f(const ggml_tensor * tensor);

bool sm70_should_fuse_mul_mat(const ggml_tensor * ffn_up,
                              const ggml_tensor * ffn_gate,
                              const ggml_tensor * glu,
                              const ggml_tensor * ffn_up_bias    = nullptr,
                              const ggml_tensor * ffn_gate_bias  = nullptr,
                              const ggml_tensor * ffn_up_scale   = nullptr,
                              const ggml_tensor * ffn_gate_scale = nullptr);

// Try to fuse the nodes starting at i; returns how many nodes to skip.
//
// This is our own copy rather than upstream's ggml_cuda_try_fuse in fusion.cu:
// it adds match_mul_mat_multi, honours GGML_CUDA_DISABLE_FUSION, and keeps the
// skinny predicates out of the fused paths.
struct ggml_cgraph;
struct ggml_backend_cuda_context;
int sm70_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i);

// GGML_CUDA_DISABLE_FUSION=1 turns every fusion off for A/B. Defined next to
// the fusion it gates; ggml-cuda.cu calls it from graph_optimize.
bool ggml_cuda_fusion_disabled();
