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
