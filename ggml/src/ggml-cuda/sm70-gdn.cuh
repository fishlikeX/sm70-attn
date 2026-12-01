#pragma once

#include "common.cuh"

// gated_delta_net.cuh has no include guard, so it must only be included from
// one place per translation unit; forward declare the type here and include it
// in sm70-gdn.cu where the full definition is needed.
struct ggml_cuda_gdn_prologue;

// GDN l2-norm prologue fusion, kept out of ggml-cuda.cu so that an upstream
// merge only has to reconcile a single call site per hook point.
//
// The fusion inlines the q/k rms_norm -> scale chain (build_gdn_l2_norm) into
// the recurrent GDN kernel. It was written against the Prologue template
// argument of gated_delta_net_cuda; upstream has since replaced that argument
// with replay, so the fused entry point has to be re-ported and the two hooks
// below currently do nothing.

// Called from ggml_cuda_try_fuse() when it walks the graph. Records the chain
// in the thread-local pending state when it matches.
bool sm70_gdn_match_prologue(const ggml_cgraph * cgraph, int i);

// Called from the graph loop for every node. Returns true when the node was
// consumed by the fusion, in which case the caller must not run the regular
// dispatch for it.
bool sm70_gdn_dispatch(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, ggml_tensor * node);
