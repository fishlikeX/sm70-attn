#pragma once

#include "common.cuh"

#include <cstdio>
#include <cstdlib>

// TP allreduce wall-time probe (LLAMA_SM70_TP_TIMING): the time spent in every
// allreduce, so the gap between two-card scaling and 2x can be attributed to
// communication instead of guessed at.
//
// It forces a sync per call, so it measures a slow path - use it to size the
// budget, not to benchmark. Kept out of ggml-cuda.cu so the allreduce dispatch
// stays shaped like upstream's.
struct ggml_sm70_tp_prof {
    bool        on = false;
    cudaEvent_t ev0 = nullptr;
    cudaEvent_t ev1 = nullptr;

    ggml_sm70_tp_prof() : on(env_on()) {
        if (!on) {
            return;
        }
        cudaEventCreate(&ev0);
        cudaEventCreate(&ev1);
        cudaEventRecord(ev0);
    }

    ~ggml_sm70_tp_prof() {
        if (!on) {
            return;
        }
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);

        static double s_ms = 0.0;
        static long   s_n  = 0;
        s_ms += ms;
        if (++s_n % 200 == 0) {
            fprintf(stderr, "[tp-timing] allreduce calls=%ld total=%.1f ms avg=%.3f ms\n",
                    s_n, s_ms, s_ms / (double) s_n);
        }
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
    }

private:
    static bool env_on() {
        static const bool v = getenv("LLAMA_SM70_TP_TIMING") != nullptr;
        return v;
    }
};
