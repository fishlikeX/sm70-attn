#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>

// Fragmentation probe (LLAMA_SM70_KV_OCC): n_kv follows used_max_p1, so holes
// left by finished or rolled-back sequences make every per-ubatch cost - the KQ
// mask upload above all - scale with the high-water mark instead of with the
// live data.
//
// Kept out of llama_kv_cache::get_n_kv so that function still reads like
// upstream's. No-op unless the variable is set.
static inline void sm70_kv_occ_probe(uint32_t size, uint32_t live, uint32_t max_p1, uint32_t n_kv) {
    static const bool s_occ = getenv("LLAMA_SM70_KV_OCC") != nullptr;
    if (!s_occ) {
        return;
    }
    fprintf(stderr, "[kv-occ] size=%u live=%u max_p1=%u ratio=%.2f n_kv=%u\n",
            size, live, max_p1, live ? (double) max_p1 / (double) live : 0.0, n_kv);
}
