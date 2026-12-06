#pragma once

// LLAMA_KV_F16_SHADOW (experimental, default off): keep an f16 copy of a q4_0 K/V cache, written once per new row,
// so the flash-attention kernels that convert K/V to f16 read the copy instead of converting every step

#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

// unset, empty or "0" is off
static inline bool llama_kv_f16_shadow_env_on(const char * v) {
    return v != nullptr && v[0] != '\0' && strcmp(v, "0") != 0;
}

struct llama_kv_f16_shadow_cache {
    bool      env;
    bool      arch_ok;    // qwen4exp: the only graph whose cpy_k/cpy_v callers are known to only expand the result
    bool      v_trans;    // V transposed: flash attention is off
    ggml_type type_k;
    ggml_type type_v;
    uint32_t  n_stream;
    bool      is_indexer; // lightning indexer keys, not read by flash attention
    bool      has_tag;    // a secondary cache of the model (f.ex. the indexer cache)
    bool      has_other;  // the cells and K/V of another cache are shared
    bool      has_rpc;    // a layer of the cache is on an RPC device: a remote server may not know GGML_OP_KV_DEQ_ROWS
};

// nullptr if the cache gets the shadow, else the unmet condition
static inline const char * llama_kv_f16_shadow_check(const llama_kv_f16_shadow_cache & c) {
    if (!c.env)                     { return "LLAMA_KV_F16_SHADOW is off"; }
    if (!c.arch_ok)                 { return "arch is not qwen4exp"; }
    if (c.v_trans)                  { return "flash attention is off"; }
    if (c.type_k != GGML_TYPE_Q4_0) { return "K cache type is not q4_0"; }
    if (c.type_v != GGML_TYPE_Q4_0) { return "V cache type is not q4_0"; }
    if (c.n_stream != 1)            { return "the cache has more than one stream"; }
    if (c.is_indexer || c.has_tag)  { return "not the attention cache"; }
    if (c.has_other)                { return "the cache shares another cache"; }
    if (c.has_rpc)                  { return "a layer of the cache is on an RPC device"; }
    return nullptr;
}

// the cells idxs[0..n) as runs [from, to) of consecutive cells, in the given order
static inline std::vector<std::pair<uint32_t, uint32_t>> llama_kv_f16_shadow_runs(const uint32_t * idxs, size_t n) {
    std::vector<std::pair<uint32_t, uint32_t>> res;
    for (size_t i = 0; i < n; ++i) {
        if (!res.empty() && res.back().second == idxs[i]) {
            res.back().second++;
        } else {
            res.push_back({ idxs[i], idxs[i] + 1 });
        }
    }
    return res;
}
