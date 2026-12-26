#include "common.h"
#include "log.h"
#include "ggml-backend.h"
#include "../ggml/src/ggml-backend-impl.h"
#include "ggml.h"
#include "gguf.h"
#include "ggml-cpp.h"
#include "llama.h"
#include "llama-cpp.h"
#include "../src/llama-ext.h"
#include "../src/llama-kv-cache.h"
#include "../src/llama-memory-hybrid.h"
#ifdef GGML_META_TEST_HOOKS
#include "../ggml/src/ggml-backend-impl.h"
#include "ggml-cpu.h"
#include <cctype>
#include <cstdlib>
#include <set>
#include <unistd.h>
#endif

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <random>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

static bool arch_matches(const std::string & filter, llm_arch arch) {
    if (filter.empty()) {
        return true;
    }
    return std::regex_search(llama_arch_name(arch), std::regex(filter));
}

// normalized mean squared error = mse(a, b) / mse(a, 0)
static double nmse(const std::vector<float> & a, const std::vector<float> & b) {
    GGML_ASSERT(a.size() == b.size());
    double mse_a_b = 0.0;
    double mse_a_0 = 0.0;

    for (size_t i = 0; i < a.size(); i++) {
        float a_i = a[i];
        float b_i = b[i];

        mse_a_b += (a_i - b_i) * (a_i - b_i);
        mse_a_0 += a_i * a_i;
    }

    return mse_a_b / mse_a_0;
}

struct tensor_data_params {
    size_t seed;
    float  stdev;
    bool   pos_invariant; // remove the dependency on the absolute position where weights allow it
};

// fills the values of one tensor, the name carries whatever the property needs
typedef void (*tensor_filler)(std::vector<float> & dst, const char * name, const tensor_data_params & params);

// a pool of normal draws, generated once and reused for every model
static std::vector<float> g_normal_pool;
static const size_t NORMAL_POOL_SIZE = 16 * 1024 * 1024;

// fill the pool once; each tensor copies a slice of it
static void init_normal_pool(const size_t seed, const float stdev) {
    g_normal_pool.resize(NORMAL_POOL_SIZE);
    std::mt19937 gen(seed);
    std::normal_distribution<float> dist(0.0f, stdev);
    for (float & v : g_normal_pool) {
        v = dist(gen);
    }
}

// a normal draw keyed on a name, so that tensors which share a draw ask for the same key
static void fill_normal(std::vector<float> & dst, const char * key, const tensor_data_params &) {
    const size_t n = dst.size();
    const size_t pool_size = g_normal_pool.size();
    const size_t start = std::hash<std::string>{}(key) % pool_size;

    // copy a cyclic slice of the pool, so a tensor larger than the pool still fills
    size_t i = 0;
    size_t pos = start;
    while (i < n) {
        const size_t chunk = std::min(pool_size - pos, n - i);
        std::memcpy(dst.data() + i, g_normal_pool.data() + pos, chunk * sizeof(float));
        i += chunk;
        pos = 0;
    }
}

// Mamba A must be negative (state decay)
static void fill_ssm_a(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    fill_normal(dst, name, params);
    for (float & v : dst) {
        v = -fabsf(v);
    }
}

// RoPE factors divide the frequencies, a value close to 0 gives angles too large for F32 sin/cos to stay accurate
static void fill_rope_factors(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    fill_normal(dst, name, params);
    for (float & v : dst) {
        v = 1.0f + fabsf(v);
    }
}

// FFN act scales divide the activation, a value close to 0 overflows the F16 staging of the Metal mul-mat kernel
static void fill_ffn_act(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    fill_normal(dst, name, params);
    for (float & v : dst) {
        v = copysignf(1.0f + fabsf(v), v);
    }
}

// a norm preserving residual gate holds alpha^2 + beta^2 == 1, and the conversion resolves both from one raw weight
// the alpha and the beta of a block share that weight, so the key drops the suffix and keeps the block
static void fill_resid_gate(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    const char * suffix = strstr(name, "_resid_");
    const bool is_beta = strstr(suffix, "_resid_beta") != nullptr;
    fill_normal(dst, std::string(name, suffix - name).c_str(), params);
    for (float & v : dst) {
        const float beta = 1.0f / (1.0f + expf(-v));
        v = is_beta ? beta : sqrtf(1.0f - beta*beta);
    }
}

// a random router bias can tie within the noise between the backends, a ramp keeps the top-k selection the same
static void fill_exp_probs_b(std::vector<float> & dst, const char *, const tensor_data_params &) {
    for (size_t i = 0; i < dst.size(); i++) {
        dst[i] = 2.0f*i;
    }
}

// SSMax scales Q by s * log(pos + 1) + b, a zero slope keeps it constant
static void fill_ssmax_s(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    if (params.pos_invariant) {
        std::fill(dst.begin(), dst.end(), 0.0f);
    } else {
        fill_normal(dst, name, params);
    }
}

// a tensor whose values hold a property of their own, matched on a substring of its name, first match wins
static const struct { const char * match; tensor_filler fill; } TENSOR_FILLERS[] = {
    { "ssmax.weight", fill_ssmax_s      },
    { "ssm_a",        fill_ssm_a        },
    { "_resid_",      fill_resid_gate   },
    { "exp_probs_b",  fill_exp_probs_b  },
    { "ffn.act",      fill_ffn_act      },
    { "rope_freqs",   fill_rope_factors },
    { "rope_factors", fill_rope_factors },
};

static void set_tensor_data(struct ggml_tensor * tensor, void * userdata) {
    const tensor_data_params & params = *(const tensor_data_params *) userdata;

    tensor_filler fill = fill_normal;
    for (const auto & filler : TENSOR_FILLERS) {
        if (strstr(tensor->name, filler.match) != nullptr) {
            fill = filler.fill;
            break;
        }
    }

    std::vector<float> tmp(ggml_nelements(tensor));
    fill(tmp, tensor->name, params);

    if (tensor->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else if (tensor->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp16(tmp.size());
        for (size_t i = 0; i < tmp.size(); i++) {
            tmp16[i] = ggml_fp32_to_fp16(tmp[i]);
        }
        ggml_backend_tensor_set(tensor, tmp16.data(), 0, ggml_nbytes(tensor));
    } else {
        GGML_ABORT("fatal error");
    }
}

static void usage(char ** argv) {
    LOG("Usage: %s [options]\n\n", argv[0]);
    LOG("Options:\n");
    LOG("  -a, --arch <arch|regex>  Run only matching LLM architectures (default: all supported)\n");
    LOG("  -s, --seed <seed>        Set the random seed for tensor initialization and token generation\n");
    LOG("  -d, --stdev <stdev>      Set the standard deviation of the tensor initialization distribution (default: 0.1f)\n");
    LOG("  -o, --out <dir>          Save generated test models to <dir> instead of running backend tests\n");
    LOG("  -v <N>                   Set log verbosity level\n");
    LOG("  -b, --backend <backend>  Run only on the given backend device\n");
    LOG("  --rpc <endpoints>        Add RPC servers (comma-separated host:port), must precede -b\n");
    LOG("  --kv-shift               Check K-shift against a decode at the shifted positions (CPU only)\n");
    LOG("  --kv-f16-shadow          Check the qwen4exp f16 K/V copy after restores through the host and device readers\n");
    LOG("  --kv-f16-shadow-meta6 R  Test-only (GGML_META_TEST_HOOKS): six-rank Meta shadow restore with reader R = host|device|file\n");
    LOG("  --meta6-devices D        Test-only, needs --kv-f16-shadow-meta6: fake (default, six CPU-backed fake ranks) or cuda\n");
    LOG("                           (explicit opt-in: exactly six distinct physical CUDA devices, CUDA_VISIBLE_DEVICES = six\n");
    LOG("                           GPU-<uuid>, fails closed otherwise)\n");
    LOG("  --meta6-expect-pci L     Test-only, needs --kv-f16-shadow-meta6, required with cuda: six PCI bus ids, comma separated,\n");
    LOG("                           in CUDA_VISIBLE_DEVICES order; 4- or 8-digit domain accepted, any other shape is malformed\n");
    LOG("  -h, --help               Show this help message\n\n");
    LOG("Examples:\n");
    LOG("  %s\n", argv[0]);
    LOG("  %s -a qwen35moe\n", argv[0]);
    LOG("  %s -a deepseek4 -o tests/test-models/\n", argv[0]);
    LOG("  %s -a cohere2moe -v 5\n", argv[0]);
}

static std::vector<llama_token> get_tokens(const uint32_t n_tokens, const uint32_t n_vocab, const size_t seed){
    std::mt19937 gen(seed);
    std::uniform_int_distribution<> dis(0, n_vocab - 1);
    std::vector<llama_token> ret;
    ret.reserve(n_tokens);
    for (uint32_t i = 0; i < n_tokens; i++) {
        ret.push_back(dis(gen));
    }
    return ret;
}

// a CPU buffer type that is not host memory, e.g. experts read from a file on demand
// the base cannot be dereferenced, so a read through tensor->data crashes; the data is only accessible with set_tensor/get_tensor
static constexpr uintptr_t NON_HOST_BASE = 0x1000;

static uint8_t * non_host_data(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, size_t offset) {
    return (uint8_t *) buffer->context + ((uintptr_t) tensor->data - NON_HOST_BASE) + offset;
}

static ggml_backend_buffer_type_t non_host_buffer_type() {
    static ggml_backend_buffer_i buffer_iface = {
        /* .free_buffer   = */ [](ggml_backend_buffer_t buffer) { free(buffer->context); },
        /* .get_base      = */ [](ggml_backend_buffer_t) { return (void *) NON_HOST_BASE; },
        /* .init_tensor   = */ nullptr,
        /* .memset_tensor = */ [](ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
            memset(non_host_data(buffer, tensor, offset), value, size);
        },
        /* .set_tensor    = */ [](ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
            memcpy(non_host_data(buffer, tensor, offset), data, size);
        },
        /* .get_tensor    = */ [](ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
            memcpy(data, non_host_data(buffer, tensor, offset), size);
        },
        /* .set_tensor_2d = */ nullptr,
        /* .get_tensor_2d = */ nullptr,
        /* .cpy_tensor    = */ nullptr,
        /* .clear         = */ [](ggml_backend_buffer_t buffer, uint8_t value) { memset(buffer->context, value, buffer->size); },
        /* .reset         = */ nullptr,
        /* .set_tensor_n  = */ nullptr,
        /* .get_tensor_n  = */ nullptr,
        /* .cpy_tensor_n  = */ nullptr,
    };
    static ggml_backend_buffer_type buft = {
        /* .iface = */ {
            /* .get_name         = */ [](ggml_backend_buffer_type_t) { return "NonHost"; },
            /* .alloc_buffer     = */ [](ggml_backend_buffer_type_t buft, size_t size) {
                return ggml_backend_buffer_init(buft, buffer_iface, calloc(1, size), size);
            },
            /* .alloc_buffer_n   = */ nullptr,
            /* .get_alignment    = */ [](ggml_backend_buffer_type_t) { return (size_t) 64; },
            /* .get_max_size     = */ nullptr,
            /* .get_alloc_size   = */ nullptr,
            /* .get_alloc_size_n = */ nullptr,
            /* .is_host          = */ nullptr,
        },
        /* .device  = */ ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU),
        /* .context = */ nullptr,
    };
    return &buft;
}

static bool supports_moe_cache(ggml_backend_dev_t dev) {
    ggml_init_params params = {
        /*.mem_size   =*/ 8*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx(ggml_init(params));

    ggml_tensor * bank    = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 192, 128, 5);
    ggml_tensor * experts = ggml_view_3d(ctx.get(), bank, 192, 128, 4, bank->nb[1], bank->nb[2], 0);
    ggml_tensor * cur     = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 192, 2, 2);
    ggml_tensor * ids     = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 2, 2);

    return ggml_backend_dev_supports_op(dev, ggml_mul_mat_id(ctx.get(), experts, cur, ids));
}

// MoE archs that are also tested with the experts in host memory
static bool host_experts_test(const llm_arch arch) {
    switch (arch) {
        case LLM_ARCH_DEEPSEEK2:
        case LLM_ARCH_INKLING2_LOOP:
            return true;
        default:
            return false;
    }
}

// writes arch-resolved GGUF keys into the fixture context, the test-side equivalent of llama_model_saver
struct kv_writer {
    struct gguf_context * gguf_ctx;
    const llm_arch        arch;

    kv_writer(enum llm_arch arch, struct gguf_context * gguf_ctx) : gguf_ctx(gguf_ctx), arch(arch) {}

    void add_kv(enum llm_kv key, uint32_t     value) { gguf_set_val_u32 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, int32_t      value) { gguf_set_val_i32 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, uint64_t     value) { gguf_set_val_u64 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, float        value) { gguf_set_val_f32 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, bool         value) { gguf_set_val_bool(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, const char * value) { gguf_set_val_str (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }

    template <typename T>
    void add_kv(enum llm_kv key, const std::vector<T> & value) {
        if (value.empty()) {
            return;
        }
        if (std::is_same<T, uint32_t>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_UINT32, value.data(), value.size());
        } else if (std::is_same<T, int32_t>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_INT32, value.data(), value.size());
        } else if (std::is_same<T, uint64_t>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_UINT64, value.data(), value.size());
        } else if (std::is_same<T, float>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_FLOAT32, value.data(), value.size());
        } else {
            GGML_ABORT("fatal error");
        }
    }

    void add_kv(enum llm_kv key, const std::vector<std::string> & value) {
        std::vector<const char *> tmp(value.size());
        for (size_t i = 0; i < value.size(); ++i) {
            tmp[i] = value[i].c_str();
        }
        gguf_set_arr_str(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), tmp.data(), tmp.size());
    }
};

// test-only fixture override for the six-rank Meta shadow test, 0 = keep the arch default
static uint32_t g_fixture_n_embd = 0;
static uint32_t g_fixture_n_head = 0;
static uint32_t g_fixture_n_ff   = 0;

static gguf_context_ptr get_gguf_ctx(const llm_arch arch, const bool moe, const uint32_t n_layer_min = 0) {
    gguf_context_ptr ret(gguf_init_empty());
    kv_writer ms(arch, ret.get());
    const uint32_t n_ctx = 256;

    uint32_t n_vocab = 128;
    uint32_t n_embd  = 256;
    uint32_t n_head  = 2;
    uint32_t n_ff    = 384;
    uint32_t n_layer = 2;
    if (arch == LLM_ARCH_LLAMA4) {
        n_layer = 4; // hparams.n_no_rope_layer_step is hard-coded to 4
    } else if (arch == LLM_ARCH_MAION_CODER) {
        n_head = 4;
        n_layer = 4; // dense and MoE layers, each with local and full attention
    } else if (arch == LLM_ARCH_GEMMA4) {
        // TODO: expand coverage to both GQA and MQA (see https://github.com/ggml-org/llama.cpp/pull/31401#pullrequestreview-5710165130)
        n_head = 4;
        n_layer = 10; // last 5 layers reuse KV, both SWA and full attention
    } else if (arch == LLM_ARCH_GEMMA3N) {
        n_embd = 64;
        n_head = 1;
        n_ff   = 96;
        n_layer = 22; // hparams.n_layer_kv_from_start = 20 is hardcoded
    } else if (arch == LLM_ARCH_LFM3) {
        n_layer = 3;
    } else if (arch == LLM_ARCH_DEEPSEEK4) {
        // head size 64 so that GPU flash attention kernels support the model
        n_embd  = 512;
        n_head  = 8;
        n_ff    = 1024;
        n_layer = 4;
    } else if (arch == LLM_ARCH_DEEPSEEK41) {
        // window-only, Engram, ratio-2 and ratio-1 sources, top-k reuse and a candidate-masked index layer
        n_embd  = 512;
        n_head  = 8;
        n_ff    = 1024;
        n_layer = 6;
    } else if (arch == LLM_ARCH_STEP35 || arch == LLM_ARCH_LAGUNA) {
        n_embd = 160; // exercise per-head tensor split granularity with head size 80
    } else if (arch == LLM_ARCH_QWEN3 || arch == LLM_ARCH_MUSE_GLIMMER || arch == LLM_ARCH_AFMOE || arch == LLM_ARCH_MINICPM5_MOE || arch == LLM_ARCH_RICURSIVE) {
        n_head = 4;
    } else if (arch == LLM_ARCH_AION) {
        n_head  = 6;
        n_layer = 4;
    } else if (arch == LLM_ARCH_LIMITE) {
        n_head  = 4;
        n_layer = 4; // dense connections on the last two layers
    } else if (arch == LLM_ARCH_DEEPSEEK2
            || arch == LLM_ARCH_DEEPSEEK32
            || arch == LLM_ARCH_GLM_DSA
            || arch == LLM_ARCH_GLM_LOOP
            || arch == LLM_ARCH_DOTS3NOTE
            || arch == LLM_ARCH_KIMI_LINEAR
            || arch == LLM_ARCH_BAILINGMOE3
            || arch == LLM_ARCH_KIMI_K3
            || arch == LLM_ARCH_KIMI_K31
            || arch == LLM_ARCH_RAON1_MINI
            || arch == LLM_ARCH_MISTRAL4
            || arch == LLM_ARCH_MISTRAL_LARGE4
            || arch == LLM_ARCH_HY_V4
            || arch == LLM_ARCH_HY_V4_FLASH
            || arch == LLM_ARCH_XING4_0) {
        n_embd = 128;
        n_head = 1;
        n_ff   = 192;
        if (arch == LLM_ARCH_GLM_LOOP) {
            n_layer = 5;
        }
        if (arch == LLM_ARCH_MISTRAL_LARGE4) {
            n_layer = 4; // cover NoPE, shared indexer and KV sharing layers
        }
        if (arch == LLM_ARCH_HY_V4_FLASH) {
            n_layer = 4; // dense + MoE across both sparse and sliding attention layers
        }
    } else if (arch == LLM_ARCH_GLM5_NEXT) {
        // several heads so that -sm tensor can split them and the MLA flash attention has GQA > 1
        n_embd = 128;
        n_head = 16;
        n_ff   = 192;
    } else if (arch == LLM_ARCH_NEMOTRON_H || arch == LLM_ARCH_NEMOTRON_H_MOE) {
        n_layer = 3;
    } else if (arch == LLM_ARCH_METIS16) {
        n_layer = 4; // 2 passes over 2 physical layers, one attention and one Mamba-2
    } else if (arch == LLM_ARCH_CHAMELEON) {
        n_vocab = 10240;
    } else if (arch == LLM_ARCH_QWEN3TTS) {
        //n_vocab = 4096; // must be >= the hard-coded codec head size (3072)
        n_vocab = 3072; // TODO: should be 4096, but user code cannot get `n_vocab_out` yet [TAG_LLAMA_N_VOCAB_OUT]
    } else if (arch == LLM_ARCH_HRM_TEXT) {
        n_layer = 6; // 1 layer per stack x 2 h-cycles x (2 l-cycles + 1) cache slots
    } else if (arch == LLM_ARCH_INKLING2 || arch == LLM_ARCH_INKLING2_LOOP) {
        n_embd  = 128;
        n_head  = 4;
        n_ff    = 24;
        n_layer = 3;
    }

    if (g_fixture_n_embd != 0) {
        n_embd = g_fixture_n_embd;
    }
    if (g_fixture_n_head != 0) {
        n_head = g_fixture_n_head;
    }
    if (g_fixture_n_ff != 0) {
        n_ff = g_fixture_n_ff;
    }

    uint32_t n_head_kv = n_head;
    if (arch == LLM_ARCH_QWEN3) {
        n_head_kv = 1; // MQA coverage
    } else if (arch == LLM_ARCH_MUSE_GLIMMER || arch == LLM_ARCH_MUSE_SPARK || arch == LLM_ARCH_AFMOE || arch == LLM_ARCH_MAION_CODER ||
            arch == LLM_ARCH_BIENENELFE1 || arch == LLM_ARCH_LIMITE || arch == LLM_ARCH_GEMMA4 || arch == LLM_ARCH_RICURSIVE ||
            arch == LLM_ARCH_ZAYA1 || arch == LLM_ARCH_MINICPM5_MOE || arch == LLM_ARCH_AION) {
        n_head_kv = 2; // GQA coverage
    }
    if (arch == LLM_ARCH_BEAM) {
        n_head    = 4;
        n_head_kv = 2;
        n_layer   = 4;
    }
    n_layer = std::max(n_layer, n_layer_min);
    const uint32_t n_embd_head = arch == LLM_ARCH_AION
        ? 64
        : (arch == LLM_ARCH_MINICPM5_MOE ? 2 : 1) * n_embd / n_head;

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,      llama_arch_name(arch));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                n_vocab);
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,            n_ctx);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,          n_embd);
    ms.add_kv(LLM_KV_FEATURES_LENGTH,           n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,               n_layer);
    ms.add_kv(LLM_KV_LEADING_DENSE_BLOCK_COUNT, uint32_t(1));

    if (arch == LLM_ARCH_K2_HORIZON) {
        ms.add_kv(LLM_KV_ROPE_SCALING_YARN_BETA_FAST, 128.0f);
        ms.add_kv(LLM_KV_ROPE_SCALING_YARN_BETA_SLOW,   4.0f);
    }

    if (arch == LLM_ARCH_NEMOTRON_H || arch == LLM_ARCH_NEMOTRON_H_MOE) {
        std::vector<uint32_t> n_ff_per_layer;
        n_ff_per_layer.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            n_ff_per_layer.push_back(il <= 1 ? 0 : n_ff);
        }
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH, n_ff_per_layer);
    } else {
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH, n_ff);
    }

    ms.add_kv(LLM_KV_USE_PARALLEL_RESIDUAL,   false);
    ms.add_kv(LLM_KV_LOGIT_SCALE,             1.0f);
    ms.add_kv(LLM_KV_TIME_MIX_EXTRA_DIM,      uint32_t(64));
    ms.add_kv(LLM_KV_TIME_DECAY_EXTRA_DIM,    uint32_t(128));
    ms.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL, uint32_t(2));

    if (arch == LLM_ARCH_PLAMO2 || arch == LLM_ARCH_JAMBA || arch == LLM_ARCH_NEMOTRON_H || arch == LLM_ARCH_NEMOTRON_H_MOE ||
            arch == LLM_ARCH_GRANITE_HYBRID || arch == LLM_ARCH_LFM2 || arch == LLM_ARCH_LFM2MOE || arch == LLM_ARCH_LFM3 ||
            arch == LLM_ARCH_KIMI_LINEAR || arch == LLM_ARCH_BAILINGMOE3 || arch == LLM_ARCH_KIMI_K3 || arch == LLM_ARCH_KIMI_K31 ||
            arch == LLM_ARCH_GLM5_NEXT || arch == LLM_ARCH_HY_V4_FLASH || arch == LLM_ARCH_RAON1_MINI
            ) {
        GGML_ASSERT(n_layer >= 2);
        std::vector<uint32_t> n_head_per_layer;
        n_head_per_layer.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            // hy_v4_flash: the odd layers are sliding-window, with twice the heads
            // plamo2: the first layer is recurrent, like in the released models
            n_head_per_layer.push_back(arch == LLM_ARCH_HY_V4_FLASH
                    ? (il % 2 ? 2*n_head : n_head)
                    : (il == (arch == LLM_ARCH_PLAMO2 ? 0u : 1u) ? 0 : n_head));
        }
        // GLM5 next KDA heads come from the uniform head count, only head_count_kv is per layer.
        if (arch == LLM_ARCH_GLM5_NEXT || arch == LLM_ARCH_RAON1_MINI) {
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head);
            // the MLA cache holds one latent head
            for (uint32_t & n : n_head_per_layer) {
                n = std::min(n, uint32_t(1));
            }
        } else {
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head_per_layer);
        }
        if (arch == LLM_ARCH_HY_V4_FLASH) {
            // MLA-as-MQA: one latent KV head on every layer, whatever the query head count
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, uint32_t(1));
        } else {
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, n_head_per_layer);
        }
    } else if (arch == LLM_ARCH_METIS16) {
        // the layer types repeat in every pass
        std::vector<uint32_t> n_head_kv_per_layer;
        n_head_kv_per_layer.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            n_head_kv_per_layer.push_back(il % 2 == 0 ? n_head_kv : 0);
        }
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head);
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, n_head_kv_per_layer);
    } else {
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head);
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, (arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41) ? uint32_t(1) : n_head_kv);
    }

    ms.add_kv(LLM_KV_ATTENTION_MAX_ALIBI_BIAS, 8.0f);
    if (arch == LLM_ARCH_AION) {
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,   n_embd_head);
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH, n_embd_head);
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,   n_embd_head);
    } else if (arch == LLM_ARCH_PLAMO2) {
        // no heads on the first layer, the head size comes from the metadata
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,   n_embd_head);
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH, n_embd_head);
    } else if (arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41) {
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,   n_embd_head);
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH, n_embd_head);
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,   n_embd_head/2);
    } else if (arch == LLM_ARCH_DEEPSEEK2
            || arch == LLM_ARCH_DEEPSEEK32
            || arch == LLM_ARCH_GLM_DSA
            || arch == LLM_ARCH_GLM_LOOP
            || arch == LLM_ARCH_DOTS3NOTE
            || arch == LLM_ARCH_KIMI_LINEAR
            || arch == LLM_ARCH_BAILINGMOE3
            || arch == LLM_ARCH_KIMI_K3
            || arch == LLM_ARCH_KIMI_K31
            || arch == LLM_ARCH_RAON1_MINI
            || arch == LLM_ARCH_GLM5_NEXT
            || arch == LLM_ARCH_HY_V4
            || arch == LLM_ARCH_HY_V4_FLASH
            || arch == LLM_ARCH_MISTRAL4
            || arch == LLM_ARCH_MISTRAL_LARGE4
            || arch == LLM_ARCH_XING4_0) {
        // GLM5 next MLA is nope only, the cache row is the compressed latent alone.
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,       arch == LLM_ARCH_GLM5_NEXT ? uint32_t(512) : uint32_t(576));
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,     uint32_t(512));
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,       arch == LLM_ARCH_GLM5_NEXT ? uint32_t(0) : uint32_t(64));
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_MLA,   uint32_t(192));
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_MLA, uint32_t(128));
        if (arch == LLM_ARCH_DOTS3NOTE) {
            // SWA layers reuse the same MLA geometry as the full layers in this fixture
            ms.add_kv(LLM_KV_ATTENTION_KV_LORA_RANK_SWA,     uint32_t(512));
            ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_SWA,       uint32_t(576));
            ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_SWA,     uint32_t(512));
            ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_MLA_SWA,   uint32_t(192));
            ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_MLA_SWA, uint32_t(128));
            ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,             10000.0f);
            // indexer on the full-attention layers (inverse of the swa pattern)
            std::vector<uint32_t> indexer_types;
            indexer_types.reserve(n_layer);
            for (uint32_t il = 0; il < n_layer; il++) {
                indexer_types.push_back(il % 2 ? 0 : 1);
            }
            ms.add_kv(LLM_KV_ATTENTION_INDEXER_TYPES, indexer_types);
        }
    } else if (arch == LLM_ARCH_MINIMAX_M3) {
        // partial rotary: n_rot must not exceed the indexer key length (64)
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,       uint32_t(64));
    }
    if (arch == LLM_ARCH_SENSENOVA_U1) {
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SPATIAL, 10000.0f);
    }

    if (arch == LLM_ARCH_XING4_0) {
        // Manifold-Constrained Hyper-Connections (MHC) multi-residual-stream blocks
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,               uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, uint32_t(20));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,             1e-6f);
    }
    ms.add_kv(LLM_KV_ATTENTION_CLAMP_KQV,              1.0f);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_EPS,          1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,      1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_LATENT_NORM_RMS_EPS,    1e-6f);
    ms.add_kv(LLM_KV_ATTENTION_GROUPNORM_EPS,          1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_GROUPNORM_GROUPS,       uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_Q_LORA_RANK,            (arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41) ? uint32_t(64) : uint32_t(512));
    ms.add_kv(LLM_KV_ATTENTION_KV_LORA_RANK,           uint32_t(512));
    ms.add_kv(LLM_KV_ATTENTION_RELATIVE_BUCKETS_COUNT, uint32_t(8));
    if (arch == LLM_ARCH_GLM_LOOP) {
        ms.add_kv(LLM_KV_LOOP_START, uint32_t(2));
        ms.add_kv(LLM_KV_LOOP_END,   uint32_t(4));
        ms.add_kv(LLM_KV_LOOP_COUNT, uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_TYPES, std::vector<uint32_t>({1, 0, 1, 0, 0}));
    }
    ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW,         n_ctx/8);

    if (arch == LLM_ARCH_AION) {
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, std::vector<uint32_t>{1, 0, 1, 1});
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE,                  32000.0f);
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,              10000.0f);
        ms.add_kv(LLM_KV_ROPE_SCALING_TYPE,               "yarn");
        ms.add_kv(LLM_KV_ROPE_SCALING_FACTOR,             16.0f);
        ms.add_kv(LLM_KV_ROPE_SCALING_ORIG_CTX_LEN,       uint32_t(16));
    } else if (arch == LLM_ARCH_MAION_CODER) {
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, std::vector<uint32_t>{1, 1, 0, 0});
    } else if (arch == LLM_ARCH_GEMMA4) {
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,      n_embd/2);
        ms.add_kv(LLM_KV_ATTENTION_SHARED_KV_LAYERS,      uint32_t(5));
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_SWA,        n_embd_head);
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_SWA,      n_embd_head);
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,              10000.0f);
        // SWA pattern: every 5th layer is full attention (matches E2B layer_types)
        std::vector<uint32_t> pattern;
        pattern.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            pattern.push_back((il + 1) % 5 != 0);
        }
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, pattern);
    } else if (arch == LLM_ARCH_COHERE2MOE || arch == LLM_ARCH_MIMO2 || arch == LLM_ARCH_STEP35 || arch == LLM_ARCH_SPARK2_5 ||
            arch == LLM_ARCH_MUSE_GLIMMER || arch == LLM_ARCH_MUSE_SPARK || arch == LLM_ARCH_GRANITE_SWA || arch == LLM_ARCH_DOTS3NOTE ||
            arch == LLM_ARCH_BIENENELFE1 || arch == LLM_ARCH_MAPLE || arch == LLM_ARCH_FLINT || arch == LLM_ARCH_BEAM || arch == LLM_ARCH_ERGO || arch == LLM_ARCH_RICURSIVE || arch == LLM_ARCH_DOMYN_EDGE ||
            arch == LLM_ARCH_HY_V4_FLASH) {
        std::vector<uint32_t> pattern;
        pattern.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            pattern.push_back(il % 2);
        }
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, pattern);
        if (arch == LLM_ARCH_FLINT || arch == LLM_ARCH_DOMYN_EDGE) {
            ms.add_kv(LLM_KV_ATTENTION_ROPE_PATTERN, pattern);
        }
        if (arch == LLM_ARCH_DOMYN_EDGE) {
            // SWA (rope) layers use a smaller head dim than the full-attention (nope) layers
            ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_SWA,   n_embd_head/2);
            ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_SWA, n_embd_head/2);
            ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT_SWA, n_embd_head/2);
        }
    } else if (arch == LLM_ARCH_LFM3) {
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, std::vector<uint32_t>({0, 0, 1}));
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,               10000.0f);
    } else if (arch == LLM_ARCH_QUARK) {
        // three local layers, then a global one
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, std::vector<uint32_t>({1, 1, 1, 0}));
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,               10000.0f);
    } else {
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, uint32_t(2));
    }

    if (arch == LLM_ARCH_MUSE_SPARK) {
        ms.add_kv(LLM_KV_POST_NORM_EPS,           1e-5f);
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,      10000.0f);
        ms.add_kv(LLM_KV_FINAL_LOGIT_SOFTCAPPING, 30.0f);
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE,         n_embd/2);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,    1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,     true);
    }

    if (arch == LLM_ARCH_BIENENELFE1 || arch == LLM_ARCH_LIMITE) {
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM, false);
    }

    if (arch == LLM_ARCH_RAON1_MINI) {
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE, 1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM, true);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT, uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON, 1e-5f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_MAGNITUDE, 2.0f);
    }

    // MSA requires one indexer head per GQA (KV) head, unlike the DSA archs where the
    // indexer head count is independent of the main attention head count.
    if (arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_GLM5_NEXT) {
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,    uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,  1.0e-6f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_LOW_RANK, uint32_t(8));
        // without this the QSA layers fall back to dense and go uncovered
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS, std::vector<uint32_t>(n_layer, 4));

        // has_cell_ext() needs ple_n_heads here: the indexer cache serializes no ext without it
        const uint32_t ple_ngram_size      = 3;
        const uint32_t ple_heads_per_ngram = 2;
        const uint32_t ple_n_heads         = (ple_ngram_size - 1)*ple_heads_per_ngram;
        GGML_ASSERT(n_embd % ple_n_heads == 0);
        const uint32_t ple_head_dim = n_embd/ple_n_heads;

        std::vector<uint64_t> ple_head_offsets(ple_n_heads);
        std::vector<uint64_t> ple_head_vocab_sizes(ple_n_heads, n_vocab);
        for (uint32_t h = 0; h < ple_n_heads; h++) {
            ple_head_offsets[h] = uint64_t(h)*n_vocab;
        }

        // the PLE history lives in the recurrent cache, so it must sit on a linear attention layer
        ms.add_kv(LLM_KV_PLE_LAYERS,                  std::vector<uint32_t>({ 0 }));
        ms.add_kv(LLM_KV_PLE_NGRAM_SIZE,              ple_ngram_size);
        ms.add_kv(LLM_KV_PLE_HEADS_PER_NGRAM,         ple_heads_per_ngram);
        ms.add_kv(LLM_KV_PLE_CONV_KERNEL,             uint32_t(4));
        ms.add_kv(LLM_KV_PLE_EOS_TOKEN_ID,            uint32_t(0));
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,  ple_head_dim);
        ms.add_kv(LLM_KV_PLE_LAYER_MULTIPLIERS,       std::vector<uint64_t>({ 1, 3, 5 }));
        ms.add_kv(LLM_KV_PLE_HEAD_OFFSETS,            ple_head_offsets);
        ms.add_kv(LLM_KV_PLE_HEAD_VOCAB_SIZES,        ple_head_vocab_sizes);
    }

    // minimax-m3 keeps one indexer head per GQA head; the rest use a fixed 64 to match the fused
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT,   arch == LLM_ARCH_MINIMAX_M3 ? n_head : uint32_t(64));
    // qwen4exp ropes indexer keys with the main rotary width, so its head can't be < n_rot
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH,
              arch == LLM_ARCH_QWEN4EXP ? n_embd_head : uint32_t(128));

    // note: using a realistic top-k here makes the results unstable and hard to match between CPU and GPU
    //       a large value makes things deterministic since all data is selected by the indexer
    //ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,        uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,        uint32_t(131072));

    ms.add_kv(LLM_KV_ATTENTION_INDEXER_BLOCK_SIZE,   uint32_t(4));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KPOOL,        uint32_t(4));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KPOOL_SELECT_TAIL, true);
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_LOCAL_BLOCKS, uint32_t(1));
    // mrope sections count rope pairs; Ling 3.0 VL files carry [t, h, w] sections
    // summing to n_rot / 2 (n_rot is 64 in this fixture)
    if (arch == LLM_ARCH_BAILINGMOE3) {
        ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS, std::vector<uint32_t>({8, 12, 12, 0}));
    } else if (arch == LLM_ARCH_HY_V4_FLASH) {
        // the published files carry the VL sections, so the text model runs the M-RoPE path
        ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS, std::vector<uint32_t>({12, 10, 10, 0}));
    } else {
        ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS, std::vector<uint32_t>({n_embd_head/4, n_embd_head/4, n_embd_head/4, n_embd_head/4}));
    }

    if (arch == LLM_ARCH_HY_V4) {
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,     uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,   1.0e-6f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_MAGNITUDE, 2.0f);
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,           10.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,       1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,        true);
        // layer 0 must own an indexer, the odd layers share it
        std::vector<uint32_t> indexer_types;
        indexer_types.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            indexer_types.push_back(il % 2 ? 0 : 1);
        }
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_TYPES, indexer_types);
    }

    if (arch == LLM_ARCH_HY_V4_FLASH) {
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,     uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,   1.0e-6f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_MAGNITUDE, 2.0f);
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,           10.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,       1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,        true);
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,         10000.0f);
        // the indexer lives on the non-SWA layers, the even ones here
        {
            std::vector<uint32_t> indexer_types;
            indexer_types.reserve(n_layer);
            for (uint32_t il = 0; il < n_layer; il++) {
                indexer_types.push_back(il % 2 ? 0 : 1);
            }
            ms.add_kv(LLM_KV_ATTENTION_INDEXER_TYPES, indexer_types);
        }
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, uint32_t(96));

        // one Engram module on layer 1, the head offsets are the running sum of the bucket counts
        {
            // the loader reads the bucket ranges as u64 arrays
            const std::vector<uint64_t> primes = {7, 11, 13, 17};
            std::vector<uint64_t> offsets;
            uint64_t base = 0;
            for (uint64_t p : primes) {
                offsets.push_back(base);
                base += p;
            }
            ms.add_kv(LLM_KV_PLE_LAYERS,                  std::vector<uint32_t>({1}));
            ms.add_kv(LLM_KV_PLE_NGRAM_SIZE,              uint32_t(3));
            ms.add_kv(LLM_KV_PLE_HEADS_PER_NGRAM,         uint32_t(2));
            ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,  uint32_t(32));
            // n_modules * ngram_size multipliers, odd as the reference derives them
            ms.add_kv(LLM_KV_PLE_LAYER_MULTIPLIERS,       std::vector<uint64_t>({3, 5, 7}));
            ms.add_kv(LLM_KV_PLE_HEAD_OFFSETS,            offsets);
            ms.add_kv(LLM_KV_PLE_HEAD_VOCAB_SIZES,        primes);
            ms.add_kv(LLM_KV_ENGRAM_PAD_TOKEN_ID,         uint32_t(1));
            std::vector<int32_t> token_map(n_vocab);
            for (uint32_t t = 0; t < n_vocab; t++) {
                token_map[t] = (int32_t) t;
            }
            ms.add_kv(LLM_KV_ENGRAM_TOKEN_MAP,            token_map);
        }
    }

    if (arch == LLM_ARCH_LLAMA4) {
        // NoPE layer in the middle instead of the default "every 4th layer", to exercise loading and the K-shift path with a non-default pattern
        ms.add_kv(LLM_KV_ATTENTION_ROPE_PATTERN, std::vector<uint32_t>({1, 0, 1, 1}));
    }

    if (arch == LLM_ARCH_MISTRAL_LARGE4) {
        // layer 3 reads the KV cache of layer 2, both are NoPE
        ms.add_kv(LLM_KV_ATTENTION_ROPE_PATTERN,     std::vector<uint32_t>({1, 1, 0, 0}));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_TYPES,    std::vector<uint32_t>({1, 0, 1, 1}));
        ms.add_kv(LLM_KV_ATTENTION_KV_SOURCE_MAP,    std::vector<uint32_t>({0, 1, 2, 2}));
        ms.add_kv(LLM_KV_FINAL_LOGIT_SOFTCAPPING,    30.0f);
    }

    if (arch == LLM_ARCH_DEEPSEEK4) {
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_GROUP_COUNT,          uint32_t(8));
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_LORA_RANK,            uint32_t(32));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS,             std::vector<uint32_t>({0, 0, 4, 128}));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_ROPE_FREQ_BASE,     160000.0f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,                uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS,  uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,              1.0e-6f);
        ms.add_kv(LLM_KV_HASH_LAYER_COUNT,                      uint32_t(0));
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,                      10.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,                  1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,                   true);
    }

    if (arch == LLM_ARCH_DEEPSEEK41) {
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_GROUP_COUNT,          uint32_t(8));
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_LORA_RANK,            uint32_t(32));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS,             std::vector<uint32_t>({0, 0, 2, 2, 1, 1}));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_ROPE_FREQ_BASE,     160000.0f);
        ms.add_kv(LLM_KV_ATTENTION_KV_SOURCE_LAYERS,            std::vector<uint32_t>({2, 4}));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_SOURCE_LAYERS,       std::vector<uint32_t>({2, 4, 5}));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_CANDIDATE_SOURCE_LAYER, int32_t(4));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_CANDIDATE_TOP_K_BLOCKS, uint32_t(4096));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_CANDIDATE_BLOCK_SIZE,   uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,                uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS,  uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,              1.0e-6f);
        ms.add_kv(LLM_KV_HASH_LAYER_COUNT,                      uint32_t(0));
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,                      10.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,                  1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,                   true);
        std::vector<int32_t> token_map(n_vocab);
        for (uint32_t i = 0; i < n_vocab; ++i) {
            token_map[i] = (int32_t) (i % 61);
        }
        ms.add_kv(LLM_KV_PLE_LAYERS,                   std::vector<uint32_t>({1, 3}));
        ms.add_kv(LLM_KV_PLE_NGRAM_SIZE,               uint32_t(3));
        ms.add_kv(LLM_KV_PLE_HEADS_PER_NGRAM,          uint32_t(2));
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,   uint32_t(64));
        ms.add_kv(LLM_KV_PLE_LAYER_MULTIPLIERS,        std::vector<uint64_t>({ 76632096046245ull, 4839876093313ull, 35959672319349ull,
                                                                               67716810739261ull, 51510806800915ull, 30921347202721ull }));
        ms.add_kv(LLM_KV_PLE_HEAD_OFFSETS,             std::vector<uint64_t>({0, 101, 204, 311, 420, 533, 660, 791}));
        ms.add_kv(LLM_KV_PLE_HEAD_VOCAB_SIZES,         std::vector<uint64_t>({101, 103, 107, 109, 113, 127, 131, 137}));
        ms.add_kv(LLM_KV_ENGRAM_PAD_TOKEN_ID,          uint32_t(2));
        ms.add_kv(LLM_KV_ENGRAM_TOKEN_MAP,             token_map);
    }

    if (arch == LLM_ARCH_HRM_TEXT) {
        // 6 cache slots alias 2 physical blocks: 1 low-stack layer + 1 high-stack layer
        ms.add_kv(LLM_KV_HRM_LAYERS_PER_STACK, uint32_t(1));
        ms.add_kv(LLM_KV_HRM_H_CYCLES,         uint32_t(2));
        ms.add_kv(LLM_KV_HRM_L_CYCLES,         uint32_t(2));
    }

    if (arch == LLM_ARCH_MAPLE) {
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP, 7.0f);
    }

    if (arch == LLM_ARCH_RICURSIVE) {
        std::vector<float> swiglu_clamp;
        swiglu_clamp.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            // the random weight scales keep the FFN activations small, a small limit still clamps so the roundtrip checks the per-layer values
            swiglu_clamp.push_back(il % 3 == 1 ? 0.0f : 1e-3f);
        }
        ms.add_kv(LLM_KV_EMBEDDING_SCALE, 16.0f);
        ms.add_kv(LLM_KV_SWIGLU_CLAMP,    swiglu_clamp);
    }

    if (arch == LLM_ARCH_METIS16) {
        ms.add_kv(LLM_KV_METIS_PASS_COUNT,               uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,         uint32_t(4));
        ms.add_kv(LLM_KV_METIS_MEMORY_LENGTH,            uint32_t(64));
        ms.add_kv(LLM_KV_METIS_ROUTE_LENGTH,             uint32_t(32));
        ms.add_kv(LLM_KV_ATTENTION_PASS_LORA_RANK,       uint32_t(8));
        ms.add_kv(LLM_KV_METIS_CONTINUATION_LOGIT_LIMIT, 4.0f);
        ms.add_kv(LLM_KV_SSM_NORM_EPS,                   1e-5f);
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE,                n_embd/2);
    }

    if (arch == LLM_ARCH_LIMITE) {
        ms.add_kv(LLM_KV_ATTENTION_SCALE,             0.1f);
        ms.add_kv(LLM_KV_ATTENTION_XSA_EPS,           1e-4f);
        ms.add_kv(LLM_KV_FINAL_LOGIT_SIGMOID_CAPPING, std::vector<float>({23.0f, 5.0f, 7.5f}));
        ms.add_kv(LLM_KV_MUDD_FEED_FORWARD_LENGTH,    uint32_t(8));
        ms.add_kv(LLM_KV_MUDD_TAP_COUNT,              uint32_t(2));
        ms.add_kv(LLM_KV_MUDD_TAP_INDICES,            std::vector<int32_t>({-1, -1, -1, -1, 0, 2, 1, 3}));
    }

    if (arch == LLM_ARCH_INKLING2 || arch == LLM_ARCH_INKLING2_LOOP) {
        const bool loop = arch == LLM_ARCH_INKLING2_LOOP;
        ms.add_kv(LLM_KV_ATTENTION_RELATIVE_LENGTH,   uint32_t(4));
        ms.add_kv(LLM_KV_ATTENTION_RELATIVE_EXTENT,   uint32_t(16));
        ms.add_kv(LLM_KV_ATTENTION_QK_CLIP,           0.25f);
        ms.add_kv(LLM_KV_ATTENTION_RELATIVE_CLIP,     0.1f);
        ms.add_kv(LLM_KV_ATTENTION_LOG_SCALE_FLOOR,   uint32_t(4));
        ms.add_kv(LLM_KV_ATTENTION_LOG_SCALE_ALPHA,   0.1f);
        ms.add_kv(LLM_KV_ATTN_RES_BLOCK_SIZE,         uint32_t(2));
        if (loop) {
            // prelude 0, core 1, coda 2; the loader adds slot 3 for the second pass over the core
            ms.add_kv(LLM_KV_LOOP_START,     uint32_t(1));
            ms.add_kv(LLM_KV_LOOP_END,       uint32_t(2));
            ms.add_kv(LLM_KV_LOOP_COUNT,     uint32_t(2));
            ms.add_kv(LLM_KV_LOOP_GATE_RANK, uint32_t(8));
            ms.add_kv(LLM_KV_LOOP_VARYING,   false);
        }
        ms.add_kv(LLM_KV_SHORTCONV_L_CACHE,           uint32_t(4));
        ms.add_kv(LLM_KV_VOCAB_SIZE,                  n_vocab + 2);
        ms.add_kv(LLM_KV_VOCAB_SIZE_UNPADDED,         n_vocab);
        ms.add_kv(LLM_KV_ACTIVATION_SITU_BETA,        0.2f);
        ms.add_kv(LLM_KV_ACTIVATION_SITU_LINEAR_BETA, 0.3f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,        8.0f);
        ms.add_kv(LLM_KV_FINAL_LOGIT_SOFTCAPPING,     30.0f);
        ms.add_kv(LLM_KV_EXPERT_COUNT,                uint32_t(4));
        ms.add_kv(LLM_KV_EXPERT_USED_COUNT,           uint32_t(2));
        std::vector<bool> pattern(n_layer);
        for (uint32_t i = 0; i < n_layer; ++i) {
            pattern[i] = i % 2 == 0;
        }
        std::vector<uint8_t> values(pattern.begin(), pattern.end());
        gguf_set_arr_data(ret.get(), llama_arch_kv_name(arch, LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN).c_str(), GGUF_TYPE_BOOL, values.data(), values.size());
    }

    // dummy tokenizer: token ids are derived from fixed-size chunks and detokenized as hex ids
    {
        std::vector<std::string> tokenizer_list(n_vocab);
        std::vector<float>       tokenizer_scores(n_vocab, 0.0f);

        ms.add_kv(LLM_KV_TOKENIZER_MODEL,         "test");
        for (uint32_t i = 0; i < n_vocab; i++) {
            tokenizer_list[i] = "tok_" + std::to_string(i);
        }
        ms.add_kv(LLM_KV_TOKENIZER_LIST,   tokenizer_list);
        ms.add_kv(LLM_KV_TOKENIZER_SCORES, tokenizer_scores);
    }

    // ms.add_kv(LLM_KV_DENSE_2_FEAT_OUT,     n_embd);
    // ms.add_kv(LLM_KV_DENSE_3_FEAT_IN,      n_embd);

    if (moe) {
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, n_ff);
        ms.add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, n_ff / 2);  // distinct from n_ff so a saver key-clobber surfaces on reload
        // a latent width distinct from n_ff_exp catches a transposed routed_down / routed_up
        ms.add_kv(LLM_KV_EXPERT_LATENT_LENGTH,       arch == LLM_ARCH_HY_V4_FLASH ? uint32_t(64) : n_ff);
        ms.add_kv(LLM_KV_INTERLEAVE_MOE_LAYER_STEP,  uint32_t(2));
        // with more experts than a ubatch uses, the copy of the used experts in host memory skips some of them
        ms.add_kv(LLM_KV_EXPERT_COUNT,               uint32_t(host_experts_test(arch) ? 64 : arch == LLM_ARCH_CLOVER_MOE ? 4 : 2));
        ms.add_kv(LLM_KV_EXPERT_USED_COUNT,          uint32_t(arch == LLM_ARCH_ZAYA1 ? 1 : 2)); // ZAYA routes top-1
        ms.add_kv(LLM_KV_EXPERT_SHARED_COUNT,        uint32_t(1));

        uint32_t gating_func = 2;
        switch (arch) {
            case LLM_ARCH_MELLUM:
                gating_func = 1;
                break;
            case LLM_ARCH_DEEPSEEK4:
            case LLM_ARCH_DEEPSEEK41:
                gating_func = 4;
                break;
            default:
                break;
        }

        ms.add_kv(LLM_KV_EXPERT_GATING_FUNC,         gating_func); // sigmoid : softmax : sqrtsoftplus
        ms.add_kv(LLM_KV_EXPERT_GROUP_SCALE,         1.0f);
        ms.add_kv(LLM_KV_EXPERTS_PER_GROUP,          uint32_t(1));
        if (arch == LLM_ARCH_FLINT) {
            ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM, true);
        }
        if (arch == LLM_ARCH_K2_HORIZON) {
            ms.add_kv(LLM_KV_ATTENTION_VALUE_EXPERT_COUNT,      uint32_t(2));
            ms.add_kv(LLM_KV_ATTENTION_VALUE_EXPERT_USED_COUNT, uint32_t(2));
        }
    }

    if (arch == LLM_ARCH_MINICPM5_MOE) {
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE, 3.66f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,  true);
    }

    if (arch == LLM_ARCH_BEAM) {
        ms.add_kv(LLM_KV_EXPERT_COUNT,            uint32_t(8));
        ms.add_kv(LLM_KV_EXPERT_GROUP_COUNT,      uint32_t(4));
        ms.add_kv(LLM_KV_EXPERT_GROUP_USED_COUNT, uint32_t(2));
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,    2.5f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,     true);
    }

    if (arch == LLM_ARCH_ERGO) {
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE, 2.5f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,  true);
    }

    if (arch == LLM_ARCH_MAION_CODER) {
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE, n_embd / 2);
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, std::vector<uint32_t>{n_ff, n_ff / 2, n_ff, n_ff});
    }

    if (arch == LLM_ARCH_ZONOS3) {
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE,            n_embd / 2);
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, n_ff);
    }

    ms.add_kv(LLM_KV_POSNET_EMBEDDING_LENGTH,   n_embd);
    ms.add_kv(LLM_KV_POSNET_BLOCK_COUNT,        n_layer);
    ms.add_kv(LLM_KV_CONVNEXT_EMBEDDING_LENGTH, n_embd);
    ms.add_kv(LLM_KV_CONVNEXT_BLOCK_COUNT,      n_layer);
    ms.add_kv(LLM_KV_XIELU_ALPHA_N,             1.0f);
    ms.add_kv(LLM_KV_XIELU_ALPHA_P,             1.0f);
    ms.add_kv(LLM_KV_XIELU_BETA,                1.0f);
    ms.add_kv(LLM_KV_XIELU_EPS,                 1.0e-7f);
    ms.add_kv(LLM_KV_SSM_INNER_SIZE,
        arch == LLM_ARCH_QWEN3NEXT || arch == LLM_ARCH_QWEN35 || arch == LLM_ARCH_QWEN35MOE || arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_CLOVER_MOE || arch == LLM_ARCH_ZONOS3 ? 256 : 2*n_embd);
    ms.add_kv(LLM_KV_ROUTER_HIDDEN_SIZE,        n_embd);
    ms.add_kv(LLM_KV_SSM_CONV_KERNEL,           uint32_t(arch == LLM_ARCH_ZAYA1 ? 2 : 4)); // ZAYA CCA convs have kernel 2
    ms.add_kv(LLM_KV_SSM_STATE_SIZE,            uint32_t(128));
    ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK,        g_fixture_n_head != 0 ? uint32_t(2) : n_head);
    ms.add_kv(LLM_KV_SSM_GROUP_COUNT,           arch == LLM_ARCH_PLAMO2 ? 0 : uint32_t(2));
    if (arch == LLM_ARCH_NEMOCHONK) {
        std::vector<uint32_t> kv(n_layer), ff(n_layer), ff_exp(n_layer);
        kv[1] = 1;
        ff[0] = ff_exp[1] = n_ff;
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, kv);
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH, ff);
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, ff_exp);
        ms.add_kv(LLM_KV_SSM_INNER_SIZE,        n_head*64);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT, uint32_t(3));
        ms.add_kv(LLM_KV_ROUTER_BIAS_SPACE,     "logit");
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE,       n_embd/2);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,  3.16f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,   true);
    }
    ms.add_kv(LLM_KV_KDA_HEAD_DIM,              uint32_t(128));
    ms.add_kv(LLM_KV_KDA_SAFE_GATE,             true);
    ms.add_kv(LLM_KV_KDA_GATE_LOWER_BOUND,      -5.0f);
    if (arch == LLM_ARCH_BAILINGMOE3) {
        std::vector<float> clamp_exp;
        std::vector<float> clamp_shexp;
        for (uint32_t il = 0; il < n_layer; il++) {
            clamp_exp  .push_back(il % 2 ? 4.0f : 0.0f);
            clamp_shexp.push_back(il % 2 ? 5.0f : 0.0f);
        }
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,   clamp_exp);
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_SHEXP, clamp_shexp);
    }
    ms.add_kv(LLM_KV_WKV_HEAD_SIZE,               n_embd/n_head);
    ms.add_kv(LLM_KV_SHORTCONV_L_CACHE,           uint32_t(3));
    ms.add_kv(LLM_KV_RESIDUAL_SCALE,              3.5565588200778455f);
    // the inkling2_loop core boundaries must be multiples of the block size
    ms.add_kv(LLM_KV_ATTN_RES_BLOCK_SIZE,         uint32_t(arch == LLM_ARCH_INKLING2_LOOP ? 1 : 12));
    ms.add_kv(LLM_KV_ACTIVATION_SITU_BETA,        4.0f);
    ms.add_kv(LLM_KV_ACTIVATION_SITU_LINEAR_BETA, 25.0f);
    ms.add_kv(LLM_KV_KDA_GATE_LOWER_BOUND,        -5.0f);

    for (uint32_t il = 0; il < n_layer; il++) {
        ggml_tensor t;
        memset(&t, 0, sizeof(ggml_tensor));
        t.type = GGML_TYPE_F16;
        ggml_format_name(&t, "conv%" PRIu32 "d.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
        ggml_format_name(&t, "posnet.%" PRIu32 ".conv1.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
        ggml_format_name(&t, "posnet.%" PRIu32 ".conv2.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
        ggml_format_name(&t, "convnext.%" PRIu32 ".dw.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
    }
    return ret;
}

static bool silent_model_load_progress(float /*progress*/, void * /*user_data*/) {
    return true;
}

static std::string get_tmp_gguf_path() {
    static size_t id = 0;
    return (std::filesystem::temp_directory_path() / ("test-llama-archs-" + std::to_string(++id) + ".gguf")).string();
}

static llama_model_ptr get_model(
        struct gguf_context * gguf_ctx, FILE * file, const size_t seed, const float stdev,
        const std::vector<ggml_backend_dev_t> & devs,
        const llama_split_mode split_mode = LLAMA_SPLIT_MODE_LAYER,
        const llama_model_tensor_buft_override * tensor_buft_overrides = nullptr, bool pos_invariant = false) {
    GGML_ASSERT((gguf_ctx == nullptr) != (file == nullptr));
    llama_model_params model_params = llama_model_default_params();
    model_params.progress_callback = silent_model_load_progress;
    std::vector<ggml_backend_dev_t> devs_copy = devs;
    devs_copy.push_back(nullptr);
    model_params.devices = devs_copy.data();
    model_params.split_mode = split_mode;
    model_params.tensor_buft_overrides = tensor_buft_overrides;

    tensor_data_params tensor_params = { seed, stdev, pos_invariant };
    llama_model_ptr model(gguf_ctx != nullptr ?
        llama_model_init_from_user(gguf_ctx, set_tensor_data, &tensor_params, model_params) :
        llama_model_load_from_file_ptr(file, model_params));
    if (!model) {
        throw std::runtime_error("failed to create llama model");
    }
    return model;
}

static std::pair<llama_model_ptr, llama_context_ptr> get_model_and_ctx(
        struct gguf_context * gguf_ctx, FILE * file, const size_t seed, const float stdev,
        const std::vector<ggml_backend_dev_t> & devs,
        const llama_split_mode split_mode = LLAMA_SPLIT_MODE_LAYER, bool encode = false,
        const llama_model_tensor_buft_override * tensor_buft_overrides = nullptr, const size_t moe_cache_size = 0, const float moe_cache_cpu_share = 0.0f) {
    llama_model_ptr model = get_model(gguf_ctx, file, seed, stdev, devs, split_mode, tensor_buft_overrides);

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = 0;
    ctx_params.n_threads = 4;
    ctx_params.n_threads_batch = 4;
    if (!encode) {
        ctx_params.n_ubatch = 64;
    }
    if (moe_cache_size > 0) {
        // the MoE cache is only used for small ubatches
        ctx_params.moe_cache_size = moe_cache_size;
        ctx_params.moe_cache_cpu_share = moe_cache_cpu_share;
        ctx_params.n_ubatch = 2;
    }

    llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
    if (!lctx) {
        throw std::runtime_error("failed to create llama context");
    }
    return std::make_pair(std::move(model), std::move(lctx));
}

static std::vector<float> get_logits(
        llama_model * model, llama_context * lctx, const std::vector<llama_token> & tokens, bool encode = false) {
    const uint32_t n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_ctx    = llama_n_ctx(lctx);
    const uint32_t n_tokens = tokens.size();
    common_batch batch(lctx);
    GGML_ASSERT(n_tokens <= n_ctx);
    for (uint32_t pos = 0; pos < n_tokens; pos++) {
        batch.add(tokens[pos], pos, 0, true);
    }
    if (encode) {
        if (llama_process(lctx, LLAMA_PROCESS_TYPE_ENCODE, batch.get())) {
            throw std::runtime_error("failed to encode batch");
        }
    }
    if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        throw std::runtime_error("failed to decode batch");
    }

    std::vector<float> ret;
    ret.reserve(n_tokens*n_vocab);
    for (uint32_t i = 0; i < n_tokens; i++) {
        const float * logits_ith = llama_get_logits_ith(lctx, i);
        for (uint32_t j = 0; j < n_vocab; j++) {
            ret.push_back(logits_ith[j]);
        }
    }
    return ret;
}

// entries [n/4, n/2) are embd rows, decoded either as token/embd/token chunks or as one mixed batch
// returns the llama_process() error code
static int32_t get_logits_mixed(
        llama_model * model, llama_context * lctx, const std::vector<llama_token> & tokens, const std::vector<float> & embd, bool mixed,
        std::vector<float> & ret, ggml_backend_dev_t dev = nullptr) {
    const uint32_t n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_embd   = llama_model_n_embd_inp(model);
    const uint32_t n_tokens = tokens.size();
    const uint32_t i_embd_0 = n_tokens/4;
    const uint32_t i_embd_1 = n_tokens/2;

    const std::vector<uint32_t> bounds = mixed
        ? std::vector<uint32_t>{0, n_tokens}
        : std::vector<uint32_t>{0, i_embd_0, i_embd_1, n_tokens};

    llama_memory_clear(llama_get_memory(lctx), true);
    llama_batch_ext_ptr batch(llama_batch_ext_init(lctx));

    ret.clear();
    ret.reserve(n_tokens*n_vocab);
    for (size_t c = 0; c + 1 < bounds.size(); c++) {
        llama_batch_ext_clear(batch.get());
        for (uint32_t i = bounds[c]; i < bounds[c + 1]; i++) {
            if (dev && i == i_embd_0 + 1) {
                ggml_context_ptr ctx(ggml_init({ ggml_tensor_overhead(), nullptr, true }));
                auto * src = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_embd, i_embd_1 - i_embd_0);
                ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_dev_buffer_type(dev)));
                GGML_ASSERT(buf);
                ggml_backend_tensor_set(src, embd.data(), 0, ggml_nbytes(src));

                const int32_t n = i_embd_1 - i - 1;
                GGML_ASSERT(llama_batch_ext_add_embd_tensor(batch.get(), 0, src, 1, n + 2) < 0);
                const int32_t first = llama_batch_ext_add_embd_tensor(batch.get(), 0, src, 1, n);
                GGML_ASSERT(first == (int32_t) (i - bounds[c]));
                for (int32_t j = 0; j < n; ++j) {
                    const llama_pos p = i + j;
                    const llama_pos pos[4] = { p, p, p, 0 };
                    llama_batch_ext_set_pos(batch.get(), first + j, pos);
                    llama_batch_ext_set_output_logits(batch.get(), first + j, true);
                }
                i += n - 1;
                continue;
            }
            const bool is_embd = i >= i_embd_0 && i < i_embd_1;
            const int32_t idx = is_embd
                ? llama_batch_ext_add_embd(batch.get(), 0, { embd.data() + (size_t) (i - i_embd_0)*n_embd, 1, n_embd })
                : llama_batch_ext_add_token(batch.get(), 0, tokens[i]);
            GGML_ASSERT(idx >= 0);
            const llama_pos pos[4] = { (llama_pos) i, (llama_pos) i, (llama_pos) i, 0 };
            llama_batch_ext_set_pos(batch.get(), idx, pos);
            llama_batch_ext_set_output_logits(batch.get(), idx, true);
        }
        const int32_t err = llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (err != 0) {
            return err;
        }
        for (uint32_t i = 0; i < bounds[c + 1] - bounds[c]; i++) {
            const float * logits_ith = llama_get_logits_ith(lctx, i);
            ret.insert(ret.end(), logits_ith, logits_ith + n_vocab);
        }
    }
    return 0;
}

static bool check_causal_attn_toggle(
        llama_model * model, llama_context * lctx, const std::vector<llama_token> & tokens) {
    const uint32_t n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_past   = tokens.size();
    const uint32_t n_ubatch = llama_n_ubatch(lctx);

    GGML_ASSERT(n_past + n_ubatch/2 + n_ubatch <= llama_n_ctx(lctx));

    llama_set_causal_attn(lctx, false);

    common_batch batch(lctx);

    bool ok = true;
    uint32_t pos = n_past;
    for (const uint32_t n_tokens : { n_ubatch/2, n_ubatch }) {
        batch.clear();
        for (uint32_t i = 0; i < n_tokens; i++) {
            batch.add(tokens[i], pos++, 0, true);
        }

        const int32_t rc = llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (rc != 0) {
            LOG_ERR("%s: n_tokens=%u: llama_process returned %d\n", __func__, n_tokens, rc);
            ok = false;
            break;
        }

        const float * logits = llama_get_logits_ith(lctx, n_tokens - 1);
        if (logits == nullptr) {
            LOG_ERR("%s: n_tokens=%u: no logits\n", __func__, n_tokens);
            ok = false;
            break;
        }
        for (uint32_t j = 0; j < n_vocab; j++) {
            if (std::isnan(logits[j])) {
                LOG_ERR("%s: n_tokens=%u: nan logit\n", __func__, n_tokens);
                ok = false;
                break;
            }
        }
    }

    return ok;
}

// speculative decoding: each step decodes a token and 0 to n_draft_max drafts, then rejects the drafts
// the logits of the token must match a decode without drafts
static double check_draft_rollback(llama_model * model, const std::vector<llama_token> & tokens, const std::vector<float> & logits_ref) {
    const uint32_t n_vocab     = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_tokens    = tokens.size();
    const uint32_t n_draft_max = 2;

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx           = 0;
    ctx_params.n_threads       = 4;
    ctx_params.n_threads_batch = 4;
    ctx_params.n_ubatch        = 64;
    ctx_params.n_rs_seq        = n_draft_max;

    llama_context_ptr lctx(llama_init_from_model(model, ctx_params));
    if (!lctx) {
        throw std::runtime_error("failed to create llama context");
    }

    common_batch batch(lctx.get());
    for (uint32_t pos = 0; pos < n_tokens/2; pos++) {
        batch.add(tokens[pos], pos, 0, false);
    }
    if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        throw std::runtime_error("failed to decode batch");
    }

    std::vector<float> logits;
    std::vector<float> ref;
    for (uint32_t pos = n_tokens/2; pos < n_tokens; pos++) {
        batch.clear();
        batch.add(tokens[pos], pos, 0, true);
        const uint32_t n_draft = pos % (n_draft_max + 1);
        for (uint32_t i = 1; i <= n_draft; i++) {
            batch.add((tokens[pos] + i) % n_vocab, pos + i, 0, true);
        }
        if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            throw std::runtime_error("failed to decode batch");
        }

        const float * logits_ith = llama_get_logits_ith(lctx.get(), 0);
        logits.insert(logits.end(), logits_ith, logits_ith + n_vocab);
        ref.insert(ref.end(), logits_ref.begin() + (size_t) pos*n_vocab, logits_ref.begin() + (size_t) (pos + 1)*n_vocab);

        if (!llama_memory_seq_rm(llama_get_memory(lctx.get()), 0, pos + 1, -1)) {
            throw std::runtime_error("failed to reject the drafts");
        }
    }

    return nmse(ref, logits);
}

static bool moe_mandatory(const llm_arch arch) {
    switch (arch) {
        case LLM_ARCH_FLINT:
        case LLM_ARCH_ZAYA1:
        case LLM_ARCH_LLAMA4:
        case LLM_ARCH_MAION_CODER:
        case LLM_ARCH_COHERE2MOE:
        case LLM_ARCH_GROK:
        case LLM_ARCH_QWEN2MOE:
        case LLM_ARCH_QWEN3MOE:
        case LLM_ARCH_QWEN3NEXT:
        case LLM_ARCH_QWEN3VLMOE:
        case LLM_ARCH_CLEF_OMNI:
        case LLM_ARCH_CLEF2:
        case LLM_ARCH_QWEN35MOE:
        case LLM_ARCH_CLOVER_MOE:
        case LLM_ARCH_QWEN4EXP:
        case LLM_ARCH_PHIMOE:
        case LLM_ARCH_DBRX:
        case LLM_ARCH_OLMOE:
        case LLM_ARCH_ARCTIC:
        case LLM_ARCH_DEEPSEEK:
        case LLM_ARCH_DEEPSEEK2:
        case LLM_ARCH_DEEPSEEK32:
        case LLM_ARCH_DOTS3NOTE:
        case LLM_ARCH_DEEPSEEK4:
        case LLM_ARCH_DEEPSEEK41:
        case LLM_ARCH_XING4_0:
        case LLM_ARCH_GLM4_MOE:
        case LLM_ARCH_GLM_DSA:
        case LLM_ARCH_GLM_LOOP:
        case LLM_ARCH_EXAONE_MOE:
        case LLM_ARCH_BAILINGMOE:
        case LLM_ARCH_BAILINGMOE2:
        case LLM_ARCH_BAILINGMOE3:
        case LLM_ARCH_DOTS1:
        case LLM_ARCH_AFMOE:
        case LLM_ARCH_MINICPM5_MOE:
        case LLM_ARCH_BEAM:
        case LLM_ARCH_ERNIE4_5:
        case LLM_ARCH_ERNIE4_5_MOE:
        case LLM_ARCH_HUNYUAN_MOE:
        case LLM_ARCH_HY_V3:
        case LLM_ARCH_HY_V4:
        case LLM_ARCH_HY_V4_FLASH:
        case LLM_ARCH_OPENAI_MOE:
        case LLM_ARCH_LFM2MOE:
        case LLM_ARCH_SMALLTHINKER:
        case LLM_ARCH_LLADA_MOE:
        case LLM_ARCH_GROVEMOE:
        case LLM_ARCH_MINIMAX_01:
        case LLM_ARCH_MINIMAX_M2:
        case LLM_ARCH_MINIMAX_M3:
        case LLM_ARCH_RND1:
        case LLM_ARCH_PADDLEOCR:
        case LLM_ARCH_MIMO2:
        case LLM_ARCH_KIMI_LINEAR:
        case LLM_ARCH_KIMI_K3:
        case LLM_ARCH_KIMI_K31:
        case LLM_ARCH_RAON1_MINI:
        case LLM_ARCH_GLM5_NEXT:
        case LLM_ARCH_STEP35:
        case LLM_ARCH_MISTRAL4:
        case LLM_ARCH_MISTRAL_LARGE4:
        case LLM_ARCH_NEMOCHONK:
        case LLM_ARCH_MELLUM:
        case LLM_ARCH_LAGUNA:
        case LLM_ARCH_MAPLE:
        case LLM_ARCH_MUSE_SPARK:
        case LLM_ARCH_BIENENELFE1:
        case LLM_ARCH_METIS16:
        case LLM_ARCH_ZONOS3:
        case LLM_ARCH_INKLING2:
        case LLM_ARCH_INKLING2_LOOP:
        case LLM_ARCH_ERGO:
            return true;
        default:
            return false;
    }
}

static bool moe_implemented(const llm_arch arch) {
    if (moe_mandatory(arch)) {
        return true;
    }
    switch (arch) {
        case LLM_ARCH_LLAMA:
        case LLM_ARCH_GEMMA4:
        case LLM_ARCH_REFACT:
        case LLM_ARCH_MINICPM:
        case LLM_ARCH_GRANITE:
        case LLM_ARCH_GRANITE_MOE:
        case LLM_ARCH_MISTRAL3:
        case LLM_ARCH_LLAMA_EMBED:
        case LLM_ARCH_K2_HORIZON:
            return true;
        default:
            return false;
    }
}

static bool arch_supported(const llm_arch arch) {
    if (arch == LLM_ARCH_CLIP || arch == LLM_ARCH_GPTJ || arch == LLM_ARCH_UNKNOWN) {
        return false; // These models don't have usable implementations.
    }
    if (arch == LLM_ARCH_CHAMELEON) {
        return false; // Only half-implemented and to be removed in the future.
    }
    if (arch == LLM_ARCH_WAVTOKENIZER_DEC) {
        return false; // FIXME CUDA backend crashes.
    }
    if (arch == LLM_ARCH_GRANITE_SWITCH) {
        return false; // FIXME adapter fixture
    }
    if (arch == LLM_ARCH_LLAMA_EMBED || arch == LLM_ARCH_GEMMA_EMBEDDING || arch == LLM_ARCH_GEMMA_EMBEDDING2 || arch == LLM_ARCH_T5ENCODER) {
        return false; // FIXME Embedding (?) models produce inconsistent results.
    }
    if (arch == LLM_ARCH_RWKV6 || arch == LLM_ARCH_RWKV6QWEN2 || arch == LLM_ARCH_RWKV7 || arch == LLM_ARCH_ARWKV7) {
        return false; // FIXME RWKV models hang indefinitely.
    }
    if (arch == LLM_ARCH_BERT || arch == LLM_ARCH_MODERN_BERT || arch == LLM_ARCH_NOMIC_BERT || arch == LLM_ARCH_NOMIC_BERT_MOE ||
            arch == LLM_ARCH_NEO_BERT || arch == LLM_ARCH_JINA_BERT_V2 || arch == LLM_ARCH_JINA_BERT_V3 || arch == LLM_ARCH_EUROBERT) {
        return false; // TODO vocab
    }
    if (arch == LLM_ARCH_KOKORO || arch == LLM_ARCH_TINY_VOCA) {
        return false; // TODO encoder without memory, a sequence must fit in one ubatch
    }
    if (arch == LLM_ARCH_PLM) {
        return false; // TODO tensor shapes
    }
    if (arch == LLM_ARCH_CLEF || arch == LLM_ARCH_CLEF_OMNI || arch == LLM_ARCH_CLEF2 || arch == LLM_ARCH_VLLM_DECISION2) {
        return false; // TODO decision head tensors
    }
    if (arch == LLM_ARCH_DEEPSEEK2OCR) {
        return false;
    }
    if (arch == LLM_ARCH_KOLIBRI1) {
        return false;
    }
    // FIXME: these hit scheduler/view-backed-output issues with WebGPU on CI.
#ifdef GGML_USE_WEBGPU
    if (arch == LLM_ARCH_DEEPSEEK32 || arch == LLM_ARCH_GLM_DSA || arch == LLM_ARCH_DOTS3NOTE || arch == LLM_ARCH_QWEN4EXP ||
            arch == LLM_ARCH_HY_V4 || arch == LLM_ARCH_HY_V4_FLASH) {
        return false;
    }
#endif // GGML_USE_WEBGPU

    // FIXME: jamba produces incorrect output (~0.55 NMSE vs CPU) on the HIP
    // backend on RDNA3.5 (gfx1151); the SSM kernels need investigation.
#ifdef GGML_USE_HIP
    if (arch == LLM_ARCH_JAMBA) {
        return false;
    }
#endif // GGML_USE_HIP

    return true;
}

static int save_models(const std::string & arch_filter, const size_t seed, const float stdev, const int verbosity, const std::string & dir) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } log_old;

        int verbosity;

        user_data_t(int verbosity) : verbosity(verbosity) {
            llama_log_get(&log_old.callback, &log_old.user_data);
        }
    };
    user_data_t ud(verbosity);

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        int verbosity = common_log_get_verbosity(level);
        if (verbosity <= ud->verbosity) {
            ud->log_old.callback(level, text, ud->log_old.user_data);
        }
    }, &ud);

    for (const llm_arch & arch : llama_arch_all()) {
        if (arch == LLM_ARCH_UNKNOWN) {
            continue;
        }
        if (!arch_matches(arch_filter, arch)) {
            continue;
        }
        if (arch == LLM_ARCH_EAGLE3 || arch == LLM_ARCH_DFLASH || arch == LLM_ARCH_GEMMA4_ASSISTANT) {
            continue;
        }
        for (bool moe : {false, true}) {
            if (moe && !moe_implemented(arch)) {
                continue;
            }
            if (!moe && moe_mandatory(arch)) {
                continue;
            }
            if (!llama_arch_supports_save(arch) || !arch_supported(arch)) {
                LOG_INF("%s: %s model (%s) is unsupported, skipping\n", __func__, llama_arch_name(arch), moe ? "MoE" : "dense");
                continue;
            }
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe);
            llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
            const std::string path = dir + "/" + llama_arch_name(arch) + (moe ? "-moe.gguf" : "-dense.gguf");
            LOG_INF("%s: '%s %s' -> %s ...", __func__, llama_arch_name(arch), moe ? "MoE" : "dense", path.c_str());
            llama_model_save_to_file(model.get(), path.c_str());
            const std::uintmax_t size = std::filesystem::file_size(path);
            LOG_CNT(" (%.2f MB)\n", (double) size / (1024.0 * 1024.0));
        }
    }
    llama_log_set(ud.log_old.callback, ud.log_old.user_data);
    return 0;
}

// the CPU and the GPU of an Apple SoC carry the same description, the name tells them apart (CPU, MTL0)
static std::string get_device_label(ggml_backend_dev_t dev) {
    const char * desc = ggml_backend_dev_description(dev);
    const char * name = ggml_backend_dev_name(dev);

    if (strcmp(desc, name) == 0) {
        return desc;
    }

    return std::string(desc) + " (" + name + ")";
}

static int test_backends(const std::string & arch_filter, const size_t seed, const float stdev, const int verbosity, const char * target_backend) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } log_old;

        int verbosity;

        user_data_t(int verbosity) : verbosity(verbosity) {
            llama_log_get(&log_old.callback, &log_old.user_data);
        }
    };
    user_data_t ud(verbosity);

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        int verbosity = common_log_get_verbosity(level);
        if (verbosity <= ud->verbosity) {
            ud->log_old.callback(level, text, ud->log_old.user_data);
        }
    }, &ud);

    const std::vector<llama_token> tokens = get_tokens(128, 128, seed);

    struct device_config {
        std::vector<ggml_backend_dev_t> devs;
        std::string                     label;
        llama_split_mode                split_mode;
        const llama_model_tensor_buft_override * experts; // where to keep the experts instead of the devices, see host_experts_test
        size_t                          moe_cache_size;
        float                           moe_cache_cpu_share;

        device_config(std::vector<ggml_backend_dev_t> devs, std::string name, llama_split_mode split_mode, const llama_model_tensor_buft_override * experts = nullptr, size_t moe_cache_size = 0,
                float moe_cache_cpu_share = 0.0f)
            : devs(std::move(devs)), label(std::move(name)), split_mode(split_mode), experts(experts), moe_cache_size(moe_cache_size),
              moe_cache_cpu_share(moe_cache_cpu_share) {}
    };

    const llama_model_tensor_buft_override host_experts_overrides[] = {
        { LLM_FFN_EXPS_REGEX, ggml_backend_cpu_buffer_type() },
        { nullptr, nullptr },
    };
    const llama_model_tensor_buft_override non_host_experts_overrides[] = {
        { LLM_FFN_EXPS_REGEX, non_host_buffer_type() },
        { nullptr, nullptr },
    };

    std::vector<device_config> dev_configs;
    size_t max_device_label_length = 4;
    {
        std::vector<ggml_backend_dev_t> devices_meta;
        {
            const size_t device_count = ggml_backend_dev_count();
            for (size_t i = 0; i < device_count; i++) {
                ggml_backend_dev_t dev = ggml_backend_dev_get(i);
                if (target_backend != nullptr && strcmp(target_backend, ggml_backend_dev_name(dev)) != 0) {
                    continue;
                }
                dev_configs.emplace_back(std::vector<ggml_backend_dev_t>{dev}, get_device_label(dev), LLAMA_SPLIT_MODE_LAYER);
                max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());

                // cpu-based devices cannot be used in tensor split mode
                if (ggml_backend_dev_buffer_type(dev) != ggml_backend_cpu_buffer_type()) {
                    devices_meta.push_back(dev);
                }
            }
        }

        if (target_backend == nullptr) {
            dev_configs.emplace_back(devices_meta, "Meta", LLAMA_SPLIT_MODE_TENSOR);
        }

        // the ops that use the experts are offloaded to the first device and the scheduler copies the used experts
        if (!devices_meta.empty()) {
            dev_configs.emplace_back(devices_meta, "Host experts", LLAMA_SPLIT_MODE_LAYER, host_experts_overrides);
            max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());
        }

        // the ops that use the host experts run on a GPU and read the experts from a cache
        // the cache has only a few slots (4 for 288 KiB experts), so the experts are evicted and uploaded again
        if (!devices_meta.empty()) {
            const enum ggml_backend_dev_type type = ggml_backend_dev_type(devices_meta[0]);
            if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                dev_configs.emplace_back(std::vector<ggml_backend_dev_t>{devices_meta[0]}, "MoE cache", LLAMA_SPLIT_MODE_LAYER, host_experts_overrides, 1536*1024);
                max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());
                // room for all the experts that are used, so after the first tokens every lookup is a hit
                dev_configs.emplace_back(std::vector<ggml_backend_dev_t>{devices_meta[0]}, "MoE cache, no eviction", LLAMA_SPLIT_MODE_LAYER, host_experts_overrides, 4096*1024);
                max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());
                // the cache reads the experts with ggml_backend_tensor_get
                dev_configs.emplace_back(std::vector<ggml_backend_dev_t>{devices_meta[0]}, "MoE cache, non-host", LLAMA_SPLIT_MODE_LAYER, non_host_experts_overrides, 1536*1024);
                max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());
                // once the cache is full, the CPU computes half of the misses from the host experts
                // the experts of the CPU read zero slots, which take part of the budget: 5 slots are left
                dev_configs.emplace_back(std::vector<ggml_backend_dev_t>{devices_meta[0]}, "MoE cache, CPU share", LLAMA_SPLIT_MODE_LAYER, host_experts_overrides, 2304*1024, 0.5f);
                max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());
                // each GPU caches the layers assigned to it, the budget is split between the GPUs
                if (devices_meta.size() > 1) {
                    dev_configs.emplace_back(devices_meta, "MoE cache, layer split", LLAMA_SPLIT_MODE_LAYER, host_experts_overrides, 1536*1024*devices_meta.size());
                    max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());
                }
            }
        }
    }

    size_t max_arch_name_length = 0;
    for (const llm_arch & arch : llama_arch_all()) {
        max_arch_name_length = std::max(max_arch_name_length, strlen(llama_arch_name(arch)));
    }

    const std::string template_header  = std::string("|%" + std::to_string(max_arch_name_length) + "s|%") + std::to_string(max_device_label_length) + "s|%6s|%15s|%9s|%15s|\n";
    const std::string template_row_cfg = std::string("|%" + std::to_string(max_arch_name_length) + "s|%") + std::to_string(max_device_label_length) + "s|%6s|";
    const std::string template_row_res = "%15s %10s|%20s|%15s %10s|\n";

    bool all_ok = true;
    size_t n_tests = 0;
    size_t n_failed = 0;
    common_log_flush(common_log_main());
    LOG(template_header.c_str(), "Model arch.", "Device", "Config", "NMSE vs. CPU", "Roundtrip", "Mixed batch");
    LOG("|");
    for (size_t i = 0; i < max_arch_name_length; i++) {
        LOG("-");
    }
    LOG("|");
    for (size_t i = 0; i < max_device_label_length; i++) {
        LOG("-");
    }
    LOG("|------|---------------|---------|---------------|\n");
    for (const llm_arch & arch : llama_arch_all()) {
        if (arch == LLM_ARCH_UNKNOWN) {
            continue;
        }
        if (!arch_matches(arch_filter, arch)) {
            continue;
        }
        if (arch == LLM_ARCH_EAGLE3 || arch == LLM_ARCH_DFLASH || arch == LLM_ARCH_GEMMA4_ASSISTANT) {
            continue;
        }

        const bool encode = arch == LLM_ARCH_T5 || arch == LLM_ARCH_COHERE_ASR_V2 || arch == LLM_ARCH_DREAM || arch == LLM_ARCH_LLADA || arch == LLM_ARCH_LLADA_MOE || arch == LLM_ARCH_RND1;
        for (bool moe : {false, true}) {
            if (moe && !moe_implemented(arch)) {
                continue;
            }
            if (!moe && moe_mandatory(arch)) {
                continue;
            }
            const std::string config_name = moe ? "MoE" : "Dense";
            // the router picks the same experts for every token (see fill_exp_probs_b) and the layers share the MoE cache:
            // the experts of 3 MoE layers do not fit, so the cache fills and evicts
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe, moe && host_experts_test(arch) ? 4 : 0);
            if (arch == LLM_ARCH_BAILINGMOE3) {
                GGML_ASSERT(gguf_remove_key(gguf_ctx.get(), "bailingmoe3.kda.safe_gate") >= 0);
            }
            std::pair<llama_model_ptr, llama_context_ptr> model_and_ctx_cpu;
            std::vector<float> logits_cpu;
            for (device_config & dc : dev_configs) {
                if (dc.experts && (!moe || !host_experts_test(arch))) {
                    continue;
                }
                const llama_model_tensor_buft_override * overrides = dc.experts;

                // print test config first; should anything fail during model loading or inference, at least we know which test case caused it
                LOG(template_row_cfg.c_str(), llama_arch_name(arch), dc.label.c_str(), config_name.c_str());
                fflush(stdout);

                std::pair<llama_model_ptr, llama_context_ptr> model_and_ctx_dev;
                std::vector<float> logits_dev;
                std::string status_nmse      = "\033[1;33mSKIP\033[0m";
                std::string status_roundtrip = "\033[1;33mSKIP\033[0m";
                std::string status_mixed     = "\033[1;33mSKIP\033[0m";
                char nmse_str[12] = {0};
                char mixed_str[12] = {0};

                bool skip = !arch_supported(arch) || (dc.split_mode == LLAMA_SPLIT_MODE_TENSOR && dc.devs.empty()) ||
                    (dc.experts == non_host_experts_overrides && !supports_moe_cache(dc.devs[0]));
                bool test_executed = false;
                bool test_ok = true;
                if (!skip) {
                    if (logits_cpu.empty()) {
                        model_and_ctx_cpu = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, stdev, {}, LLAMA_SPLIT_MODE_LAYER, encode);
                        if (arch == LLM_ARCH_GLM_LOOP) {
                            GGML_ASSERT(llama_model_n_layer(model_and_ctx_cpu.first.get()) == 7);
                            GGML_ASSERT(llama_model_n_layer_offload(model_and_ctx_cpu.first.get()) == 5);
                        }
                        logits_cpu = get_logits(model_and_ctx_cpu.first.get(), model_and_ctx_cpu.second.get(), tokens, encode);
                    }
                    if (dc.split_mode != LLAMA_SPLIT_MODE_TENSOR || llama_arch_supports_sm_tensor(arch)) {
                        test_executed = true;
                        model_and_ctx_dev = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, stdev, dc.devs, dc.split_mode, encode, overrides, dc.moe_cache_size, dc.moe_cache_cpu_share);
                        logits_dev = get_logits(model_and_ctx_dev.first.get(), model_and_ctx_dev.second.get(), tokens, encode);
                        const double nmse_val = nmse(logits_cpu, logits_dev);
                        snprintf(nmse_str, sizeof(nmse_str), "(%.2e)", nmse_val);
                        status_nmse = "\033[1;32mOK\033[0m";
                        // hrm_text repeats its stacks, which accumulates rounding error
                        const double nmse_max = arch == LLM_ARCH_HRM_TEXT ? 5e-4 : 1e-4;
                        if (nmse_val > nmse_max) {
                            test_ok = false;
                            status_nmse = "\033[1;31mFAIL\033[0m";
                        }

                        // chunked decode matches a single batch only with causal attention over a memory
                        llama_context * lctx_dev = model_and_ctx_dev.second.get();
                        if (!encode && llama_get_memory(lctx_dev) != nullptr) {
                            std::vector<float> embd_mixed((size_t) llama_model_n_embd_inp(model_and_ctx_dev.first.get())*tokens.size()/4);
                            std::mt19937 gen(seed);
                            std::normal_distribution<float> dis(0.0f, stdev);
                            for (float & v : embd_mixed) {
                                v = dis(gen);
                            }
                            std::vector<float> logits_mixed;
                            std::vector<float> logits_chunks;
                            if (llama_arch_supports_mixed_batch(arch)) {
                                if (get_logits_mixed(model_and_ctx_dev.first.get(), lctx_dev, tokens, embd_mixed, false, logits_chunks) != 0 ||
                                    get_logits_mixed(model_and_ctx_dev.first.get(), lctx_dev, tokens, embd_mixed, true,  logits_mixed)  != 0) {
                                    throw std::runtime_error("failed to decode mixed batch");
                                }
                                double nmse_mixed = nmse(logits_chunks, logits_mixed);
                                if ((arch == LLM_ARCH_LLAMA || arch == LLM_ARCH_QWEN3VL || arch == LLM_ARCH_GEMMA4) && dc.split_mode == LLAMA_SPLIT_MODE_LAYER) {
                                    for (bool mixed : {false, true}) {
                                        if (get_logits_mixed(model_and_ctx_dev.first.get(), lctx_dev, tokens, embd_mixed, mixed, logits_mixed, dc.devs[0]) != 0) {
                                            throw std::runtime_error("failed to decode tensor embeddings");
                                        }
                                        nmse_mixed = std::max(nmse_mixed, nmse(logits_chunks, logits_mixed));
                                    }
                                }
                                snprintf(mixed_str, sizeof(mixed_str), "(%.2e)", nmse_mixed);
                                status_mixed = "\033[1;32mOK\033[0m";
                                if (nmse_mixed > 1e-4) {
                                    test_ok = false;
                                    status_mixed = "\033[1;31mFAIL\033[0m";
                                }
                            } else {
                                // must be rejected as an invalid batch, mute the expected error log
                                ud.verbosity = LOG_LEVEL_OUTPUT;
                                const int32_t err = get_logits_mixed(model_and_ctx_cpu.first.get(), model_and_ctx_cpu.second.get(), tokens, embd_mixed, true, logits_mixed);
                                ud.verbosity = verbosity;
                                if (err != -1) {
                                    test_ok = false;
                                    status_mixed = "\033[1;31mFAIL\033[0m";
                                }
                            }
                        }

                        // runs after the mixed batch check, as it leaves the context with non-causal attention
                        if (!encode && !check_causal_attn_toggle(model_and_ctx_dev.first.get(), model_and_ctx_dev.second.get(), tokens)) {
                            if (test_ok) {
                                status_nmse = "\033[1;31mFAIL\033[0m (toggle)";
                            }
                            test_ok = false;
                        }

                        // the k-pool layout is updated in place when drafts are rejected
                        // TODO: the meta backend aborts with n_rs_seq > 0 (view of permuted tensor not implemented)
                        if ((arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_GLM5_NEXT || arch == LLM_ARCH_GLM_LOOP ||
                                 arch == LLM_ARCH_NEMOCHONK) && dc.split_mode != LLAMA_SPLIT_MODE_TENSOR) {
                            const double nmse_rollback = check_draft_rollback(model_and_ctx_dev.first.get(), tokens, logits_dev);
                            if (!(nmse_rollback <= 1e-4)) {
                                if (test_ok) {
                                    status_nmse = "\033[1;31mFAIL\033[0m (rollback)";
                                }
                                test_ok = false;
                            }
                        }
                    }

                    if (llama_arch_supports_save(arch) && dc.split_mode != LLAMA_SPLIT_MODE_TENSOR) {
                        test_executed = true;
                        GGML_ASSERT(model_and_ctx_dev.first && model_and_ctx_dev.second);
                        // FIXME: when adding a tensor to a gguf_context a copy is made, this changes the pointer which the meta backend
                        //     in turn uses to map the tensors to their simple equivalents - this is fundamentally incompatible
                        const std::string path = get_tmp_gguf_path();
                        llama_model_save_to_file(model_and_ctx_dev.first.get(), path.c_str());
                        FILE * file = fopen(path.c_str(), "rb");
                        GGML_ASSERT(file != nullptr);

                        {
                            auto model_and_ctx_roundtrip = get_model_and_ctx(nullptr, file, seed, stdev, dc.devs, dc.split_mode, encode, overrides, dc.moe_cache_size, dc.moe_cache_cpu_share);
                            const std::vector<float> logits_roundtrip = get_logits(
                                model_and_ctx_roundtrip.first.get(), model_and_ctx_roundtrip.second.get(), tokens, encode);
                            status_roundtrip = "\033[1;32mOK\033[0m";
                            GGML_ASSERT(logits_roundtrip.size() == logits_dev.size());
                            for (size_t i = 0; i < logits_roundtrip.size(); i++) {
                                if (logits_roundtrip[i] != logits_dev[i]) {
                                    test_ok = false;
                                    status_roundtrip = "\033[1;31mFAIL\033[0m";
                                    break;
                                }
                            }
                        }

                        fclose(file);
                        std::filesystem::remove(path);
                    }
                }

                if (test_executed) {
                    n_tests++;
                    if (!test_ok) {
                        n_failed++;
                        all_ok = false;
                    }
                }

                // log the results for this test case
                LOG(template_row_res.c_str(), status_nmse.c_str(), nmse_str, status_roundtrip.c_str(), status_mixed.c_str(), mixed_str);
            }
        }
    }

    if (n_tests == 0) {
        LOG("Summary: no tests executed\n");
    } else if (n_failed == 0) {
        LOG("Summary: all %zu test(s) passed\n", n_tests);
    } else {
        LOG("Summary: %zu test(s) executed, %zu failed\n", n_tests, n_failed);
    }

    llama_log_set(ud.log_old.callback, ud.log_old.user_data);
    return all_ok ? 0 : 1;
}

struct kv_shift_move {
    llama_pos p0;
    llama_pos p1;
    llama_pos delta;
};

static void decode_range(llama_context * lctx, const llama_token * tokens, uint32_t n_tokens, llama_pos pos0, llama_seq_id seq_id, bool output) {
    common_batch batch(lctx);
    for (uint32_t i = 0; i < n_tokens; i++) {
        batch.add(tokens[i], pos0 + i, seq_id, output || i == n_tokens - 1);
    }
    if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        throw std::runtime_error("failed to decode batch");
    }
}

// the raw attention scores of each layer are linear in K, unlike the logits they do not depend on how sharp the attention is
struct kq_capture {
    bool active = false;
    std::vector<std::pair<std::string, std::vector<float>>> data;
};

// the scores are compared cell by cell, so the cells of the probe must match: prefix and probe fit in the SWA window,
// otherwise the probe can reuse a masked SWA cell in one run and not in the other
static bool kq_capture_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    kq_capture * cap = (kq_capture *) user_data;
    const char * name = ggml_get_name(t);
    const bool want = cap->active && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
        (strncmp(name, "kq-", 3) == 0 || strncmp(name, "indexer_kq-", 11) == 0 || strncmp(name, "indexer_score-", 14) == 0);
    if (ask) {
        return want;
    }
    if (want) {
        std::vector<float> buf(ggml_nelements(t));
        ggml_backend_tensor_get(t, buf.data(), 0, ggml_nbytes(t));
        auto it = std::find_if(cap->data.begin(), cap->data.end(), [&](const auto & e) { return e.first == name; });
        if (it == cap->data.end()) {
            cap->data.emplace_back(name, std::move(buf));
        } else {
            it->second = std::move(buf);
        }
    }
    return true;
}

struct kq_diff {
    double      worst = 0.0;
    std::string first_bad; // first tensor above the threshold, later layers can inherit its error through Q
    std::string bad;       // all tensors above the threshold, with their nmse
};

static kq_diff compare_kq(const std::vector<std::pair<std::string, std::vector<float>>> & ref,
                          const std::vector<std::pair<std::string, std::vector<float>>> & cur, double thold) {
    if (ref.size() != cur.size()) {
        throw std::runtime_error("kq tensor count mismatch");
    }
    kq_diff res;
    for (size_t i = 0; i < ref.size(); i++) {
        if (ref[i].first != cur[i].first || ref[i].second.size() != cur[i].second.size()) {
            throw std::runtime_error("kq tensor mismatch: " + ref[i].first);
        }
        double mse_a_b = 0.0;
        double mse_a_0 = 0.0;
        for (size_t j = 0; j < ref[i].second.size(); j++) {
            const double a = ref[i].second[j];
            const double b = cur[i].second[j];
            // masked rows may hold -inf in both
            if (!std::isfinite(a) && a == b) {
                continue;
            }
            mse_a_b += (a - b)*(a - b);
            mse_a_0 += a*a;
        }
        const double val = mse_a_b == 0.0 ? 0.0 : mse_a_0 == 0.0 ? INFINITY : mse_a_b/mse_a_0;
        res.worst = std::max(res.worst, std::isnan(val) ? INFINITY : val);
        if (!(val <= thold)) {
            if (res.first_bad.empty()) {
                res.first_bad = ref[i].first;
            }
            char buf[64];
            snprintf(buf, sizeof(buf), " %s=%.1e", ref[i].first.c_str(), val);
            res.bad += buf;
        }
    }
    return res;
}

// decodes the prefix at pos_prefix, applies each step of moves with its own K-shift and returns the logits of the probe at pos_probe
static std::vector<float> get_logits_kv_shift(
        llama_model * model, llama_context * lctx, kq_capture & cap, const std::vector<llama_token> & prefix, const std::vector<llama_token> & probe,
        llama_pos pos_prefix, const std::vector<std::vector<kv_shift_move>> & steps, llama_pos pos_probe) {
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    llama_memory_t mem = llama_get_memory(lctx);

    cap.data.clear();
    llama_memory_clear(mem, true);
    decode_range(lctx, prefix.data(), prefix.size(), pos_prefix, 0, false);

    for (size_t i = 0; i < steps.size(); i++) {
        for (const kv_shift_move & mv : steps[i]) {
            llama_memory_seq_add(mem, 0, mv.p0, mv.p1, mv.delta);
        }
        // there is no public API to apply a pending shift, a decode of a throwaway token in seq 1 does it
        if (i + 1 < steps.size()) {
            decode_range(lctx, probe.data(), 1, 0, 1, false);
            llama_memory_seq_rm(mem, 1, -1, -1);
        }
    }

    cap.active = true;
    decode_range(lctx, probe.data(), probe.size(), pos_probe, 0, true);
    cap.active = false;

    std::vector<float> ret;
    ret.reserve(probe.size()*n_vocab);
    for (uint32_t i = 0; i < probe.size(); i++) {
        const float * logits_ith = llama_get_logits_ith(lctx, i);
        ret.insert(ret.end(), logits_ith, logits_ith + n_vocab);
    }
    return ret;
}

// a K-shift is correct if decoding at [d, d+n) and shifting by -d gives the same probe logits as decoding at [0, n)
static int test_kv_shift(const std::string & arch_filter, const size_t seed, const float stdev, const int verbosity) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } log_old;

        int verbosity;

        user_data_t(int verbosity) : verbosity(verbosity) {
            llama_log_get(&log_old.callback, &log_old.user_data);
        }
    };
    user_data_t ud(verbosity);

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        int verbosity = common_log_get_verbosity(level);
        if (verbosity <= ud->verbosity) {
            ud->log_old.callback(level, text, ud->log_old.user_data);
        }
    }, &ud);

    // n_prefix + n_probe stays below the fixture SWA window (n_ctx/8 = 32)
    const uint32_t  n_prefix = 20;
    const uint32_t  n_probe  = 8;
    const llama_pos d        = 64;
    const llama_pos gap      = 4;

    const std::vector<llama_token> tokens = get_tokens(n_prefix + n_probe, 128, seed);
    const std::vector<llama_token> prefix(tokens.begin(), tokens.begin() + n_prefix);
    const std::vector<llama_token> probe (tokens.begin() + n_prefix, tokens.end());

    const std::vector<std::vector<kv_shift_move>> steps_shift  = { { { d, d + (llama_pos) n_prefix, -d } } };
    const std::vector<std::vector<kv_shift_move>> steps_shift2 = { { { d, d + (llama_pos) n_prefix, -d/2 } }, { { d/2, d/2 + (llama_pos) n_prefix, -d/2 } } };
    // control: the second half of the prefix ends up gap positions too far, which tells if the probe is sensitive to K positions at all
    const std::vector<std::vector<kv_shift_move>> steps_ctrl   = { {
        { d,                           d + (llama_pos) n_prefix/2, -d       },
        { d + (llama_pos) n_prefix/2,  d + (llama_pos) n_prefix,   -d + gap },
    } };

    size_t max_arch_name_length = 0;
    for (const llm_arch & arch : llama_arch_all()) {
        max_arch_name_length = std::max(max_arch_name_length, strlen(llama_arch_name(arch)));
    }
    const std::string template_row = "|%" + std::to_string(max_arch_name_length) + "s|%6s|%10s|%10s|%10s|%10s|%s\n";

    size_t n_tests  = 0;
    size_t n_failed = 0;
    common_log_flush(common_log_main());
    LOG(template_row.c_str(), "Model arch.", "Config", "Shift kq", "Shift2 kq", "Logits", "Control kq", "Status");

    for (const llm_arch & arch : llama_arch_all()) {
        if (arch == LLM_ARCH_UNKNOWN || !arch_matches(arch_filter, arch) || !arch_supported(arch)) {
            continue;
        }
        if (arch == LLM_ARCH_EAGLE3 || arch == LLM_ARCH_DFLASH || arch == LLM_ARCH_GEMMA4_ASSISTANT) {
            continue;
        }
        const bool encode = arch == LLM_ARCH_T5 || arch == LLM_ARCH_COHERE_ASR_V2 || arch == LLM_ARCH_DREAM || arch == LLM_ARCH_LLADA || arch == LLM_ARCH_LLADA_MOE || arch == LLM_ARCH_RND1;
        if (encode) {
            continue;
        }
        for (bool moe : {false, true}) {
            if (moe && !moe_implemented(arch)) {
                continue;
            }
            if (!moe && moe_mandatory(arch)) {
                continue;
            }
            const char * config_name = moe ? "MoE" : "Dense";

            // the hidden states of the prefix depend on the absolute position:
            // hunyuan/maincoder apply q/k norm weights after RoPE
            // mistral-large4 SSMax is made constant via pos_invariant, so it uses the strict threshold
            const bool pos_dependent = arch == LLM_ARCH_HUNYUAN_MOE || arch == LLM_ARCH_HUNYUAN_DENSE || arch == LLM_ARCH_MAINCODER;
            const double thold = pos_dependent ? 1e-4 : 1e-6;

            // at least 4 layers, so that "every 4th layer" patterns (NoPE, full attention) are covered
            // smallthinker always ropes with 4
            const uint32_t n_layer_min = arch == LLM_ARCH_SMALLTHINKER ? 8 : 4;
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe, n_layer_min);
            // different bases, so that a shift using the wrong one is caught
            gguf_set_val_f32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_ROPE_FREQ_BASE).c_str(),     20000.0f);
            gguf_set_val_f32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_ROPE_FREQ_BASE_SWA).c_str(), 10000.0f);
            if (arch == LLM_ARCH_BAILINGMOE3) {
                GGML_ASSERT(gguf_remove_key(gguf_ctx.get(), "bailingmoe3.kda.safe_gate") >= 0);
            }

            llama_model_ptr model;
            try {
                model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {}, LLAMA_SPLIT_MODE_LAYER, nullptr, true);
            } catch (const std::exception & err) {
                LOG(template_row.c_str(), llama_arch_name(arch), config_name, "", "", "", "", "\033[1;31mERROR\033[0m (model load)");
                n_tests++;
                n_failed++;
                continue;
            }
            // absolute position embeddings are not translation invariant, the comparison does not hold
            if (llama_model_rope_type(model.get()) == LLAMA_ROPE_TYPE_NONE) {
                LOG(template_row.c_str(), llama_arch_name(arch), config_name, "", "", "", "", "\033[1;33mSKIP\033[0m (no rope)");
                continue;
            }

            LOG("|%*s|%6s|", (int) max_arch_name_length, llama_arch_name(arch), config_name);
            fflush(stdout);

            llama_context_params ctx_params = llama_context_default_params();
            ctx_params.n_ctx           = 0;
            ctx_params.n_threads       = 4;
            ctx_params.n_threads_batch = 4;
            ctx_params.n_seq_max       = 2;
            ctx_params.kv_unified      = true;
            ctx_params.type_k          = GGML_TYPE_F32;
            ctx_params.type_v          = GGML_TYPE_F32;
            ctx_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
            // differs from the SWA default, so that a shift using the wrong scale is caught
            ctx_params.rope_scaling_type = LLAMA_ROPE_SCALING_TYPE_LINEAR;
            ctx_params.rope_freq_scale   = 0.5f;
            kq_capture cap;
            ctx_params.cb_eval           = kq_capture_cb;
            ctx_params.cb_eval_user_data = &cap;

            ud.verbosity = LOG_LEVEL_OUTPUT;
            llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
            ud.verbosity = verbosity;
            if (!lctx) {
                LOG("%10s|%10s|%10s|%10s|\033[1;33mSKIP\033[0m (context)\n", "", "", "", "");
                continue;
            }
            llama_memory_t mem = llama_get_memory(lctx.get());
            if (mem == nullptr || !llama_memory_can_shift(mem)) {
                LOG("%10s|%10s|%10s|%10s|\033[1;33mSKIP\033[0m (no shift)\n", "", "", "", "");
                continue;
            }

            std::string status;
            char shift_str[16]  = "";
            char shift2_str[16] = "";
            char logits_str[16] = "";
            char ctrl_str[16]   = "";
            n_tests++;
            try {
                const std::vector<float> logits_ref = get_logits_kv_shift(model.get(), lctx.get(), cap, prefix, probe, 0, {}, n_prefix);
                const auto kq_ref = cap.data;
                if (verbosity >= LOG_LEVEL_INFO) {
                    for (const auto & e : kq_ref) {
                        LOG("[%s: %zu] ", e.first.c_str(), e.second.size());
                    }
                }
                const std::vector<float> logits_shift = get_logits_kv_shift(model.get(), lctx.get(), cap, prefix, probe, d, steps_shift, n_prefix);
                const kq_diff diff_shift = compare_kq(kq_ref, cap.data, thold);
                get_logits_kv_shift(model.get(), lctx.get(), cap, prefix, probe, d, steps_shift2, n_prefix);
                const kq_diff diff_shift2 = compare_kq(kq_ref, cap.data, thold);
                const std::vector<float> logits_ctrl = get_logits_kv_shift(model.get(), lctx.get(), cap, prefix, probe, d, steps_ctrl, n_prefix + gap);
                const kq_diff diff_ctrl = compare_kq(kq_ref, cap.data, thold);

                const double nmse_logits = nmse(logits_ref, logits_shift);
                snprintf(shift_str,  sizeof(shift_str),  "%.2e", diff_shift.worst);
                snprintf(shift2_str, sizeof(shift2_str), "%.2e", diff_shift2.worst);
                snprintf(logits_str, sizeof(logits_str), "%.2e", nmse_logits);
                snprintf(ctrl_str,   sizeof(ctrl_str),   "%.2e", diff_ctrl.worst);

                if (kq_ref.empty()) {
                    status = "\033[1;33mSKIP\033[0m (no kq captured)";
                } else if (!diff_shift.first_bad.empty() || !diff_shift2.first_bad.empty()) {
                    n_failed++;
                    status = "\033[1;31mFAIL\033[0m" + (diff_shift.bad.empty() ? " x2:" + diff_shift2.bad : diff_shift.bad);
                } else if (!(diff_ctrl.worst > 10*thold)) {
                    status = "\033[1;33mOK\033[0m (low sensitivity)";
                } else {
                    status = "\033[1;32mOK\033[0m";
                }
            } catch (const std::exception & err) {
                n_failed++;
                status = std::string("\033[1;31mERROR\033[0m (") + err.what() + ")";
            }
            LOG("%10s|%10s|%10s|%10s|%s\n", shift_str, shift2_str, logits_str, ctrl_str, status.c_str());
        }
    }

    if (n_tests == 0) {
        LOG("Summary: no tests executed\n");
    } else if (n_failed == 0) {
        LOG("Summary: all %zu test(s) passed\n", n_tests);
    } else {
        LOG("Summary: %zu test(s) executed, %zu failed\n", n_tests, n_failed);
    }

    llama_log_set(ud.log_old.callback, ud.log_old.user_data);
    return n_failed == 0 ? 0 : 1;
}

// kv f16 shadow (LLAMA_KV_F16_SHADOW): the copy must equal the dequantized q4_0 cache in every cell whenever a graph runs.
// A state restore writes the q4_0 rows through the real deferred readers of llama-context.cpp: llama_io_read_host
// commits in its destructor (llama_state_seq_set_data), llama_io_read_device copies from the device save buffers in
// its destructor (LLAMA_STATE_SEQ_FLAGS_ON_DEVICE). Both run after the memory module has returned from state_read.
// The restored rows land in cells that are moved (other than the saved ones) and reused (they hold older rows of
// another sequence). The CPU flash attention ignores the copy, so the copy is checked directly, cell by cell.

// cells whose f16 copy differs from the dequantized q4_0 row, over all layers with a copy, K and V; -1 if no layer has a copy
static int64_t kv_f16_shadow_stale_cells(llama_kv_cache * kv) {
    int64_t n_bad = 0;
    bool any = false;
    for (const uint32_t il : kv->get_layer_ids()) {
        for (bool is_k : { true, false }) {
            ggml_tensor * q = kv->get_kv_storage(il, is_k, false);
            ggml_tensor * h = kv->get_kv_storage(il, is_k, true);
            if (!q || !h) {
                continue;
            }
            any = true;
            std::vector<uint8_t>     qb(ggml_nbytes(q));
            std::vector<ggml_fp16_t> hb(ggml_nelements(h)), rb(h->ne[0]);
            ggml_backend_tensor_get(q, qb.data(), 0, qb.size());
            ggml_backend_tensor_get(h, hb.data(), 0, ggml_nbytes(h));
            for (int64_t r = 0; r < q->ne[1]; ++r) {
                ggml_kv_deq_row_q4_0(qb.data() + r*q->nb[1], rb.data(), h->ne[0]);
                n_bad += memcmp(rb.data(), hb.data() + r*h->ne[0], h->ne[0]*sizeof(ggml_fp16_t)) != 0;
            }
        }
    }
    return any ? n_bad : -1;
}

static int test_kv_f16_shadow(const size_t seed, const float stdev, const char * target_backend) {
    // read once by the first cache constructor
    // Set LLAMA_KV_F16_SHADOW=1 in the test environment.

    const llm_arch arch = LLM_ARCH_QWEN4EXP;
    gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, /*moe =*/ true);

    std::vector<ggml_backend_dev_t> devs;
    if (target_backend) {
        devs.push_back(ggml_backend_dev_by_name(target_backend));
    }
    llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, devs);
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx           = 0;
    ctx_params.n_threads       = 4;
    ctx_params.n_threads_batch = 4;
    ctx_params.n_ubatch        = 64;
    ctx_params.n_seq_max       = 2;
    ctx_params.kv_unified      = true;
    ctx_params.type_k          = GGML_TYPE_Q4_0;
    ctx_params.type_v          = GGML_TYPE_Q4_0;
    ctx_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;

    llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
    if (!lctx) {
        throw std::runtime_error("failed to create llama context");
    }
    llama_memory_t mem = llama_get_memory(lctx.get());
    auto * hyb = dynamic_cast<llama_memory_hybrid *>(mem);
    if (!hyb) {
        throw std::runtime_error("qwen4exp memory is not hybrid");
    }
    llama_kv_cache * kv = hyb->get_mem_attn();

    int n_fail = 0;
    auto check = [&](bool ok, const char * what) {
        LOG("kv-f16-shadow: %-72s %s\n", what, ok ? "OK" : "FAIL");
        n_fail += !ok;
    };

    const uint32_t n_a = 16;
    const std::vector<llama_token> a = get_tokens(n_a, n_vocab, seed);
    const std::vector<llama_token> b = get_tokens(24, n_vocab, seed + 1);
    const llama_token t_next = a[3];

    // reference: the logits of t_next after a, decoded without any restore
    std::vector<float> logits_ref;
    {
        llama_memory_clear(mem, true);
        decode_range(lctx.get(), a.data(), n_a, 0, 0, false);
        decode_range(lctx.get(), &t_next, 1, n_a, 0, true);
        const float * l = llama_get_logits_ith(lctx.get(), 0);
        logits_ref.assign(l, l + n_vocab);
    }
    check(kv_f16_shadow_stale_cells(kv) == 0, "copy active and consistent after plain decodes");

    for (const llama_state_seq_flags flags : { (llama_state_seq_flags) 0, (llama_state_seq_flags) LLAMA_STATE_SEQ_FLAGS_ON_DEVICE }) {
        const char * reader = flags ? "device reader" : "host reader";
        char what[128];

        // save sequence 0 = a, in cells [0, n_a)
        llama_memory_clear(mem, true);
        decode_range(lctx.get(), a.data(), n_a, 0, 0, false);
        std::vector<uint8_t> blob(llama_state_seq_get_size_ext(lctx.get(), 0, flags));
        if (blob.empty() || llama_state_seq_get_data_ext(lctx.get(), blob.data(), blob.size(), 0, flags) != blob.size()) {
            throw std::runtime_error("failed to save sequence 0");
        }

        // sequence 1 fills cells [0, 24) with other rows, then only 4 of them stay used: the restore must go to
        // cells [4, 4 + n_a), which hold old sequence 1 rows and are not the saved cells
        llama_memory_clear(mem, true);
        decode_range(lctx.get(), b.data(), 24, 0, 1, false);
        llama_memory_seq_rm(mem, 1, -1, -1);
        decode_range(lctx.get(), b.data(), 4, 0, 1, false);
        snprintf(what, sizeof(what), "%s: consistent before the restore", reader);
        check(kv_f16_shadow_stale_cells(kv) == 0, what);

        if (llama_state_seq_set_data_ext(lctx.get(), blob.data(), blob.size(), 0, flags) != blob.size()) {
            throw std::runtime_error("failed to restore sequence 0");
        }
        const llama_kv_cells & cells = kv->get_cells(0);
        bool moved = true;
        for (uint32_t i = 0; i < n_a; ++i) {
            moved = moved && cells.seq_has(i + 4, 0);
        }
        snprintf(what, sizeof(what), "%s: restored into moved, reused cells", reader);
        check(moved && cells.seq_has(0, 1) && !cells.seq_has(0, 0), what);

        // the reader has committed. the copy of the restored cells is rebuilt before the next graph, not inside
        // the restore: there the q4_0 rows were not written yet
        const int64_t stale = kv_f16_shadow_stale_cells(kv);
        snprintf(what, sizeof(what), "%s: copy pending after commit (%lld stale cells)", reader, (long long) stale);
        check(stale > 0, what);

        decode_range(lctx.get(), &t_next, 1, n_a, 0, true);
        const float * l = llama_get_logits_ith(lctx.get(), 0);
        const std::vector<float> logits(l, l + n_vocab);
        snprintf(what, sizeof(what), "%s: consistent in every cell after the next decode", reader);
        check(kv_f16_shadow_stale_cells(kv) == 0, what);
        const double err = nmse(logits_ref, logits);
        snprintf(what, sizeof(what), "%s: logits after restore vs reference, nmse %.2e", reader, err);
        check(err < 1e-6, what);
    }

    // failed restore (truncated blob, host reader): the cells of the sequence are zeroed, the copy follows
    {
        llama_memory_clear(mem, true);
        decode_range(lctx.get(), a.data(), n_a, 0, 0, false);
        std::vector<uint8_t> blob(llama_state_seq_get_size(lctx.get(), 0));
        llama_state_seq_get_data(lctx.get(), blob.data(), blob.size(), 0);
        decode_range(lctx.get(), b.data(), 8, 0, 1, false);
        blob.resize(blob.size() - 7);
        const size_t n_read = llama_state_seq_set_data(lctx.get(), blob.data(), blob.size(), 0);
        check(n_read == 0, "truncated restore fails");
        decode_range(lctx.get(), b.data() + 8, 1, 8, 1, true);
        check(kv_f16_shadow_stale_cells(kv) == 0, "consistent in every cell after a failed restore and a decode");
    }

    LOG("kv-f16-shadow: %s\n", n_fail == 0 ? "all checks passed" : "FAILED");
    return n_fail == 0 ? 0 : 1;
}
#ifdef GGML_META_TEST_HOOKS
// TEST-ONLY (scratch builds with -DGGML_META_TEST_HOOKS): six-rank tensor-split Meta f16 K/V shadow restore check.
// Six fake non-host devices compute on the CPU backend but own separate non-host buffers, so the real Meta device,
// Meta buffers and per-rank child tensors are used. The children are read directly from their own memory.

extern "C" {
size_t                     ggml_backend_meta_test_n_children(const struct ggml_tensor * tensor);
const struct ggml_tensor * ggml_backend_meta_test_child(const struct ggml_tensor * tensor, size_t index);
}

static constexpr int META6_N_RANKS = 6;

struct meta6_rank {
    std::string                      name;
    struct ggml_backend_buffer_type  buft;
    struct ggml_backend_device       dev;
    size_t                           n_set = 0;
    size_t                           n_get = 0;
};

struct meta6_buf {
    meta6_rank * rank;
    void       * data;
    size_t       size;
};

static meta6_rank g_meta6[META6_N_RANKS];

static meta6_rank * meta6_rank_of(ggml_backend_buffer_t buffer) {
    return ((meta6_buf *) buffer->context)->rank;
}

static void meta6_buf_free(ggml_backend_buffer_t buffer) {
    meta6_buf * b = (meta6_buf *) buffer->context;
    free(b->data);
    delete b;
}

static void * meta6_buf_get_base(ggml_backend_buffer_t buffer) {
    return ((meta6_buf *) buffer->context)->data;
}

static void meta6_buf_memset(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    meta6_rank_of(buffer)->n_set += size;
    memset((char *) tensor->data + offset, value, size);
}

static void meta6_buf_set(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    meta6_rank_of(buffer)->n_set += size;
    memcpy((char *) tensor->data + offset, data, size);
}

static void meta6_buf_get(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    meta6_rank_of(buffer)->n_get += size;
    memcpy(data, (const char *) tensor->data + offset, size);
}

static void meta6_buf_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    meta6_buf * b = (meta6_buf *) buffer->context;
    memset(b->data, value, b->size);
}

static const ggml_backend_buffer_i meta6_buf_iface = {
    /* .free_buffer     = */ meta6_buf_free,
    /* .get_base        = */ meta6_buf_get_base,
    /* .init_tensor     = */ nullptr,
    /* .memset_tensor   = */ meta6_buf_memset,
    /* .set_tensor      = */ meta6_buf_set,
    /* .get_tensor      = */ meta6_buf_get,
    /* .set_tensor_2d   = */ nullptr,
    /* .get_tensor_2d   = */ nullptr,
    /* .cpy_tensor      = */ nullptr,
    /* .clear           = */ meta6_buf_clear,
    /* .reset           = */ nullptr,
    /* .set_tensor_n    = */ nullptr,
    /* .get_tensor_n    = */ nullptr,
    /* .cpy_tensor_n    = */ nullptr,
};

static const char * meta6_buft_name(ggml_backend_buffer_type_t buft) {
    return ((meta6_rank *) buft->context)->name.c_str();
}

static ggml_backend_buffer_t meta6_buft_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    const size_t padded = GGML_PAD(std::max<size_t>(size, 1), 64);
    meta6_buf * b = new meta6_buf { (meta6_rank *) buft->context, aligned_alloc(64, padded), size };
    GGML_ASSERT(b->data != nullptr);
    memset(b->data, 0, padded);
    return ggml_backend_buffer_init(buft, meta6_buf_iface, b, size);
}

static size_t meta6_buft_alignment(ggml_backend_buffer_type_t) { return 32; }
static bool   meta6_buft_is_host  (ggml_backend_buffer_type_t) { return false; }

static const ggml_backend_buffer_type_i meta6_buft_iface = {
    /* .get_name            = */ meta6_buft_name,
    /* .alloc_buffer        = */ meta6_buft_alloc,
    /* .alloc_buffer_n      = */ nullptr,
    /* .get_alignment       = */ meta6_buft_alignment,
    /* .get_max_size        = */ nullptr,
    /* .get_alloc_size      = */ nullptr,
    /* .get_alloc_size_n    = */ nullptr,
    /* .is_host             = */ meta6_buft_is_host,
};

static const char * meta6_dev_name(ggml_backend_dev_t dev) { return ((meta6_rank *) dev->context)->name.c_str(); }
static void meta6_dev_memory(ggml_backend_dev_t, size_t * free, size_t * total) { *free = *total = size_t(16) << 30; }
static enum ggml_backend_dev_type meta6_dev_type(ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; }

static void meta6_dev_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    props->name        = meta6_dev_name(dev);
    props->description = meta6_dev_name(dev);
    props->type        = GGML_BACKEND_DEVICE_TYPE_GPU;
    props->device_id   = nullptr;
    meta6_dev_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = { false, false, false, false, false };
}

static ggml_backend_t meta6_dev_init(ggml_backend_dev_t dev, const char *) {
    ggml_backend_t be = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(be, 2);
    be->device = dev;
    return be;
}

static ggml_backend_buffer_type_t meta6_dev_buft(ggml_backend_dev_t dev) { return &((meta6_rank *) dev->context)->buft; }

static bool meta6_dev_supports_op(ggml_backend_dev_t, const ggml_tensor * op) {
    return ggml_backend_dev_supports_op(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), op);
}

static bool meta6_dev_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    return buft == meta6_dev_buft(dev) || ggml_backend_buft_is_host(buft);
}

static const ggml_backend_device_i meta6_dev_iface = {
    /* .get_name             = */ meta6_dev_name,
    /* .get_description      = */ meta6_dev_name,
    /* .get_memory           = */ meta6_dev_memory,
    /* .get_type             = */ meta6_dev_type,
    /* .get_props            = */ meta6_dev_props,
    /* .init_backend         = */ meta6_dev_init,
    /* .get_buffer_type      = */ meta6_dev_buft,
    /* .get_host_buffer_type = */ nullptr,
    /* .buffer_from_host_ptr = */ nullptr,
    /* .supports_op          = */ meta6_dev_supports_op,
    /* .supports_buft        = */ meta6_dev_supports_buft,
    /* .offload_op           = */ nullptr,
    /* .event_new            = */ nullptr,
    /* .event_free           = */ nullptr,
    /* .event_synchronize    = */ nullptr,
};

static std::vector<ggml_backend_dev_t> meta6_devices() {
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    GGML_ASSERT(cpu != nullptr);
    std::vector<ggml_backend_dev_t> res;
    for (int j = 0; j < META6_N_RANKS; ++j) {
        meta6_rank & r = g_meta6[j];
        r.name = "FAKEGPU" + std::to_string(j);
        r.buft = { meta6_buft_iface, &r.dev, &r };
        r.dev  = { meta6_dev_iface, ggml_backend_dev_backend_reg(cpu), &r };
        res.push_back(&r.dev);
    }
    return res;
}

// ---- device selection ------------------------------------------------------------------------------------------
// fake: the six FAKEGPU ranks above (CPU compute, separate non-host buffers)
// cuda: explicit opt-in, six distinct physical CUDA devices; every precondition below fails closed (rc 2), there is
//       no fallback to the fake ranks or to fewer devices

static constexpr int META6_RC_FATAL = 2; // setup / guard failure, no byte comparison was trusted

// "00000000:04:00.0" (nvidia-smi) and "0000:04:00.0" (cudaDeviceGetPCIBusId) -> "0000:04:00.0"
// strict: domain exactly 4 or 8 hex digits (the 8-digit form folds to the low 32 bits), bus and device exactly 2
// hex digits, function exactly 1 hex digit; any other shape is malformed and rejected ("")
static std::string meta6_norm_pci(const std::string & in) {
    std::string t;
    for (const char c : in) {
        if (!isspace((unsigned char) c)) {
            t += (char) tolower((unsigned char) c);
        }
    }
    if (t.find("-v") != std::string::npos) {
        return "";
    }
    const size_t c1 = t.find(':');
    const size_t c2 = t.find(':', c1 == std::string::npos ? 0 : c1 + 1);
    if (c1 == std::string::npos || c1 == 0 || c2 == std::string::npos || t.find(':', c2 + 1) != std::string::npos) {
        return "";
    }
    const std::string dom   = t.substr(0, c1);
    const std::string bus   = t.substr(c1 + 1, c2 - c1 - 1);
    const std::string devfn = t.substr(c2 + 1);
    const size_t dot = devfn.find('.');
    if (dot != 2) {
        return "";
    }
    const std::string dev = devfn.substr(0, 2);
    const std::string fn  = devfn.substr(3);
    if (fn.size() != 1 || bus.size() != 2 || (dom.size() != 4 && dom.size() != 8)) {
        return "";
    }
    const auto all_hex = [](const std::string & s) {
        for (const char c : s) {
            if (!isxdigit((unsigned char) c)) {
                return false;
            }
        }
        return true;
    };
    if (!all_hex(dom) || !all_hex(bus) || !all_hex(dev) || !all_hex(fn)) {
        return "";
    }
    // dom is a named backing string that outlives the call, so end (which points into it) is still valid here
    char * end = nullptr;
    const unsigned long d = strtoul(dom.c_str(), &end, 16);
    if (end == nullptr || *end != '\0') {
        return "";
    }
    char buf[32];
    snprintf(buf, sizeof(buf), "%04lx:%s:%s.%s", d, bus.c_str(), dev.c_str(), fn.c_str());
    return buf;
}

static std::vector<std::string> meta6_split(const std::string & s) {
    std::vector<std::string> res;
    size_t p = 0;
    while (true) {
        const size_t q = s.find(',', p);
        std::string item = s.substr(p, q == std::string::npos ? std::string::npos : q - p);
        item.erase(0, item.find_first_not_of(" \t"));
        item.erase(item.find_last_not_of(" \t") + 1);
        res.push_back(item);
        if (q == std::string::npos) {
            return res;
        }
        p = q + 1;
    }
}

struct meta6_setup {
    bool                            cuda = false;
    std::vector<ggml_backend_dev_t> devs;
    std::vector<std::string>        pci;   // cuda only: PCI bus id of rank j, checked against the operator's list
    std::vector<std::string>        uuid;  // cuda only: CUDA_VISIBLE_DEVICES entry j
    std::string                     error; // non-empty: setup failed closed
};

static meta6_setup meta6_select(const std::string & mode, const std::string & expect_pci) {
    meta6_setup s;
    if (mode == "fake") {
        if (!expect_pci.empty()) {
            s.error = "--meta6-expect-pci is only valid with --meta6-devices cuda";
            return s;
        }
        s.devs = meta6_devices();
        return s;
    }
    if (mode != "cuda") {
        s.error = "--meta6-devices must be fake or cuda, got '" + mode + "'";
        return s;
    }
    s.cuda = true;

    // physical selection is by UUID, made by the operator; the test only accepts exactly six distinct UUIDs
    const char * cvd = getenv("CUDA_VISIBLE_DEVICES");
    if (cvd == nullptr) {
        s.error = "cuda mode needs CUDA_VISIBLE_DEVICES = six GPU-<uuid> entries";
        return s;
    }
    s.uuid = meta6_split(cvd);
    std::set<std::string> uuids(s.uuid.begin(), s.uuid.end());
    bool uuid_ok = s.uuid.size() == META6_N_RANKS && uuids.size() == META6_N_RANKS;
    for (const auto & u : s.uuid) {
        uuid_ok = uuid_ok && u.rfind("GPU-", 0) == 0 && u.size() > 4;
    }
    if (!uuid_ok) {
        s.error = std::string("CUDA_VISIBLE_DEVICES must hold exactly six distinct GPU-<uuid> entries, got '") + cvd + "'";
        return s;
    }

    const std::vector<std::string> want_raw = expect_pci.empty() ? std::vector<std::string>() : meta6_split(expect_pci);
    std::vector<std::string> want;
    for (const auto & p : want_raw) {
        want.push_back(meta6_norm_pci(p));
    }
    std::set<std::string> want_set(want.begin(), want.end());
    if (want.size() != META6_N_RANKS || want_set.size() != META6_N_RANKS || want_set.count("") != 0) {
        s.error = "cuda mode needs --meta6-expect-pci with six distinct PCI bus ids in CUDA_VISIBLE_DEVICES order, got '" + expect_pci + "'";
        return s;
    }

    if (getenv("GGML_CUDA_DEVICES") != nullptr) {
        s.error = "GGML_CUDA_DEVICES is set: virtual CUDA devices are not distinct physical devices";
        return s;
    }

    ggml_backend_reg_t reg = ggml_backend_reg_by_name("CUDA");
    if (reg == nullptr) {
        s.error = "no CUDA backend registry in this build";
        return s;
    }
    const size_t n_dev = ggml_backend_reg_dev_count(reg);
    if (n_dev != META6_N_RANKS) {
        s.error = "CUDA registry exposes " + std::to_string(n_dev) + " devices, need exactly " + std::to_string(META6_N_RANKS);
        return s;
    }
    std::set<std::string> seen;
    for (int j = 0; j < META6_N_RANKS; ++j) {
        ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, j);
        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(dev, &props);
        const std::string name = ggml_backend_dev_name(dev);
        const std::string pci  = props.device_id ? meta6_norm_pci(props.device_id) : "";
        if (name != "CUDA" + std::to_string(j) || props.type != GGML_BACKEND_DEVICE_TYPE_GPU || pci.empty() || !seen.insert(pci).second) {
            s.error = "CUDA device " + std::to_string(j) + " (" + name + ", pci '" + (props.device_id ? props.device_id : "null") +
                "') is not a distinct physical GPU device";
            return s;
        }
        if (pci != want[j]) {
            s.error = "rank " + std::to_string(j) + ": " + name + " is at pci " + pci + ", expected " + want[j];
            return s;
        }
        s.devs.push_back(dev);
        s.pci.push_back(pci);
    }
    return s;
}

// META6_SELFTEST=pci: pure-string table for meta6_norm_pci, runs without any device. A parser regression must
// change the exit code: any mismatch (or META6_PCI_INVERT, which forces one) fails closed with S98.
static int meta6_selftest_pci(const std::string & reader) {
    struct Case { const char * in; const char * want; };
    static const Case cases[] = {
        // 4- and 8-digit domains are both accepted; the 8-digit form folds to the low 32 bits
        { "0000:04:00.0",      "0000:04:00.0" },
        { "00000000:04:00.0",  "0000:04:00.0" },
        { "00000001:84:01.2",  "0001:84:01.2" },
        { "0000FFFF:09:00.5",  "00ff:09:00.5" },
        { " 0000:04:00.A ",    "0000:04:00.a" },
        // malformed shapes are rejected
        { "",                  "" },
        { ":04:00.0",          "" },
        { "0000:04:00",        "" },
        { "0000:04:0.0",       "" },
        { "0000:04:00.00",     "" },
        { "00:04:00.0",        "" },
        { "00001:04:00.0",     "" },
        { "000000000:04:00.0", "" },
        { "000g:04:00.0",      "" },
        { "0000:4:00.0",       "" },
        { "0000::00.0",        "" },
        { "0000:04:00.0:9",    "" },
        { "0000:zz:00.0",      "" },
        { "0000:04:00.x",      "" },
        { "0000:04:00.0-v1",   "" },
    };
    const bool invert = getenv("META6_PCI_INVERT") != nullptr;
    int n_bad = 0;
    for (size_t i = 0; i < std::size(cases); ++i) {
        const std::string got = meta6_norm_pci(cases[i].in);
        bool ok = got == cases[i].want;
        if (invert && i == 0) {
            ok = !ok;
        }
        n_bad += !ok;
        LOG("meta6[%s] pci-selftest %02zu: '%s' -> '%s' (want '%s') %s\n", reader.c_str(), i + 1, cases[i].in,
            got.c_str(), cases[i].want, ok ? "OK" : "MISMATCH");
    }
    if (n_bad != 0) {
        LOG("meta6[%s] FATAL S98: pci selftest: %d of %zu cases mismatched\n", reader.c_str(), n_bad, std::size(cases));
        return META6_RC_FATAL;
    }
    LOG("meta6[%s] RESULT: pci selftest, %zu cases, 0 failed: all checks passed\n", reader.c_str(), std::size(cases));
    return 0;
}

// ---- synchronized per-child readback --------------------------------------------------------------------------
// every byte comes from ggml_backend_tensor_get on the CHILD tensor (its own buffer's get_tensor: memcpy for the fake
// ranks, cudaMemcpyAsync D2H + stream sync for CUDA), after llama_synchronize; child->data is never dereferenced

struct meta6_layer {
    uint32_t il;
    bool     is_k;
    const ggml_tensor * q[META6_N_RANKS];
    const ggml_tensor * h[META6_N_RANKS];
};

// whole child tensors of one moment: snap[layer][rank]
struct meta6_child_bytes {
    std::vector<uint8_t> q;
    std::vector<uint8_t> h;
};
using meta6_snap = std::vector<std::vector<meta6_child_bytes>>;

static std::vector<uint8_t> meta6_get(const ggml_tensor * c) {
    std::vector<uint8_t> res(ggml_nbytes(c));
    ggml_backend_tensor_get(c, res.data(), 0, res.size());
    return res;
}

static meta6_snap meta6_snapshot(llama_context * lctx, const std::vector<meta6_layer> & layers) {
    llama_synchronize(lctx);
    meta6_snap s(layers.size(), std::vector<meta6_child_bytes>(META6_N_RANKS));
    for (size_t li = 0; li < layers.size(); ++li) {
        for (int j = 0; j < META6_N_RANKS; ++j) {
            s[li][j].q = meta6_get(layers[li].q[j]);
            if (layers[li].h[j]) {
                s[li][j].h = meta6_get(layers[li].h[j]);
            }
        }
    }
    return s;
}

// one stored row of one rank: q4_0 bytes and f16 shadow bytes (empty when there is no shadow).
// Fail closed: returns false, leaving r untouched, when the cell is outside the child's own height (ne[1])
// or when the row slice would read past the snapshot extent (the bytes actually read from the child).
struct meta6_row {
    std::vector<uint8_t> q;
    std::vector<uint8_t> h;
};

static bool meta6_row_of(const meta6_snap & s, const std::vector<meta6_layer> & layers, size_t li, int j, uint32_t cell, meta6_row & r) {
    const ggml_tensor * q = layers[li].q[j];
    if (!q || cell >= (uint32_t) q->ne[1]) {
        return false;
    }
    const size_t qb = ggml_row_size(q->type, q->ne[0]);
    if ((size_t) cell*q->nb[1] + qb > s[li][j].q.size()) {
        return false;
    }
    const uint8_t * pq = s[li][j].q.data() + (size_t) cell*q->nb[1];
    r.q.assign(pq, pq + qb);
    if (const ggml_tensor * h = layers[li].h[j]) {
        if (cell >= (uint32_t) h->ne[1]) {
            return false;
        }
        const size_t hb = ggml_row_size(h->type, h->ne[0]);
        if ((size_t) cell*h->nb[1] + hb > s[li][j].h.size()) {
            return false;
        }
        const uint8_t * ph = s[li][j].h.data() + (size_t) cell*h->nb[1];
        r.h.assign(ph, ph + hb);
    }
    return true;
}

// shadow row == CPU reference dequant of the q4 row; *max_ulp gets the largest f16 bit distance seen
static bool meta6_shadow_ok(const meta6_row & r, int64_t ne0, int * max_ulp) {
    std::vector<ggml_fp16_t> d(ne0);
    ggml_kv_deq_row_q4_0(r.q.data(), d.data(), ne0);
    if (r.h.size() != d.size()*sizeof(ggml_fp16_t)) {
        return false;
    }
    const ggml_fp16_t * h = (const ggml_fp16_t *) r.h.data();
    bool ok = true;
    for (int64_t i = 0; i < ne0; ++i) {
        if (d[i] != h[i]) {
            ok = false;
            if (max_ulp) {
                *max_ulp = std::max(*max_ulp, std::abs((int) d[i] - (int) h[i]));
            }
        }
    }
    return ok;
}

static bool meta6_nonzero(const std::vector<uint8_t> & v) {
    return std::any_of(v.begin(), v.end(), [](uint8_t x) { return x != 0; });
}

static int test_kv_f16_shadow_meta6(const size_t seed, const float stdev, const std::string & reader,
        const std::string & dev_mode, const std::string & expect_pci) {
    // check ids are stable: the runner compares the exact set of failed ids and the exact number of checks
    int n_fail = 0;
    int n_check = 0;
    auto check = [&](const char * id, bool ok, const std::string & what) {
        LOG("meta6[%s] %s: %-92s %s\n", reader.c_str(), id, what.c_str(), ok ? "OK" : "FAIL");
        n_fail += !ok;
        n_check++;
        return ok;
    };
    auto fatal = [&](const char * id, const std::string & why) {
        LOG("meta6[%s] FATAL %s: %s (%d checks before, %d failed)\n", reader.c_str(), id, why.c_str(), n_check, n_fail);
        return META6_RC_FATAL;
    };
    const std::string kRowOob = "snapshot row out of bounds (child height or snapshot extent), refusing to compare bytes";

    if (reader != "host" && reader != "device" && reader != "file") {
        return fatal("S00", "reader must be host, device or file, got '" + reader + "'");
    }
    // test-only guard self checks: the guard must fire, a selftest run can never pass
    const char * selftest_env = getenv("META6_SELFTEST");
    const std::string selftest = selftest_env ? selftest_env : "";
    if (!selftest.empty() && selftest != "setup" && selftest != "placement" && selftest != "pci") {
        return fatal("S00", "META6_SELFTEST must be setup, placement or pci, got '" + selftest + "'");
    }
    // pure-string parser self check, no devices needed: every case must match, a mismatch fails closed (S98)
    if (selftest == "pci") {
        return meta6_selftest_pci(reader);
    }

    const meta6_setup sel = meta6_select(dev_mode, expect_pci);
    if (!sel.error.empty()) {
        return fatal("S01", "device selection failed closed: " + sel.error);
    }
    LOG("meta6[%s] info: seed %zu, devices %s, selftest '%s'\n", reader.c_str(), seed, dev_mode.c_str(), selftest.c_str());
    for (int j = 0; j < META6_N_RANKS; ++j) {
        LOG("meta6[%s] info: rank %d -> %s%s%s%s%s\n", reader.c_str(), j, ggml_backend_dev_name(sel.devs[j]),
            sel.cuda ? " pci " : "", sel.cuda ? sel.pci[j].c_str() : "", sel.cuda ? " uuid " : "", sel.cuda ? sel.uuid[j].c_str() : "");
    }

    // six KV heads of 64 (two q4_0 blocks each), one head per rank on an equal split
    g_fixture_n_embd = 384;
    g_fixture_n_head = 6;
    g_fixture_n_ff   = 1536;

    const llm_arch arch = LLM_ARCH_QWEN4EXP;
    gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, /*moe =*/ true);
    llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, sel.devs, LLAMA_SPLIT_MODE_TENSOR);
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx           = 0;
    ctx_params.n_threads       = 2;
    ctx_params.n_threads_batch = 2;
    ctx_params.n_ubatch        = 64;
    ctx_params.n_seq_max       = 3;
    ctx_params.kv_unified      = true;
    ctx_params.type_k          = GGML_TYPE_Q4_0;
    ctx_params.type_v          = GGML_TYPE_Q4_0;
    ctx_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;

    llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
    if (!lctx) {
        return fatal("S02", "failed to create llama context");
    }
    llama_memory_t mem = llama_get_memory(lctx.get());
    auto * hyb = dynamic_cast<llama_memory_hybrid *>(mem);
    if (!hyb) {
        return fatal("S02", "qwen4exp memory is not hybrid");
    }
    llama_kv_cache * kv = hyb->get_mem_attn();

    // the real tensor-split layout: every cache tensor is a Meta tensor with six children, child j on device j
    std::vector<meta6_layer> layers;
    bool has_shadow = true;
    bool all_meta = true, layout_ok = true, map_ok = true;
    for (const uint32_t il : kv->get_layer_ids()) {
        for (bool is_k : { true, false }) {
            meta6_layer l = { il, is_k, {}, {} };
            const ggml_tensor * q = kv->get_kv_storage(il, is_k, false);
            const ggml_tensor * h = kv->get_kv_storage(il, is_k, true);
            has_shadow = has_shadow && h != nullptr;
            const std::string tag = "layer " + std::to_string(il) + (is_k ? " K" : " V");
            if (ggml_backend_meta_test_n_children(q) != META6_N_RANKS || (h && ggml_backend_meta_test_n_children(h) != META6_N_RANKS)) {
                LOG("meta6[%s] info: %s: not a six-child Meta tensor (q %zu, h %zu)\n", reader.c_str(), tag.c_str(),
                    ggml_backend_meta_test_n_children(q), h ? ggml_backend_meta_test_n_children(h) : (size_t) 0);
                all_meta = false;
                continue;
            }
            int64_t ne0 = 0;
            std::string slices;
            for (int j = 0; j < META6_N_RANKS; ++j) {
                l.q[j] = ggml_backend_meta_test_child(q, j);
                l.h[j] = h ? ggml_backend_meta_test_child(h, j) : nullptr;
                if (!l.q[j] || (h && !l.h[j])) {
                    all_meta = false;
                    continue;
                }
                ne0 += l.q[j]->ne[0];
                layout_ok = layout_ok && l.q[j]->type == GGML_TYPE_Q4_0 && l.q[j]->ne[0] == 64 &&
                    l.q[j]->ne[0] % ggml_blck_size(GGML_TYPE_Q4_0) == 0 && l.q[j]->ne[1] == q->ne[1] &&
                    (!l.h[j] || (l.h[j]->type == GGML_TYPE_F16 && l.h[j]->ne[0] == l.q[j]->ne[0] && l.h[j]->ne[1] == q->ne[1]));
                // physical mapping: the child lives in a non-host buffer of rank j's own buffer type and device
                for (const ggml_tensor * c : { l.q[j], l.h[j] }) {
                    if (!c) {
                        continue;
                    }
                    ggml_backend_buffer_type_t buft = c->buffer ? ggml_backend_buffer_get_type(c->buffer) : nullptr;
                    map_ok = map_ok && buft != nullptr && c->view_src == nullptr &&
                        buft == ggml_backend_dev_buffer_type(sel.devs[j]) &&
                        ggml_backend_buft_get_device(buft) == sel.devs[j] &&
                        !ggml_backend_buffer_is_host(c->buffer) && !ggml_backend_buft_is_host(buft);
                }
                ggml_backend_buffer_type_t qb = l.q[j]->buffer ? ggml_backend_buffer_get_type(l.q[j]->buffer) : nullptr;
                slices += " " + std::string(qb ? ggml_backend_buft_name(qb) : "?") + ":" + std::to_string(l.q[j]->ne[0]) +
                    (sel.cuda ? "@" + sel.pci[j] : "");
            }
            layout_ok = layout_ok && ne0 == q->ne[0];
            LOG("meta6[%s] info: %s: sum %" PRId64 " of %" PRId64 " [%s ]\n", reader.c_str(), tag.c_str(), ne0, q->ne[0], slices.c_str());
            layers.push_back(l);
        }
    }
    // test-only break hooks: corrupt one child after layout discovery so a guard must catch it; the run must fail
    // closed, never compare bytes on a broken child ("layout" -> C02, "row"/"row-h" -> S03)
    if (const char * brk_env = getenv("META6_BREAK")) {
        const std::string brk(brk_env);
        if (brk != "layout" && brk != "row" && brk != "row-h") {
            return fatal("S00", "META6_BREAK must be layout, row or row-h, got '" + brk + "'");
        }
        if (layers.empty()) {
            return fatal("S00", "META6_BREAK needs a discovered attention layer");
        }
        if (brk == "layout") {
            const_cast<ggml_tensor *>(layers[0].q[3])->ne[1] = 1;   // child shorter than the parent: the layout check must catch it
        } else if (brk == "row") {
            const_cast<ggml_tensor *>(layers[0].q[3])->nb[1] *= 2;  // padded stride: the q row-slice bounds must catch it
        } else {
            if (layers[0].h[3] == nullptr) {
                return fatal("S00", "META6_BREAK=row-h needs the f16 shadow enabled");
            }
            const_cast<ggml_tensor *>(layers[0].h[3])->nb[1] *= 2;  // padded stride: the h row-slice bounds must catch it
        }
        LOG("meta6[%s] info: META6_BREAK=%s applied to layer 0 %s child 3\n", reader.c_str(), brk.c_str(), layers[0].is_k ? "K" : "V");
    }
    if (!check("C01", all_meta && !layers.empty(), "every K/V cache tensor (and shadow) is a Meta tensor with 6 children")) {
        return fatal("C01", "not a six-rank Meta cache");
    }
    if (!check("C02", layout_ok, "every child: one q4-aligned 64-wide head, children sum to the parent width")) {
        return fatal("C02", "invalid child layout, refusing to snapshot or compare bytes");
    }
    if (!check("C03", map_ok, std::string("every child on its own rank's non-host buffer type and device") +
            (sel.cuda ? " (CUDA0..5, PCI ids as expected)" : " (FAKEGPU0..5)"))) {
        return fatal("C03", "child placement does not match the selected devices, refusing to compare bytes");
    }
    check("C04", !layers.empty(), "kv cache has attention layers (" + std::to_string(layers.size()) + " K/V tensors)");
    check("C05", has_shadow, "f16 shadow present (K16/V16 tensors exist on every attention layer)");

    const uint32_t n_cells = kv->get_cells(0).size();

    // whole-cache shadow consistency of every rank, -1 if there is no shadow, -2 if a row slice was out of bounds
    auto stale_cells = [&](int * max_ulp) -> int64_t {
        if (!has_shadow) {
            return -1;
        }
        const meta6_snap s = meta6_snapshot(lctx.get(), layers);
        int64_t n_bad = 0;
        for (size_t li = 0; li < layers.size(); ++li) {
            for (int j = 0; j < META6_N_RANKS; ++j) {
                for (uint32_t c = 0; c < n_cells; ++c) {
                    meta6_row r;
                    if (!meta6_row_of(s, layers, li, j, c, r)) {
                        return -2;
                    }
                    n_bad += !meta6_shadow_ok(r, layers[li].q[j]->ne[0], max_ulp);
                }
            }
        }
        return n_bad;
    };

    const uint32_t n_a  = 16;
    const uint32_t n_bl = 12;
    const std::vector<llama_token> a  = get_tokens(n_a,  n_vocab, seed);
    const std::vector<llama_token> b  = get_tokens(n_bl, n_vocab, seed + 1);
    const std::vector<llama_token> c2 = get_tokens(n_bl, n_vocab, seed + 2);
    const llama_token t_next = a[3];

    std::vector<float> logits_ref;
    {
        llama_memory_clear(mem, true);
        decode_range(lctx.get(), a.data(), n_a, 0, 0, false);
        decode_range(lctx.get(), &t_next, 1, n_a, 0, true);
        const float * l = llama_get_logits_ith(lctx.get(), 0);
        logits_ref.assign(l, l + n_vocab);
    }

    // the saved sequence: rows of every rank keyed by position
    llama_memory_clear(mem, true);
    decode_range(lctx.get(), a.data(), n_a, 0, 0, false);
    const llama_kv_cells & cells = kv->get_cells(0);
    std::vector<uint32_t> src_idx(n_a, UINT32_MAX);
    for (uint32_t c = 0; c < n_cells; ++c) {
        if (!cells.is_empty(c) && cells.seq_has(c, 0)) {
            src_idx[cells.pos_get(c)] = c;
        }
    }
    bool src_ok = true;
    for (uint32_t p = 0; p < n_a; ++p) {
        src_ok = src_ok && src_idx[p] != UINT32_MAX;
    }
    if (!check("C06", src_ok, "saved sequence occupies " + std::to_string(n_a) + " cells (first " + std::to_string(src_idx[0]) + ")")) {
        return fatal("C06", "saved sequence not found in the cache");
    }

    // saved[l][j][p]
    std::vector<std::vector<std::vector<meta6_row>>> saved(layers.size(), std::vector<std::vector<meta6_row>>(META6_N_RANKS));
    {
        const meta6_snap s = meta6_snapshot(lctx.get(), layers);
        for (size_t li = 0; li < layers.size(); ++li) {
            for (int j = 0; j < META6_N_RANKS; ++j) {
                for (uint32_t p = 0; p < n_a; ++p) {
                    meta6_row r;
                    if (!meta6_row_of(s, layers, li, j, src_idx[p], r)) {
                        return fatal("S03", kRowOob);
                    }
                    saved[li][j].push_back(std::move(r));
                }
            }
        }
    }
    // nonzero K, V and shadow on every rank, counted per rank and per K/V
    {
        size_t nz_tot = 0, nz_ok = 0;
        std::string per;
        for (int j = 0; j < META6_N_RANKS; ++j) {
            size_t nk = 0, nv = 0, nh = 0, rows = 0;
            for (size_t li = 0; li < layers.size(); ++li) {
                for (uint32_t p = 0; p < n_a; ++p) {
                    const meta6_row & r = saved[li][j][p];
                    const bool q_nz = meta6_nonzero(r.q);
                    const bool h_nz = !has_shadow || meta6_nonzero(r.h);
                    (layers[li].is_k ? nk : nv) += q_nz;
                    nh += has_shadow && meta6_nonzero(r.h);
                    nz_ok += q_nz && h_nz;
                    nz_tot++;
                    rows++;
                }
            }
            per += " r" + std::to_string(j) + "(K " + std::to_string(nk) + " V " + std::to_string(nv) + " h " + std::to_string(nh) + "/" + std::to_string(rows) + ")";
        }
        check("C07", nz_ok == nz_tot, "every saved row of every rank: q4 K, q4 V and shadow nonzero (" + std::to_string(nz_ok) + "/" +
            std::to_string(nz_tot) + "):" + per);
    }
    // distinct heads: every saved position, every pair of ranks, K and V
    {
        size_t n_pairs = 0, n_diff = 0;
        for (size_t li = 0; li < layers.size(); ++li) {
            for (uint32_t p = 0; p < n_a; ++p) {
                for (int j = 0; j < META6_N_RANKS; ++j) {
                    for (int j2 = 0; j2 < j; ++j2) {
                        n_diff += saved[li][j][p].q != saved[li][j2][p].q;
                        n_pairs++;
                    }
                }
            }
        }
        check("C08", n_diff == n_pairs, "q4 rows differ between every pair of ranks at every saved position (" + std::to_string(n_diff) + "/" +
            std::to_string(n_pairs) + ")");
    }
    if (has_shadow) {
        int ulp = 0;
        const int64_t st = stale_cells(&ulp);
        if (st < -1) {
            return fatal("S03", kRowOob);
        }
        check("C09", st == 0, "every rank: shadow == dequant(q4) in every cell after plain decodes (" + std::to_string(st) +
            " stale, max f16 bit distance " + std::to_string(ulp) + ")");
    }

    // save through the selected writer
    std::vector<uint8_t> blob;
    const std::string path = (std::filesystem::temp_directory_path() / ("meta6-" + std::to_string(getpid()) + ".seq")).string();
    const llama_state_seq_flags flags = reader == "device" ? (llama_state_seq_flags) LLAMA_STATE_SEQ_FLAGS_ON_DEVICE : 0;
    if (reader == "file") {
        const size_t n_saved = llama_state_seq_save_file(lctx.get(), path.c_str(), 0, a.data(), n_a);
        check("C10", n_saved > 0, "file writer saved " + std::to_string(n_saved) + " bytes");
    } else {
        blob.resize(llama_state_seq_get_size_ext(lctx.get(), 0, flags));
        const size_t n_saved = blob.empty() ? 0 : llama_state_seq_get_data_ext(lctx.get(), blob.data(), blob.size(), 0, flags);
        check("C10", n_saved == blob.size() && n_saved > 0, reader + " writer saved " + std::to_string(n_saved) + " bytes");
    }

    // fragmented destination: seq 1 (kept, live) and seq 2 (removed) alternate cell by cell
    // META6_SELFTEST=setup|placement skips seq 2; "setup" must stop at C11, "placement" bypasses C11 and must stop at C15
    const bool no_fragment = !selftest.empty();
    llama_memory_clear(mem, true);
    for (uint32_t i = 0; i < n_bl; ++i) {
        decode_range(lctx.get(), &b[i],  1, i, 1, false);
        if (!no_fragment) {
            decode_range(lctx.get(), &c2[i], 1, i, 2, false);
        }
    }
    bool frag_ok = true;
    for (uint32_t i = 0; i < n_bl; ++i) {
        frag_ok = frag_ok && cells.seq_has(2*i, 1) && cells.seq_has(2*i + 1, 2);
    }
    if (!check("C11", frag_ok, "setup: seq 1 in even cells, seq 2 in odd cells 0.." + std::to_string(2*n_bl - 1)) && selftest != "placement") {
        std::filesystem::remove(path);
        return fatal("C11", "fragmented destination was not built, scenario not reached");
    }
    llama_memory_seq_rm(mem, 2, -1, -1);
    if (has_shadow) {
        const int64_t st = stale_cells(nullptr);
        if (st < -1) {
            return fatal("S03", kRowOob);
        }
        check("C12", st == 0, "every rank: shadow consistent before the restore (" + std::to_string(st) + " stale)");
    }

    std::vector<uint32_t> blocker;
    for (uint32_t c = 0; c < n_cells; ++c) {
        if (!cells.is_empty(c) && cells.seq_has(c, 1)) {
            blocker.push_back(c);
        }
    }
    const meta6_snap pre = meta6_snapshot(lctx.get(), layers);

    for (auto & r : g_meta6) {
        r.n_set = r.n_get = 0;
    }
    size_t n_read = 0;
    if (reader == "file") {
        std::vector<llama_token> toks(n_a);
        size_t n_tok = 0;
        n_read = llama_state_seq_load_file(lctx.get(), path.c_str(), 0, toks.data(), toks.size(), &n_tok);
        check("C13", n_read > 0 && n_tok == n_a && toks == a, "file reader restored (" + std::to_string(n_read) + " bytes, " + std::to_string(n_tok) + " tokens)");
        std::filesystem::remove(path);
    } else {
        n_read = llama_state_seq_set_data_ext(lctx.get(), blob.data(), blob.size(), 0, flags);
        check("C13", n_read == blob.size(), reader + " reader restored " + std::to_string(n_read) + " of " + std::to_string(blob.size()) + " bytes");
    }
    if (!sel.cuda) {
        // fake ranks only: their buffers count the bytes set; CUDA evidence is the per-rank byte change checked below
        std::string w;
        bool all = true;
        for (int j = 0; j < META6_N_RANKS; ++j) {
            w += " " + std::to_string(g_meta6[j].n_set);
            all = all && g_meta6[j].n_set > 0;
        }
        check("C14", all, "every fake rank buffer was written during the restore, bytes per rank:" + w);
    }

    // placement: position p of seq 0 is in dst_idx[p]
    std::vector<uint32_t> dst_idx(n_a, UINT32_MAX);
    for (uint32_t c = 0; c < n_cells; ++c) {
        if (!cells.is_empty(c) && cells.seq_has(c, 0)) {
            const llama_pos p = cells.pos_get(c);
            if (p >= 0 && (uint32_t) p < n_a) {
                dst_idx[p] = c;
            }
        }
    }
    std::string placed;
    bool all_found = true, moved = true, reused = true;
    uint32_t n_runs = 0;
    for (uint32_t p = 0; p < n_a; ++p) {
        placed += " " + std::to_string(dst_idx[p]);
        all_found = all_found && dst_idx[p] != UINT32_MAX;
        if (!all_found) {
            break;
        }
        moved  = moved && dst_idx[p] != src_idx[p];
        n_runs += p == 0 || dst_idx[p] != dst_idx[p - 1] + 1;
        // every rank's previous bytes at the destination differ from what is restored there
        for (size_t li = 0; li < layers.size(); ++li) {
            for (int j = 0; j < META6_N_RANKS; ++j) {
                meta6_row r;
                if (!meta6_row_of(pre, layers, li, j, dst_idx[p], r)) {
                    return fatal("S03", kRowOob);
                }
                reused = reused && r.q != saved[li][j][p].q;
            }
        }
    }
    bool reused_any = false;
    for (uint32_t p = 0; all_found && p < n_a; ++p) {
        reused_any = reused_any || (dst_idx[p] < 2*n_bl && dst_idx[p] % 2 == 1);
    }
    const bool placement = all_found && moved && n_runs >= 2 && reused && reused_any;
    if (!check("C15", placement, "placement: moved, fragmented (" + std::to_string(n_runs) + " runs), into stale cells of seq 2, "
            "previous bytes differ on every rank; cells:" + placed)) {
        return fatal("C15", "placement scenario not reached, byte checks not run");
    }

    // after the reader committed, before the next graph
    {
        const meta6_snap s = meta6_snapshot(lctx.get(), layers);
        size_t n_q_ok = 0, n_q_tot = 0, n_h_pend = 0;
        for (size_t li = 0; li < layers.size(); ++li) {
            for (int j = 0; j < META6_N_RANKS; ++j) {
                for (uint32_t p = 0; p < n_a; ++p) {
                    meta6_row r;
                    if (!meta6_row_of(s, layers, li, j, dst_idx[p], r)) {
                        return fatal("S03", kRowOob);
                    }
                    n_q_ok += r.q == saved[li][j][p].q;
                    n_q_tot++;
                    n_h_pend += has_shadow && !meta6_shadow_ok(r, layers[li].q[j]->ne[0], nullptr);
                }
            }
        }
        check("C16", n_q_ok == n_q_tot, "after commit: q4 bytes of every rank at the moved cells == saved (" + std::to_string(n_q_ok) + "/" + std::to_string(n_q_tot) + " rows)");
        if (has_shadow) {
            check("C17", n_h_pend == n_q_tot, "after commit: shadow rebuild deferred, every moved row still stale (" + std::to_string(n_h_pend) + "/" + std::to_string(n_q_tot) + ")");
        }
    }

    decode_range(lctx.get(), &t_next, 1, n_a, 0, true);
    const float * lg = llama_get_logits_ith(lctx.get(), 0);
    const double err = nmse(logits_ref, std::vector<float>(lg, lg + n_vocab));
    {
        char buf[64];
        snprintf(buf, sizeof(buf), "%.2e", err);
        check("C18", err < 1e-4, std::string("logits after restore vs reference, nmse ") + buf + (sel.cuda ? "" : " (CPU flash attention does not read the shadow)"));
    }

    // after the next decode: per rank, per layer, K and V, at every moved cell
    const meta6_snap post = meta6_snapshot(lctx.get(), layers);
    size_t n_post_q = 0, n_post_h = 0, n_post_deq = 0, n_rows = 0;
    int ulp = 0;
    std::vector<size_t> bad_rank(META6_N_RANKS, 0);
    for (size_t li = 0; li < layers.size(); ++li) {
        for (int j = 0; j < META6_N_RANKS; ++j) {
            for (uint32_t p = 0; p < n_a; ++p) {
                meta6_row r;
                if (!meta6_row_of(post, layers, li, j, dst_idx[p], r)) {
                    return fatal("S03", kRowOob);
                }
                const bool q_ok   = r.q == saved[li][j][p].q;
                const bool h_ok   = has_shadow && r.h == saved[li][j][p].h;
                const bool deq_ok = has_shadow && meta6_shadow_ok(r, layers[li].q[j]->ne[0], &ulp);
                n_post_q   += q_ok;
                n_post_h   += h_ok;
                n_post_deq += deq_ok;
                bad_rank[j] += !q_ok || !h_ok || !deq_ok;
                n_rows++;
            }
        }
    }
    std::string per_rank;
    for (int j = 0; j < META6_N_RANKS; ++j) {
        per_rank += " " + std::to_string(bad_rank[j]);
    }
    check("C19", n_post_q == n_rows, "after decode: q4 bytes at moved cells == saved (" + std::to_string(n_post_q) + "/" + std::to_string(n_rows) + ")");
    if (has_shadow) {
        check("C20", n_post_h == n_rows, "after decode: shadow bytes at moved cells == shadow saved at the source (" + std::to_string(n_post_h) + "/" + std::to_string(n_rows) + ")");
        check("C21", n_post_deq == n_rows, "after decode: shadow == dequant(q4) at moved cells (" + std::to_string(n_post_deq) + "/" + std::to_string(n_rows) +
            "), bad rows per rank:" + per_rank + ", max f16 bit distance " + std::to_string(ulp));
    }

    size_t n_blk_ok = 0, n_blk = 0;
    for (size_t li = 0; li < layers.size(); ++li) {
        for (int j = 0; j < META6_N_RANKS; ++j) {
            for (const uint32_t c : blocker) {
                meta6_row a0, a1;
                if (!meta6_row_of(pre, layers, li, j, c, a0) || !meta6_row_of(post, layers, li, j, c, a1)) {
                    return fatal("S03", kRowOob);
                }
                n_blk_ok += a0.q == a1.q && a0.h == a1.h;
                n_blk++;
            }
        }
    }
    check("C22", !blocker.empty() && n_blk_ok == n_blk, "live blocker seq 1 untouched, q4 and shadow, every rank (" + std::to_string(n_blk_ok) + "/" + std::to_string(n_blk) + " rows in " + std::to_string(blocker.size()) + " cells)");
    if (has_shadow) {
        int ulp2 = 0;
        const int64_t stale = stale_cells(&ulp2);
        if (stale < -1) {
            return fatal("S03", kRowOob);
        }
        check("C23", stale == 0, "after decode: every rank, every cell: shadow == dequant(q4) (" + std::to_string(stale) + " stale, max f16 bit distance " + std::to_string(ulp2) + ")");
    }

    if (!selftest.empty()) {
        return fatal("S99", "selftest '" + selftest + "' reached the end: its guard did not fire");
    }
    LOG("meta6[%s] RESULT: devices %s, seed %zu, %d checks, %d failed: %s\n", reader.c_str(), dev_mode.c_str(), seed, n_check, n_fail,
        n_fail == 0 ? "all checks passed" : "FAILED");
    return n_fail == 0 ? 0 : 1;
}
#endif // GGML_META_TEST_HOOKS



// LLAMA4 reads the per-layer RoPE pattern from the GGUF: all-RoPE layouts (BOOL array as written by the converter,
// scalar UINT32 as written by llama-model-saver) must differ from the default "every 4th layer is NoPE", and the two encodings must agree
static int test_llama4_rope_pattern(const size_t seed, const float stdev, const int verbosity) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } log_old;

        int verbosity;

        user_data_t(int verbosity) : verbosity(verbosity) {
            llama_log_get(&log_old.callback, &log_old.user_data);
        }
    };
    user_data_t ud(verbosity);

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        int verbosity = common_log_get_verbosity(level);
        if (verbosity <= ud->verbosity) {
            ud->log_old.callback(level, text, ud->log_old.user_data);
        }
    }, &ud);

    const std::vector<llama_token> tokens = get_tokens(16, 128, seed);
    const std::string key = llama_arch_kv_name(LLM_ARCH_LLAMA4, LLM_KV_ATTENTION_ROPE_PATTERN);

    auto run = [&](const char * name, const std::function<void(gguf_context *)> & set_pattern) {
        gguf_context_ptr gguf_ctx = get_gguf_ctx(LLM_ARCH_LLAMA4, true);
        gguf_remove_key(gguf_ctx.get(), key.c_str());
        set_pattern(gguf_ctx.get());
        auto mc = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, stdev, {});
        std::vector<float> logits = get_logits(mc.first.get(), mc.second.get(), tokens);
        LOG_INF("%s: %s\n", __func__, name);
        return logits;
    };

    const uint8_t all_rope[4] = {1, 1, 1, 1};
    const std::vector<float> l_default = run("default", [](gguf_context *) {});
    const std::vector<float> l_bool    = run("BOOL array 1,1,1,1", [&](gguf_context * g) {
        gguf_set_arr_data(g, key.c_str(), GGUF_TYPE_BOOL, all_rope, 4);
    });
    const std::vector<float> l_u32     = run("UINT32 scalar 1", [&](gguf_context * g) {
        gguf_set_val_u32(g, key.c_str(), 1);
    });
    const std::vector<float> l_mixed   = run("UINT32 array 1,0,1,1", [&](gguf_context * g) {
        const uint32_t v[4] = {1, 0, 1, 1};
        gguf_set_arr_data(g, key.c_str(), GGUF_TYPE_UINT32, v, 4);
    });

    const double nmse_enc     = nmse(l_bool, l_u32);
    const double nmse_default = nmse(l_default, l_bool);
    const double nmse_mixed   = nmse(l_mixed, l_bool);
    LOG("llama4 rope_pattern: nmse(BOOL, scalar) = %.2e, nmse(default, all-RoPE) = %.2e, nmse(1,0,1,1, all-RoPE) = %.2e\n",
        nmse_enc, nmse_default, nmse_mixed);

    size_t n_failed = 0;
    if (!(nmse_enc < 1e-10)) {
        LOG("FAIL: BOOL array and scalar UINT32 all-RoPE patterns disagree\n");
        n_failed++;
    }
    if (!(nmse_default > 1e-6)) {
        LOG("FAIL: all-RoPE pattern behaves like the default pattern (rope_pattern ignored?)\n");
        n_failed++;
    }
    if (!(nmse_mixed > 1e-6)) {
        LOG("FAIL: pattern 1,0,1,1 behaves like all-RoPE\n");
        n_failed++;
    }
    LOG(n_failed == 0 ? "Summary: llama4 rope_pattern test passed\n" : "Summary: llama4 rope_pattern test failed\n");

    llama_log_set(ud.log_old.callback, ud.log_old.user_data);
    return n_failed == 0 ? 0 : 1;
}

static bool add_rpc_devices(const std::string & endpoints) {
    ggml_backend_reg_t rpc_reg = ggml_backend_reg_by_name("RPC");
    if (rpc_reg == nullptr) {
        LOG_ERR("%s: RPC backend not available\n", __func__);
        return false;
    }
    typedef ggml_backend_reg_t (*add_server_t)(const char * endpoint);
    auto add_server = (add_server_t) ggml_backend_reg_get_proc_address(rpc_reg, "ggml_backend_rpc_add_server");
    if (add_server == nullptr) {
        LOG_ERR("%s: RPC backend has no ggml_backend_rpc_add_server\n", __func__);
        return false;
    }
    std::stringstream ss(endpoints);
    std::string endpoint;
    while (std::getline(ss, endpoint, ',')) {
        ggml_backend_reg_t reg = add_server(endpoint.c_str());
        if (reg == nullptr) {
            LOG_ERR("%s: failed to connect to RPC server %s\n", __func__, endpoint.c_str());
            return false;
        }
        ggml_backend_register(reg);
    }
    return true;
}

int main(int argc, char ** argv) {
    // init the logger at max verbosity. filter with a custom callback respecting the user-configure verbosity
    common_log_set_verbosity_thold(LOG_LEVEL_DEBUG);
    common_init();
    llama_backend_init();

    std::random_device rd;

    std::string arch_filter;
    size_t seed = rd();
    float stdev = 0.1f;
    std::string out;
    const char * target_backend = nullptr;
    bool kv_shift = false;
    bool kv_f16_shadow = false;
    std::string meta6_reader;
    std::string meta6_devs = "fake";
    bool        meta6_devs_given = false;
    std::string meta6_pci;

    int verbosity = LOG_LEVEL_ERROR;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            usage(argv);
            return 0;
        } else if (strcmp(argv[i], "-a") == 0 || strcmp(argv[i], "--arch") == 0) {
            if (i + 1 < argc) {
                const std::string arch_name = argv[++i];
                if (llama_arch_from_string(arch_name) != LLM_ARCH_UNKNOWN) {
                    // exact architecture name
                    arch_filter = "^" + arch_name + "$";
                } else {
                    try {
                        std::regex re(arch_name);
                        arch_filter = arch_name;
                    } catch (const std::regex_error & err) {
                        LOG_ERR("%s: invalid architecture regex: %s (%s)\n", __func__, arch_name.c_str(), err.what());
                        return 1;
                    }
                }
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-s") == 0 || strcmp(argv[i], "--seed") == 0) {
            if (i + 1 < argc) {
                seed = std::stoull(argv[++i]);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-d") == 0 || strcmp(argv[i], "--stdev") == 0) {
            if (i + 1 < argc) {
                stdev = std::stof(argv[++i]);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-v") == 0) {
            if (i + 1 < argc) {
                verbosity = std::stoull(argv[++i]);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-o") == 0 || strcmp(argv[i], "--out") == 0) {
            if (i + 1 < argc) {
                out = argv[++i];
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-b") == 0 || strcmp(argv[i], "--backend") == 0) {
            if (i + 1 < argc) {
                const char * backend_name = argv[++i];
                ggml_backend_dev_t dev = ggml_backend_dev_by_name(backend_name);
                if (dev == nullptr) {
                    LOG_ERR("%s: unknown backend device: %s\n", __func__, backend_name);
                    return 1;
                }
                target_backend = ggml_backend_dev_name(dev);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "--rpc") == 0) {
            if (i + 1 < argc) {
                // must precede -b so that the RPC devices can be selected by name
                if (!add_rpc_devices(argv[++i])) {
                    return 1;
                }
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "--kv-shift") == 0) {
            kv_shift = true;
        } else if (strcmp(argv[i], "--kv-f16-shadow") == 0) {
            kv_f16_shadow = true;
        } else if (strcmp(argv[i], "--kv-f16-shadow-meta6") == 0 && i + 1 < argc) {
            meta6_reader = argv[++i];
        } else if (strcmp(argv[i], "--meta6-devices") == 0 && i + 1 < argc) {
            meta6_devs = argv[++i];
            meta6_devs_given = true;
        } else if (strcmp(argv[i], "--meta6-expect-pci") == 0 && i + 1 < argc) {
            meta6_pci = argv[++i];
        } else {
            LOG_ERR("%s: unknown argument: %s\n", __func__, argv[i]);
            usage(argv);
            return 1;
        }
    }
    if (stdev <= 0.0f) {
        LOG_ERR("%s: stdev must be > 0\n", __func__);
        return 1;
    }
    // --meta6-* without the meta6 test is a usage error (rc 1, nothing runs); meta6_devs_given catches
    // "--meta6-devices fake", which is indistinguishable from the default by value alone
    if (meta6_reader.empty() && (meta6_devs_given || !meta6_pci.empty())) {
        LOG_ERR("%s: --meta6-devices / --meta6-expect-pci need --kv-f16-shadow-meta6\n", __func__);
        return 1;
    }
    // the dispatch chain below would silently run the earlier mode and drop meta6: reject mixed modes
    if (!meta6_reader.empty() && (!out.empty() || kv_shift || kv_f16_shadow || target_backend != nullptr)) {
        LOG_ERR("%s: --kv-f16-shadow-meta6 cannot be combined with -o, --kv-shift, --kv-f16-shadow or -b\n", __func__);
        return 1;
    }
    LOG_INF("%s: using seed %zu, stdev %f\n", __func__, seed, stdev);

    init_normal_pool(seed, stdev);

    try {
        if (!out.empty()) {
            return save_models(arch_filter, seed, stdev, verbosity, out);
        }
        if (kv_shift) {
            return test_kv_shift(arch_filter, seed, stdev, verbosity);
        }
        if (kv_f16_shadow) {
            return test_kv_f16_shadow(seed, stdev, target_backend);
        }
        if (!meta6_reader.empty()) {
#ifdef GGML_META_TEST_HOOKS
            return test_kv_f16_shadow_meta6(seed, stdev, meta6_reader, meta6_devs, meta6_pci);
#else
            LOG_ERR("%s: --kv-f16-shadow-meta6 needs a build with -DGGML_META_TEST_HOOKS\n", __func__);
            return 1;
#endif
        }
        const int ret = test_backends(arch_filter, seed, stdev, verbosity, target_backend);
        if (ret == 0 && arch_matches(arch_filter, LLM_ARCH_LLAMA4) && target_backend == nullptr) {
            return test_llama4_rope_pattern(seed, stdev, verbosity);
        }
        return ret;
    } catch (const std::exception & err) {
        fprintf(stderr, "encountered runtime error: %s\n", err.what());
        return -1;
    }
}
