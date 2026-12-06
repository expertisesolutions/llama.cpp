// kv f16 shadow (env LLAMA_KV_F16_SHADOW): CPU checks. Run twice: with the env unset ("off") and set to 1 ("on").
//   1. ggml_kv_deq_row_q4_0 against an independent oracle of the CUDA q4_0 -> f16 conversion, every finite f16
//      scale x every q byte, bit-exact (signed zero included)
//   2. the pure gate and run helpers of llama-kv-f16-shadow.h
//   3. a q4_0 cache on the CPU: env off -> no copy, the cpy_k/cpy_v nodes are the stock ones;
//      env on -> the copy follows every write, a clear, a state save/restore and a state_clear, and K-shift is refused

#include "llama-kv-cache.h"
#include "llama-kv-f16-shadow.h"
#include "llama-io.h"
#include "llama-model.h"

#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

static int g_fail = 0;
static int g_pass = 0;

#define CHECK(cond) do { if (cond) { g_pass++; } else { g_fail++; fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } } while (0)

// ---------------- 1. oracle (no ggml conversion code) ----------------

static double half_to_double(uint16_t h) {
    const int s = h >> 15, e = (h >> 10) & 31, m = h & 1023;
    double v;
    if (e == 0)       { v = ldexp((double) m, -24); }
    else if (e == 31) { v = m ? NAN : INFINITY; }
    else              { v = ldexp((double) (m + 1024), e - 25); }
    return s ? -v : v;
}

static uint16_t double_to_half_rne(double x) {
    const uint16_t s = std::signbit(x) ? 0x8000 : 0;
    x = fabs(x);
    if (x == 0) { return s; }
    if (x >= 65520.0) { return s | 0x7c00; }
    if (x < 6.103515625e-05) {
        return s | (uint16_t) rint(x * 16777216.0);
    }
    int e; const double f = frexp(x, &e);
    double r = rint(ldexp(f, 11));
    int E = e - 1 + 15;
    if (r == 2048.0) { r = 1024.0; E++; }
    if (E >= 31) { return s | 0x7c00; }
    return s | (uint16_t) (E << 10) | (uint16_t) ((int) r - 1024);
}

// d*q + (-8*d): both products and the sum are exact in double, then one RNE rounding; q == 8 gives +0 for any d
static uint16_t oracle(uint16_t d, int q) {
    const double dd = half_to_double(d);
    return double_to_half_rne(dd * (double) q + (-8.0 * dd));
}

static void test_oracle() {
    uint64_t n = 0, bad = 0, signed_zero_vs_get_rows = 0, numeric_vs_get_rows = 0;

    // q4_0 block: f16 scale + 16 bytes (internal ggml layout, 18 bytes)
    const int QK = 32;
    std::vector<uint8_t> blk(16*18);
    std::vector<ggml_fp16_t> out(16*QK);
    std::vector<float> ref(16*QK);
    const auto * traits = ggml_get_type_traits(GGML_TYPE_Q4_0);
    GGML_ASSERT(traits->type_size == 18 && traits->blck_size == QK);

    for (uint32_t d = 0; d < 0x10000; ++d) {
        if (((d >> 10) & 31) == 31) {
            continue; // inf/nan scales are not finite
        }
        // 16 blocks x 16 bytes = all 256 byte values
        for (int b = 0; b < 16; ++b) {
            memcpy(&blk[b*18], &d, 2);
            for (int j = 0; j < 16; ++j) {
                blk[b*18 + 2 + j] = (uint8_t) (16*b + j);
            }
        }
        ggml_kv_deq_row_q4_0(blk.data(), out.data(), 16*QK);
        traits->to_float(blk.data(), ref.data(), 16*QK); // stock CPU dequantize_row_q4_0: (q-8)*d, the get_rows formula

        for (int b = 0; b < 16; ++b) {
            for (int j = 0; j < 16; ++j) {
                const uint8_t q = blk[b*18 + 2 + j];
                const uint16_t lo = oracle((uint16_t) d, q & 0xF);
                const uint16_t hi = oracle((uint16_t) d, q >> 4);
                uint16_t g0, g1;
                memcpy(&g0, &out[b*QK + j],      2);
                memcpy(&g1, &out[b*QK + j + 16], 2);
                bad += (g0 != lo) + (g1 != hi);
                n   += 2;

                for (int h = 0; h < 2; ++h) {
                    const uint16_t g = h ? g1 : g0;
                    const uint16_t r = ggml_fp32_to_fp16(ref[b*QK + j + 16*h]);
                    const bool zero_both = (g & 0x7fff) == 0 && (r & 0x7fff) == 0;
                    signed_zero_vs_get_rows += g != r && zero_both;
                    numeric_vs_get_rows     += g != r && !zero_both;
                }
            }
        }
    }

    printf("oracle: %llu elements (63488 finite scales x 256 bytes x 2 nibbles), mismatches %llu\n",
            (unsigned long long) n, (unsigned long long) bad);
    printf("oracle: vs (q-8)*d: %llu signed-zero-only differences, %llu numeric differences\n",
            (unsigned long long) signed_zero_vs_get_rows, (unsigned long long) numeric_vs_get_rows);
    CHECK(n == 63488ull*256*2);
    CHECK(bad == 0);
    CHECK(numeric_vs_get_rows == 0);
    CHECK(signed_zero_vs_get_rows > 0); // the reason the get_rows formula must not be used
}

// ---------------- 2. pure helpers ----------------

static void test_helpers() {
    CHECK(!llama_kv_f16_shadow_env_on(nullptr));
    CHECK(!llama_kv_f16_shadow_env_on(""));
    CHECK(!llama_kv_f16_shadow_env_on("0"));
    CHECK(llama_kv_f16_shadow_env_on("1"));

    const llama_kv_f16_shadow_cache ok = { true, true, false, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, 1, false, false, false, false };
    CHECK(llama_kv_f16_shadow_check(ok) == nullptr);
    { auto c = ok; c.env        = false;            CHECK(llama_kv_f16_shadow_check(c) != nullptr); }
    { auto c = ok; c.arch_ok    = false;            CHECK(llama_kv_f16_shadow_check(c) != nullptr); }
    { auto c = ok; c.v_trans    = true;             CHECK(llama_kv_f16_shadow_check(c) != nullptr); }
    { auto c = ok; c.type_k     = GGML_TYPE_F16;    CHECK(llama_kv_f16_shadow_check(c) != nullptr); }
    { auto c = ok; c.type_v     = GGML_TYPE_Q8_0;   CHECK(llama_kv_f16_shadow_check(c) != nullptr); }
    { auto c = ok; c.n_stream   = 2;                CHECK(llama_kv_f16_shadow_check(c) != nullptr); }
    { auto c = ok; c.is_indexer = true;             CHECK(llama_kv_f16_shadow_check(c) != nullptr); }
    { auto c = ok; c.has_tag    = true;             CHECK(llama_kv_f16_shadow_check(c) != nullptr); }
    { auto c = ok; c.has_other  = true;             CHECK(llama_kv_f16_shadow_check(c) != nullptr); }
    { auto c = ok; c.has_rpc    = true;             CHECK(llama_kv_f16_shadow_check(c) != nullptr); }

    {
        const uint32_t idx[] = { 5, 6, 7, 2, 3, 9, 10, 4 };
        const auto r = llama_kv_f16_shadow_runs(idx, 8);
        CHECK(r.size() == 4);
        CHECK(r.size() == 4 && r[0] == std::make_pair(5u, 8u) && r[1] == std::make_pair(2u, 4u) &&
                r[2] == std::make_pair(9u, 11u) && r[3] == std::make_pair(4u, 5u));
        CHECK(llama_kv_f16_shadow_runs(idx, 0).empty());
    }
}

// ---------------- 3. cache ----------------

struct io_write : llama_io_write_i {
    std::vector<uint8_t> buf;
    void write(const void * src, size_t size) override { buf.insert(buf.end(), (const uint8_t *) src, (const uint8_t *) src + size); }
    void write_tensor(ggml_tensor * t, size_t offset, size_t size) override {
        const size_t n = buf.size(); buf.resize(n + size); ggml_backend_tensor_get(t, buf.data() + n, offset, size);
    }
    size_t n_bytes() override { return buf.size(); }
};

struct io_read : llama_io_read_i {
    const std::vector<uint8_t> & buf; size_t pos = 0;
    explicit io_read(const std::vector<uint8_t> & b) : buf(b) {}
    void read(void * dst, size_t size) override { memcpy(dst, buf.data() + pos, size); pos += size; }
    void read_tensor(ggml_tensor * t, size_t offset, size_t size) override { ggml_backend_tensor_set(t, buf.data() + pos, offset, size); pos += size; }
    size_t n_bytes() override { return pos; }
};

// like llama_io_read_host: read_tensor only records, the tensor data lands at commit() (the destructor there)
struct io_read_deferred : llama_io_read_i {
    const std::vector<uint8_t> & buf; size_t pos = 0;
    struct rinfo { ggml_tensor * t; size_t data_offset; size_t offset; size_t size; };
    std::vector<rinfo> rinfos;
    explicit io_read_deferred(const std::vector<uint8_t> & b) : buf(b) {}
    void read(void * dst, size_t size) override { memcpy(dst, buf.data() + pos, size); pos += size; }
    void read_tensor(ggml_tensor * t, size_t offset, size_t size) override { rinfos.push_back({ t, pos, offset, size }); pos += size; }
    void discard() override { rinfos.clear(); }
    size_t n_bytes() override { return pos; }
    void commit() {
        for (const auto & r : rinfos) { ggml_backend_tensor_set(r.t, buf.data() + r.data_offset, r.offset, r.size); }
        rinfos.clear();
    }
};

static void init_model(llama_model & model) {
    model.hparams = {};
    model.hparams.n_layer_all = 1;
    model.hparams.n_embd_head_k_full = 32; // one q4_0 block per head, % 64 != 0 so no rotation
    model.hparams.n_embd_head_v_full = 32;
    model.hparams.n_head_arr.fill(2);
    model.hparams.n_head_kv_arr.fill(2);
    std::iota(model.hparams.kv_source_impl.begin(), model.hparams.kv_source_impl.end(), 0);
    model.layers.resize(1);
}

// the f16 copy equals the dequantization of the q4_0 cache, every row
static bool shadow_consistent(ggml_tensor * q4, ggml_tensor * f16) {
    std::vector<uint8_t> q(ggml_nbytes(q4));
    std::vector<ggml_fp16_t> h(ggml_nelements(f16)), r(ggml_nelements(f16));
    ggml_backend_tensor_get(q4,  q.data(), 0, q.size());
    ggml_backend_tensor_get(f16, h.data(), 0, h.size()*sizeof(ggml_fp16_t));
    for (int64_t i = 0; i < q4->ne[1]; ++i) {
        ggml_kv_deq_row_q4_0(q.data() + i*q4->nb[1], r.data() + i*f16->ne[0], f16->ne[0]);
    }
    return memcmp(h.data(), r.data(), h.size()*sizeof(ggml_fp16_t)) == 0;
}

static bool all_zero(ggml_tensor * t) {
    std::vector<uint8_t> b(ggml_nbytes(t));
    ggml_backend_tensor_get(t, b.data(), 0, b.size());
    for (uint8_t x : b) { if (x) { return false; } }
    return true;
}

static void test_cache(bool env_on) {
    std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_QWEN4EXP, llama_model_default_params()));
    init_model(*model);

    llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0,
            /*v_trans*/ false, /*offload*/ false, /*unified*/ true, 32, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

    // place n tokens of sequence 0
    llama_seq_id seq_id = 0;
    auto add = [&](llama_pos p0, uint32_t n) {
        std::vector<llama_token>    token(n, 1);
        std::vector<llama_pos>      pos(n);
        std::vector<int32_t>        n_seq_id(n, 1);
        std::vector<llama_seq_id *> seq_ids(n, &seq_id);
        std::iota(pos.begin(), pos.end(), p0);
        llama_ubatch ubatch = {};
        ubatch.n_tokens = n; ubatch.n_seq_tokens = n; ubatch.n_seqs = 1; ubatch.n_seqs_unq = 1; ubatch.n_pos = 1;
        ubatch.token = token.data(); ubatch.pos = pos.data(); ubatch.n_seq_id = n_seq_id.data();
        ubatch.seq_id = seq_ids.data(); ubatch.seq_id_unq = &seq_id;
        auto sinfo = kv.find_slot(ubatch, false);
        GGML_ASSERT(!sinfo.empty());
        kv.apply_ubatch(sinfo, ubatch);
        return sinfo;
    };

    // build and run the store of n tokens; returns the op sequence of the graph
    // persistent tensors of the cache, taken from the graph nodes before their context is freed
    ggml_op       k_op = GGML_OP_NONE;
    ggml_op       v_op = GGML_OP_NONE;
    ggml_tensor * k16  = nullptr;
    ggml_tensor * v16  = nullptr;
    ggml_tensor * v    = nullptr;
    std::mt19937 rng(42);
    auto store = [&](const llama_kv_cache::slot_info & sinfo, std::vector<ggml_op> & ops) {
        const int64_t n = sinfo.idxs[0].size();
        ggml_init_params ip = { 64*1024*1024, nullptr, false };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * k_cur = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 32, 2, n);
        ggml_tensor * v_cur = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 32, 2, n);
        ggml_tensor * idxs  = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n);
        std::uniform_real_distribution<float> u(-2.0f, 2.0f);
        for (int64_t i = 0; i < ggml_nelements(k_cur); ++i) { ((float *) k_cur->data)[i] = u(rng); ((float *) v_cur->data)[i] = u(rng); }
        // exact zeros and negative zeros reach the signed-zero cases
        ((float *) k_cur->data)[0] = 0.0f; ((float *) k_cur->data)[1] = -0.0f;
        for (int64_t i = 0; i < n; ++i) { ((int64_t *) idxs->data)[i] = sinfo.idxs[0][i]; }

        ggml_tensor * k_node = kv.cpy_k(ctx, k_cur, idxs, 0, sinfo);
        ggml_tensor * v_node = kv.cpy_v(ctx, v_cur, idxs, 0, sinfo);
        k_op = k_node->op;
        v_op = v_node->op;
        k16  = k_node->op == GGML_OP_KV_DEQ_ROWS ? k_node->view_src : nullptr;
        v16  = v_node->op == GGML_OP_KV_DEQ_ROWS ? v_node->view_src : nullptr;
        v    = v_node->op == GGML_OP_KV_DEQ_ROWS ? v_node->src[0]->view_src : v_node->view_src;
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, k_node);
        ggml_build_forward_expand(gf, v_node);
        ops.clear();
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) { ops.push_back(ggml_graph_node(gf, i)->op); }

        // the views for the attention
        llama_kv_cache::slot_info s0 = sinfo;
        ggml_tensor * kf = kv.get_k_f16(ctx, 0, k_node, 32, s0);
        ggml_tensor * vf = kv.get_v_f16(ctx, 0, v_node, 32, s0);
        if (!env_on) {
            CHECK(kf == nullptr && vf == nullptr);
        } else {
            CHECK(kf && vf && kf->type == GGML_TYPE_F16 && ggml_are_same_shape(kf, kv.get_k(ctx, 0, 32, s0)));
        }

        GGML_ASSERT(ggml_graph_compute_with_ctx(ctx, gf, 4) == GGML_STATUS_SUCCESS);
        ggml_free(ctx);
    };

    std::vector<ggml_op> ops;
    auto sinfo = add(0, 5);
    store(sinfo, ops);

    // stock store: VIEW (k_cur rows), SET_ROWS, VIEW (v_cur rows), SET_ROWS - no new node when off
    const std::vector<ggml_op> stock = { GGML_OP_VIEW, GGML_OP_SET_ROWS, GGML_OP_VIEW, GGML_OP_SET_ROWS };
    const std::vector<ggml_op> shadow = { GGML_OP_VIEW, GGML_OP_SET_ROWS, GGML_OP_KV_DEQ_ROWS, GGML_OP_VIEW, GGML_OP_SET_ROWS, GGML_OP_KV_DEQ_ROWS };
    printf("cache (%s): store graph has %zu nodes\n", env_on ? "on" : "off", ops.size());
    CHECK(ops == (env_on ? shadow : stock));

    if (!env_on) {
        CHECK(k_op == GGML_OP_SET_ROWS && v_op == GGML_OP_SET_ROWS);
        return;
    }

    CHECK(!kv.get_can_shift()); // K-shift refused

    ggml_tensor * k   = kv.get_k_storage(0);
    CHECK(k16 && v16 && v && k16->type == GGML_TYPE_F16 && v->type == GGML_TYPE_Q4_0);
    CHECK(strcmp(k16->name, "cache_k16_l0") == 0 && strcmp(v16->name, "cache_v16_l0") == 0);

    // written rows and untouched (+0) rows
    CHECK(!all_zero(k) && shadow_consistent(k, k16) && shadow_consistent(v, v16));

    // more tokens after a seq_rm of the tail (cells only, rows rewritten by the next store)
    CHECK(kv.seq_rm(0, 3, -1));
    store(add(3, 4), ops);
    CHECK(shadow_consistent(k, k16) && shadow_consistent(v, v16));

    // save, clear (shared buffer), restore
    io_write w;
    kv.state_write(w, 0, 0);
    kv.clear(true);
    CHECK(all_zero(k) && all_zero(k16) && shadow_consistent(k, k16));
    io_read r(w.buf);
    kv.state_read(r, 0, 0);
    CHECK(r.pos == w.buf.size());
    CHECK(kv.f16_shadow_sync()); // what apply() does before the next graph
    CHECK(!all_zero(k) && !all_zero(k16));
    CHECK(shadow_consistent(k, k16) && shadow_consistent(v, v16));

    // restore into other cells: 3 tokens of sequence 1 first, so the restored rows of sequence 0 move by 3
    kv.clear(true);
    seq_id = 1;
    store(add(100, 3), ops);
    seq_id = 0;
    {
        io_read r2(w.buf);
        kv.state_read(r2, 0, 0);
    }
    CHECK(kv.f16_shadow_sync());
    CHECK(shadow_consistent(k, k16) && shadow_consistent(v, v16));

    // state_clear zeroes the q4_0 rows of the sequence
    kv.state_clear(0);
    CHECK(kv.f16_shadow_sync());
    CHECK(shadow_consistent(k, k16) && shadow_consistent(v, v16));

    // deferred reader into reused cells: sequence 1 fills cells 0..5 with other data, keeps 0..1, so the restore of
    // sequence 0 (5 cells) lands on cells that still hold sequence 1 rows. the q4_0 rows arrive only at commit()
    kv.clear(true);
    seq_id = 1;
    store(add(200, 6), ops);
    CHECK(kv.seq_rm(1, 202, -1));
    seq_id = 0;
    {
        io_read_deferred rd(w.buf);
        kv.state_read(rd, 0, 0);
        CHECK(rd.pos == w.buf.size() && !rd.rinfos.empty());
        // a rebuild here (inside the restore, as phase 1 did) would read the sequence 1 rows
        rd.commit();
    }
    CHECK(!shadow_consistent(k, k16)); // the restored rows are new, the copy is not rebuilt yet: this is the bug window
    CHECK(kv.f16_shadow_sync());
    CHECK(shadow_consistent(k, k16) && shadow_consistent(v, v16));
    CHECK(kv.f16_shadow_sync()); // nothing marked: no work, still consistent
    CHECK(shadow_consistent(k, k16) && shadow_consistent(v, v16));

    // failed deferred restore: the reader is discarded, the cells of the sequence are zeroed by state_clear
    {
        std::vector<uint8_t> cut(w.buf.begin(), w.buf.end() - 1);
        struct io_read_cut : io_read_deferred {
            using io_read_deferred::io_read_deferred;
            void read(void * dst, size_t size) override {
                if (pos + size > buf.size()) { throw std::runtime_error("unexpectedly reached end of buffer"); }
                io_read_deferred::read(dst, size);
            }
            void read_tensor(ggml_tensor * t, size_t offset, size_t size) override {
                if (pos + size > buf.size()) { throw std::runtime_error("unexpectedly reached end of buffer"); }
                io_read_deferred::read_tensor(t, offset, size);
            }
        } rd(cut);
        bool threw = false;
        try {
            kv.state_read(rd, 0, 0);
        } catch (const std::exception &) {
            threw = true;
            rd.discard();
        }
        CHECK(threw);
        rd.commit(); // nothing left to write
    }
    CHECK(kv.f16_shadow_sync());
    CHECK(shadow_consistent(k, k16) && shadow_consistent(v, v16));
}

int main(int argc, char ** argv) {
    const bool env_on = llama_kv_f16_shadow_env_on(getenv("LLAMA_KV_F16_SHADOW"));
    printf("LLAMA_KV_F16_SHADOW is %s\n", env_on ? "on" : "off");
    const bool skip_oracle = argc > 1 && strcmp(argv[1], "--no-oracle") == 0;

    llama_backend_init();

    if (!skip_oracle) {
        test_oracle();
    }
    test_helpers();
    test_cache(env_on);

    llama_backend_free();

    printf("PASS %d FAIL %d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
