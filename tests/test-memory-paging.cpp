// Tests for llama_memory_page_out / llama_memory_page_in (opt-in memory paging).
//
// A reference run decodes a fixed sequence (prompt, generated tokens, an embedding block like an image, more text
// up to a near-full context, a second embedding block). Each paging run decodes the same sequence and pages the
// memory out and in at three points, with one paging variant. The logits of every run must equal the reference
// bit for bit: paging must not lose or change any state (KV cells, indexer rows, recurrent and conv states).
//
// usage: test-memory-paging -m model.gguf [-m model2.gguf ...] [-b device] [-c n_ctx] [--split] [--spill-dir DIR] [--kv-type T]
//   --split sets LLAMA_KV_PAGING=1 (one buffer per KV layer) before any context exists
//   --kv-type sets the K and V cache type (f.ex. q4_0, with flash attention on), also used by an indexer cache

#include "llama.h"
#include "llama-cpp.h"
#include "ggml-backend.h"

#include <cinttypes>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <random>
#include <string>
#include <vector>

static int g_failures = 0;
static ggml_backend_dev_t g_dev = nullptr;
static uint32_t g_n_ctx = 1024;
static ggml_type g_kv_type = GGML_TYPE_F16;

// device memory the backend reports as free; informational, it shows that the buffers are really released
static double dev_free_mib() {
    size_t free = 0, total = 0;
    ggml_backend_dev_memory(g_dev, &free, &total);
    return free/1048576.0;
}

#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s: ", __FILE__, __LINE__, #cond); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
        ++g_failures; \
    } \
} while (0)

struct test_seq {
    std::vector<llama_token> tokens;  // all text tokens, used in order
    std::vector<float>       embd1;   // first embedding block
    std::vector<float>       embd2;   // second embedding block
    uint32_t n_prompt;
    uint32_t n_gen;
    uint32_t n_embd1;
    uint32_t n_after1;
    uint32_t n_fill;
    uint32_t n_embd2;
    uint32_t n_after2;
};

// called at each page point; returns false to stop the run
using page_hook = std::function<bool(llama_context * lctx, int point)>;

static int32_t decode_tokens(llama_context * lctx, llama_batch_ext * batch, const llama_token * tok, uint32_t n, llama_pos & pos, bool out_all) {
    llama_batch_ext_clear(batch);
    for (uint32_t i = 0; i < n; ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, tok[i]);
        if (idx < 0) {
            return -100;
        }
        const llama_pos p[4] = { pos, pos, pos, 0 };
        llama_batch_ext_set_pos(batch, idx, p);
        llama_batch_ext_set_output_logits(batch, idx, out_all || i + 1 == n);
        ++pos;
    }
    return llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch);
}

static int32_t decode_embd(llama_context * lctx, llama_batch_ext * batch, const float * embd, uint32_t n, uint32_t n_embd, llama_pos & pos) {
    llama_batch_ext_clear(batch);
    for (uint32_t i = 0; i < n; ++i) {
        const int32_t idx = llama_batch_ext_add_embd(batch, 0, { embd + (size_t) i*n_embd, 1, n_embd });
        if (idx < 0) {
            return -100;
        }
        const llama_pos p[4] = { pos, pos, pos, 0 };
        llama_batch_ext_set_pos(batch, idx, p);
        llama_batch_ext_set_output_logits(batch, idx, i + 1 == n);
        ++pos;
    }
    return llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch);
}

// runs the sequence, returns the logits of every output in order; empty on a decode error
static std::vector<float> run_seq(llama_model * model, llama_context * lctx, const test_seq & sq, const page_hook & hook) {
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_embd  = llama_model_n_embd_inp(model);

    llama_batch_ext_ptr batch(llama_batch_ext_init(lctx));

    std::vector<float> res;
    llama_pos pos = 0;
    size_t it = 0;

    auto take_last = [&]() {
        const float * l = llama_get_logits_ith(lctx, -1);
        res.insert(res.end(), l, l + n_vocab);
    };
    auto text = [&](uint32_t n, bool one_by_one) -> bool {
        if (one_by_one) {
            for (uint32_t i = 0; i < n; ++i) {
                if (decode_tokens(lctx, batch.get(), &sq.tokens[it++], 1, pos, true) != 0) {
                    return false;
                }
                take_last();
            }
        } else {
            if (decode_tokens(lctx, batch.get(), &sq.tokens[it], n, pos, false) != 0) {
                return false;
            }
            it += n;
            take_last();
        }
        return true;
    };

    if (!text(sq.n_prompt, false) || !text(sq.n_gen, true)) {
        return {};
    }

    // point 0: a picture arrives in a short session
    if (hook && !hook(lctx, 0)) {
        return {};
    }
    if (decode_embd(lctx, batch.get(), sq.embd1.data(), sq.n_embd1, n_embd, pos) != 0) {
        return {};
    }
    take_last();
    if (!text(sq.n_after1, true)) {
        return {};
    }

    // point 1: between two text batches
    if (hook && !hook(lctx, 1)) {
        return {};
    }
    if (!text(sq.n_fill, false)) {
        return {};
    }

    // point 2: a second picture in a near-full session
    if (hook && !hook(lctx, 2)) {
        return {};
    }
    if (decode_embd(lctx, batch.get(), sq.embd2.data(), sq.n_embd2, n_embd, pos) != 0) {
        return {};
    }
    take_last();
    if (!text(sq.n_after2, true)) {
        return {};
    }

    return res;
}

struct variant {
    const char * name;
    std::function<bool(llama_context * lctx, int point, const char * dir)> fn;
};

static void print_stats(const char * what, const llama_memory_page_stats & st) {
    printf("    %-10s resident %8.2f -> %8.2f MiB, live %8.2f MiB, disk %8.2f MiB, units %d (compact %d, spilled %d), %.2f ms\n",
            what, st.bytes_resident_before/1048576.0, st.bytes_resident_after/1048576.0, st.bytes_live/1048576.0,
            st.bytes_spilled/1048576.0, st.n_units, st.n_compact, st.n_spilled, st.t_ms);
}

// page out with p, check the paged state, page in
static bool page_cycle(llama_context * lctx, const llama_memory_page_params & p, int32_t expect, const char * tag) {
    llama_memory_page_stats st = {};
    const double free0 = dev_free_mib();
    const int32_t r = llama_memory_page_out(lctx, &p, &st);
    print_stats(tag, st);
    printf("    %-10s device free %.2f -> %.2f MiB\n", tag, free0, dev_free_mib());
    CHECK(r == expect, "%s: page_out returned %d, expected %d", tag, r, expect);
    if (r != 0) {
        CHECK(!llama_memory_is_paged(lctx) || r == -2, "%s: failed page_out left the memory paged", tag);
        return r == expect;
    }

    const bool paged = llama_memory_is_paged(lctx);
    if (paged) {
        CHECK(st.bytes_resident_after < st.bytes_resident_before, "%s: nothing released", tag);

        // decode and state access must fail while paged out
        llama_batch_ext_ptr batch(llama_batch_ext_init(lctx));
        llama_pos pos = 100000;
        const llama_token tok = 0;
        CHECK(decode_tokens(lctx, batch.get(), &tok, 1, pos, false) != 0, "%s: decode succeeded while paged out", tag);
        CHECK(llama_state_seq_get_size(lctx, 0) == 0, "%s: state size succeeded while paged out", tag);
    }

    llama_memory_page_stats st_in = {};
    const int32_t ri = llama_memory_page_in(lctx, &st_in);
    print_stats("page_in", st_in);
    CHECK(ri == 0, "%s: page_in returned %d", tag, ri);
    CHECK(!llama_memory_is_paged(lctx), "%s: still paged after page_in", tag);
    CHECK(!paged || st_in.bytes_resident_after == st.bytes_resident_before, "%s: resident %zu after page_in, %zu before page_out", tag,
            st_in.bytes_resident_after, st.bytes_resident_before);
    return ri == 0;
}

static std::vector<variant> get_variants() {
    std::vector<variant> v;

    v.push_back({ "tail-only", [](llama_context * lctx, int, const char *) {
        llama_memory_page_params p = llama_memory_page_default_params();
        return page_cycle(lctx, p, 0, "tail");
    }});

    // any need up to the sum of the tails: tails only, no disk, whatever their size
    v.push_back({ "tail-need", [](llama_context * lctx, int, const char * dir) {
        llama_memory_page_params p = llama_memory_page_default_params();
        p.spill_dir    = dir;
        p.bytes_needed = 1;
        return page_cycle(lctx, p, 0, "tail-need");
    }});

    v.push_back({ "spill-all", [](llama_context * lctx, int, const char * dir) {
        llama_memory_page_params p = llama_memory_page_default_params();
        p.spill_dir = dir;
        p.spill_all = true;
        llama_memory_page_stats st = {};
        if (llama_memory_page_out(lctx, &p, &st) != 0) {
            CHECK(false, "spill-all page_out failed");
            return false;
        }
        print_stats("spill-all", st);
        CHECK(st.bytes_resident_after == 0, "spill-all left %zu bytes resident", st.bytes_resident_after);
        CHECK(st.bytes_spilled == st.bytes_live, "spill-all wrote %zu of %zu live bytes", st.bytes_spilled, st.bytes_live);
        llama_memory_page_stats st_in = {};
        CHECK(llama_memory_page_in(lctx, &st_in) == 0, "page_in failed");
        CHECK(st_in.bytes_resident_after == st.bytes_resident_before, "resident size differs after page_in");
        return !llama_memory_is_paged(lctx);
    }});

    v.push_back({ "need-max", [](llama_context * lctx, int, const char * dir) {
        llama_memory_page_params p = llama_memory_page_default_params();
        p.spill_dir    = dir;
        p.bytes_needed = SIZE_MAX;
        return page_cycle(lctx, p, 0, "need-max");
    }});

    // a need between the sum of the tails and the total: some units compact, some on disk
    v.push_back({ "mixed", [](llama_context * lctx, int, const char * dir) {
        llama_memory_page_params p = llama_memory_page_default_params();
        llama_memory_page_stats st = {};
        // measure with a tail-only cycle first
        if (llama_memory_page_out(lctx, &p, &st) != 0 || llama_memory_page_in(lctx, nullptr) != 0) {
            CHECK(false, "mixed: measure cycle failed");
            return false;
        }
        const size_t tail = st.bytes_resident_before - st.bytes_resident_after;
        p.spill_dir    = dir;
        p.bytes_needed = tail + (st.bytes_resident_after > 0 ? st.bytes_resident_after/2 : 1);
        if (p.bytes_needed > st.bytes_resident_before) {
            p.bytes_needed = st.bytes_resident_before;
        }
        return page_cycle(lctx, p, 0, "mixed");
    }});

    // a second call while paged out releases more
    v.push_back({ "incremental", [](llama_context * lctx, int, const char * dir) {
        llama_memory_page_params p = llama_memory_page_default_params();
        llama_memory_page_stats st1 = {}, st2 = {};
        CHECK(llama_memory_page_out(lctx, &p, &st1) == 0, "incremental: first page_out failed");
        print_stats("incr-1", st1);
        p.spill_dir    = dir;
        p.bytes_needed = SIZE_MAX;
        CHECK(llama_memory_page_out(lctx, &p, &st2) == 0, "incremental: second page_out failed");
        print_stats("incr-2", st2);
        CHECK(st2.bytes_resident_after == 0, "incremental: %zu bytes still resident", st2.bytes_resident_after);
        llama_memory_page_stats st_in = {};
        CHECK(llama_memory_page_in(lctx, &st_in) == 0, "incremental: page_in failed");
        CHECK(st_in.bytes_resident_after == st1.bytes_resident_before, "incremental: resident size differs after page_in");
        return !llama_memory_is_paged(lctx);
    }});

    // more than the tails without a spill directory: refused, nothing changes
    v.push_back({ "refused", [](llama_context * lctx, int, const char *) {
        llama_memory_page_params p = llama_memory_page_default_params();
        p.bytes_needed = SIZE_MAX - 1;
        llama_memory_page_stats st = {};
        const int32_t r = llama_memory_page_out(lctx, &p, &st);
        CHECK(r == 1, "refused: page_out returned %d, expected 1", r);
        CHECK(!llama_memory_is_paged(lctx), "refused: memory is paged");
        CHECK(st.bytes_resident_after == st.bytes_resident_before, "refused: resident size changed");
        return r == 1;
    }});

    // a fault at every step of a spill: each one must be undone completely
    v.push_back({ "fault", [](llama_context * lctx, int, const char * dir) {
        // fail at operation k for k = 0, 1, ... until there is no operation k left and the call succeeds
        int32_t n_fault = 0;
        for (int32_t k = 0; ; ++k) {
            llama_memory_page_params p = llama_memory_page_default_params();
            p.spill_dir        = dir;
            p.bytes_needed     = SIZE_MAX;
            p.debug_fail_after = k;
            llama_memory_page_stats st = {};
            const int32_t r = llama_memory_page_out(lctx, &p, &st);
            if (r == 0) {
                CHECK(llama_memory_page_in(lctx, nullptr) == 0, "fault: final page_in failed");
                break;
            }
            ++n_fault;
            CHECK(r == -1, "fault %d: page_out returned %d, expected -1", k, r);
            CHECK(!llama_memory_is_paged(lctx), "fault %d: memory is paged after undo", k);
            CHECK(st.bytes_resident_after == st.bytes_resident_before, "fault %d: resident %zu, before %zu", k, st.bytes_resident_after, st.bytes_resident_before);
            if (r != -1 || k > 1000) {
                break;
            }
        }
        CHECK(n_fault > 0, "fault: no fault was injected");
        printf("    %d faults injected and undone\n", n_fault);
        // and a fault in the compact phase
        llama_memory_page_params p = llama_memory_page_default_params();
        p.debug_fail_after = 1;
        const int32_t r = llama_memory_page_out(lctx, &p, nullptr);
        CHECK(r == -1 || r == 0, "fault compact: page_out returned %d", r);
        if (r == 0) {
            // fewer than two units had a tail to release
            CHECK(llama_memory_page_in(lctx, nullptr) == 0, "fault compact: page_in failed");
        }
        CHECK(!llama_memory_is_paged(lctx), "fault compact: memory is paged");
        return true;
    }});

    return v;
}

static ggml_backend_dev_t pick_device(const char * name) {
    if (name) {
        return ggml_backend_dev_by_name(name);
    }
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU || ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            return d;
        }
    }
    return ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
}

static void test_model(const std::string & path, ggml_backend_dev_t dev, const std::string & dir) {
    printf("model %s on %s, KV type %s\n", path.c_str(), ggml_backend_dev_name(dev), ggml_type_name(g_kv_type));

    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t devs[2] = { dev, nullptr };
    mp.devices = devs;
    llama_model_ptr model(llama_model_load_from_file(path.c_str(), mp));
    if (!model) {
        CHECK(false, "cannot load %s", path.c_str());
        return;
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = g_n_ctx;
    cp.n_batch         = 1024;
    cp.n_ubatch        = 64;
    cp.n_threads       = 4;
    cp.n_threads_batch = 4;
    if (g_kv_type != GGML_TYPE_F16) {
        // a quantized V cache needs flash attention (no transposed V)
        cp.type_k          = g_kv_type;
        cp.type_v          = g_kv_type;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    }

    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    const uint32_t n_embd  = llama_model_n_embd_inp(model.get());

    test_seq sq;
    sq.n_prompt = 200;
    sq.n_gen    = 6;
    sq.n_embd1  = 48;
    sq.n_after1 = 4;
    sq.n_fill   = 700;
    sq.n_embd2  = 32;
    sq.n_after2 = 4;

    std::mt19937 rng(42);
    std::uniform_int_distribution<int> dt(0, (int) n_vocab - 1);
    std::normal_distribution<float> dn(0.0f, 0.1f);
    sq.tokens.resize(sq.n_prompt + sq.n_gen + sq.n_after1 + sq.n_fill + sq.n_after2);
    for (auto & t : sq.tokens) {
        t = dt(rng);
    }
    sq.embd1.resize((size_t) sq.n_embd1*n_embd);
    sq.embd2.resize((size_t) sq.n_embd2*n_embd);
    for (auto & x : sq.embd1) { x = dn(rng); }
    for (auto & x : sq.embd2) { x = dn(rng); }

    std::vector<float> ref;
    {
        llama_context_ptr lctx(llama_init_from_model(model.get(), cp));
        if (!lctx) {
            CHECK(false, "cannot create a context");
            return;
        }
        ref = run_seq(model.get(), lctx.get(), sq, nullptr);
        CHECK(!ref.empty(), "reference run failed");
        if (ref.empty()) {
            return;
        }
        // a second reference run on a fresh context must be identical, else the check below means nothing
        llama_context_ptr lctx2(llama_init_from_model(model.get(), cp));
        const std::vector<float> ref2 = run_seq(model.get(), lctx2.get(), sq, nullptr);
        CHECK(ref2 == ref, "the reference is not deterministic on this backend");
    }

    for (const auto & v : get_variants()) {
        printf("  variant %s\n", v.name);
        llama_context_ptr lctx(llama_init_from_model(model.get(), cp));
        bool hook_ok = true;
        const std::vector<float> out = run_seq(model.get(), lctx.get(), sq, [&](llama_context * c, int point) {
            printf("   point %d\n", point);
            hook_ok = v.fn(c, point, dir.c_str()) && hook_ok;
            return !llama_memory_is_paged(c);
        });
        CHECK(hook_ok, "%s: a paging step failed", v.name);
        CHECK(out.size() == ref.size(), "%s: %zu logits, reference has %zu", v.name, out.size(), ref.size());
        if (out.size() == ref.size()) {
            size_t n_diff = 0;
            double max_diff = 0.0;
            for (size_t i = 0; i < ref.size(); ++i) {
                if (out[i] != ref[i]) {
                    ++n_diff;
                    max_diff = std::max(max_diff, (double) std::fabs(out[i] - ref[i]));
                }
            }
            CHECK(n_diff == 0, "%s: %zu of %zu logits differ from the reference, max abs diff %g", v.name, n_diff, ref.size(), max_diff);
            printf("  variant %s: %s\n", v.name, n_diff == 0 ? "logits identical" : "LOGITS DIFFER");
        }
    }
}

int main(int argc, char ** argv) {
    std::vector<std::string> models;
    const char * dev_name = nullptr;
    std::string dir = std::filesystem::temp_directory_path().string();

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-m") == 0 && i + 1 < argc) {
            models.push_back(argv[++i]);
        } else if (strcmp(argv[i], "-b") == 0 && i + 1 < argc) {
            dev_name = argv[++i];
        } else if (strcmp(argv[i], "--split") == 0) {
#ifdef _WIN32
            _putenv_s("LLAMA_KV_PAGING", "1");
#else
            setenv("LLAMA_KV_PAGING", "1", 1);
#endif
        } else if (strcmp(argv[i], "-c") == 0 && i + 1 < argc) {
            g_n_ctx = (uint32_t) atoi(argv[++i]);
        } else if (strcmp(argv[i], "--spill-dir") == 0 && i + 1 < argc) {
            dir = argv[++i];
        } else if (strcmp(argv[i], "--kv-type") == 0 && i + 1 < argc) {
            const char * name = argv[++i];
            bool found = false;
            for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
                const char * tn = ggml_type_name((ggml_type) t);
                if (tn && strcmp(tn, name) == 0) {
                    g_kv_type = (ggml_type) t;
                    found = true;
                }
            }
            if (!found) {
                fprintf(stderr, "unknown type %s\n", name);
                return 1;
            }
        } else {
            fprintf(stderr, "usage: %s -m model.gguf [-m ...] [-b device] [-c n_ctx] [--split] [--spill-dir DIR] [--kv-type T]\n", argv[0]);
            return 1;
        }
    }
    if (models.empty()) {
        fprintf(stderr, "usage: %s -m model.gguf [-m ...] [-b device] [-c n_ctx] [--split] [--spill-dir DIR] [--kv-type T]\n", argv[0]);
        return 1;
    }

    llama_backend_init();
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level >= GGML_LOG_LEVEL_WARN || getenv("TEST_PAGING_VERBOSE")) {
            fputs(text, stderr);
        }
    }, nullptr);

    ggml_backend_dev_t dev = pick_device(dev_name);
    if (!dev) {
        fprintf(stderr, "unknown device\n");
        return 1;
    }
    g_dev = dev;

    for (const auto & m : models) {
        test_model(m, dev, dir);
    }

    llama_backend_free();

    printf("%s: %d failure(s)\n", g_failures == 0 ? "OK" : "FAILED", g_failures);
    return g_failures == 0 ? 0 : 1;
}
