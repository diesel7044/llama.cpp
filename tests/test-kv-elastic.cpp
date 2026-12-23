// Tests for the elastic KV capacity (LLAMA_KV_ELASTIC=1 with LLAMA_KV_PAGING=1).
//
// A reference context (elastic off) and an elastic context run the same steps: a prompt, generated tokens, an
// embedding block like an image, a long fill, a second sequence that is removed again, a page out and in, sequence
// and whole state save and load, a context shift where the memory supports it, and a second sequence whose cells sit
// above the removed first one. The elastic context starts with one chunk of cells and grows in chunks. The logits of
// every step must equal the reference bit for bit. The elastic run also checks that a refused growth (impossible free
// memory threshold) returns 1 from decode and leaves the cache as it was, that a shrink after a removal releases
// buffer bytes, and that a shrink never drops live cells beyond its target. The refusal is checked a second time with
// the threshold in LLAMA_KV_ELASTIC_MIN_FREE_FILE. With --fa off the V cache is transposed, so the resize copies it row
// by row. Its view is contiguous only when the capacity equals the padded number of used cells, which is common with
// a tight elastic capacity and rare with the full size; Vulkan then multiplies a single row with another shader
// (mul_mat_vec_nc_f16_f32 is only for a non-contiguous view), which sums in another order. So with --fa off on a GPU
// the logits must agree to 1e-5 with the same top tokens; on the CPU and with flash attention they must be equal bit
// for bit.
//
// usage: test-kv-elastic -m model.gguf [-m model2.gguf ...] [-b device] [-c n_ctx] [--chunk N] [--kv-type T] [--fa on|off|auto]

#include "llama.h"
#include "llama-cpp.h"
#include "ggml-backend.h"

#include <algorithm>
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

static int       g_failures = 0;
static uint32_t  g_n_ctx    = 4096;
static uint32_t  g_chunk    = 256;
static ggml_type g_kv_type  = GGML_TYPE_F16;
static llama_flash_attn_type g_fa = LLAMA_FLASH_ATTN_TYPE_AUTO;
static std::string g_min_free_file; // LLAMA_KV_ELASTIC_MIN_FREE_FILE

#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s: ", __FILE__, __LINE__, #cond); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
        ++g_failures; \
    } \
} while (0)

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

static void write_file(const std::string & path, const char * text) {
    FILE * f = fopen(path.c_str(), "w");
    if (!f) {
        CHECK(false, "cannot write %s", path.c_str());
        return;
    }
    fputs(text, f);
    fclose(f);
}

static uint32_t round_up(uint32_t n, uint32_t m) {
    return (n + m - 1)/m*m;
}

struct test_data {
    std::vector<llama_token> tokens; // all text tokens, used in order
    std::vector<float>       embd;   // the embedding block
    uint32_t                 n_embd_tokens;
};

// the outputs of one step, compared with the same step of the reference run
struct step_out {
    std::string        name;
    std::vector<float> logits;
};

struct runner {
    llama_model   * model;
    llama_context * lctx;
    bool            elastic;

    const test_data & data;

    uint32_t n_vocab;
    uint32_t n_embd;

    llama_batch_ext_ptr batch;

    llama_pos pos[2] = { 0, 0 };
    size_t    it     = 0;

    std::vector<step_out> steps;

    uint32_t n_grow   = 0;
    uint32_t n_shrink = 0;
    uint32_t n_cells  = 0;

    runner(llama_model * model, llama_context * lctx, bool elastic, const test_data & data) :
        model(model), lctx(lctx), elastic(elastic), data(data),
        n_vocab(llama_vocab_n_tokens(llama_model_get_vocab(model))),
        n_embd(llama_model_n_embd_inp(model)),
        batch(llama_batch_ext_init(lctx)) {
        n_cells = info().n_cells;
    }

    llama_memory_t mem() const {
        return llama_get_memory(lctx);
    }

    llama_memory_elastic_info info() const {
        llama_memory_elastic_info res = {};
        llama_memory_elastic_get(lctx, &res);
        return res;
    }

    // count the grows and shrinks between the steps
    void track() {
        const uint32_t n = info().n_cells;
        n_grow   += n > n_cells;
        n_shrink += n < n_cells;
        n_cells   = n;
    }

    void take_last(step_out & st) {
        const float * l = llama_get_logits_ith(lctx, -1);
        st.logits.insert(st.logits.end(), l, l + n_vocab);
    }

    int32_t decode_tokens(llama_seq_id seq, const llama_token * tok, uint32_t n, bool out_all) {
        llama_batch_ext_clear(batch.get());
        llama_pos p = pos[seq];
        for (uint32_t i = 0; i < n; ++i) {
            const int32_t idx = llama_batch_ext_add_token(batch.get(), seq, tok[i]);
            if (idx < 0) {
                return -100;
            }
            const llama_pos pp[4] = { p, p, p, 0 };
            llama_batch_ext_set_pos(batch.get(), idx, pp);
            llama_batch_ext_set_output_logits(batch.get(), idx, out_all || i + 1 == n);
            ++p;
        }
        const int32_t res = llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (res == 0) {
            pos[seq] = p;
        }
        return res;
    }

    // n text tokens of seq: in one batch with one output, or one by one with an output each
    bool text(const char * name, llama_seq_id seq, uint32_t n, bool one_by_one) {
        step_out st;
        st.name = name;
        if (one_by_one) {
            for (uint32_t i = 0; i < n; ++i) {
                if (decode_tokens(seq, &data.tokens[it], 1, true) != 0) {
                    CHECK(false, "%s: decode failed", name);
                    return false;
                }
                ++it;
                take_last(st);
            }
        } else {
            if (decode_tokens(seq, &data.tokens[it], n, false) != 0) {
                CHECK(false, "%s: decode failed", name);
                return false;
            }
            it += n;
            take_last(st);
        }
        steps.push_back(std::move(st));
        track();
        return true;
    }

    bool embd(const char * name, llama_seq_id seq) {
        llama_batch_ext_clear(batch.get());
        llama_pos p = pos[seq];
        for (uint32_t i = 0; i < data.n_embd_tokens; ++i) {
            const int32_t idx = llama_batch_ext_add_embd(batch.get(), seq, { data.embd.data() + (size_t) i*n_embd, 1, n_embd });
            if (idx < 0) {
                CHECK(false, "%s: cannot add the embedding", name);
                return false;
            }
            const llama_pos pp[4] = { p, p, p, 0 };
            llama_batch_ext_set_pos(batch.get(), idx, pp);
            llama_batch_ext_set_output_logits(batch.get(), idx, i + 1 == data.n_embd_tokens);
            ++p;
        }
        if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            CHECK(false, "%s: decode failed", name);
            return false;
        }
        pos[seq] = p;
        step_out st;
        st.name = name;
        take_last(st);
        steps.push_back(std::move(st));
        track();
        return true;
    }

    void print_info(const char * what) const {
        if (!elastic) {
            return;
        }
        const auto in = info();
        printf("    %-24s cells %5u of %5u, used %5u, fit %5u, %8.3f MiB\n", what, in.n_cells, in.n_cells_max,
                in.n_cells_used, in.n_cells_fit, in.bytes/1048576.0);
    }

    // a decode that needs a growth while the free memory threshold cannot be met: refused, nothing changes
    void check_refusal(uint32_t n) {
        if (!elastic) {
            return;
        }
        const auto      before  = info();
        const llama_pos pos_max = llama_memory_seq_pos_max(mem(), 0);
        CHECK(before.n_cells_used + n > before.n_cells, "refusal: the batch of %u tokens fits without a growth (used %u, cells %u)",
                n, before.n_cells_used, before.n_cells);

        llama_memory_elastic_set_min_free(lctx, SIZE_MAX/4);
        CHECK(info().n_cells_fit == before.n_cells, "refusal: %u cells fit, expected %u", info().n_cells_fit, before.n_cells);

        const int32_t r = decode_tokens(0, &data.tokens[it], n, false);
        CHECK(r == 1, "refusal: decode returned %d, expected 1", r);

        const auto after = info();
        CHECK(after.n_cells == before.n_cells, "refusal: cells %u -> %u", before.n_cells, after.n_cells);
        CHECK(after.n_cells_used == before.n_cells_used, "refusal: used %u -> %u", before.n_cells_used, after.n_cells_used);
        CHECK(after.bytes == before.bytes, "refusal: bytes %zu -> %zu", before.bytes, after.bytes);
        CHECK(llama_memory_seq_pos_max(mem(), 0) == pos_max, "refusal: pos max %d -> %d", pos_max, llama_memory_seq_pos_max(mem(), 0));

        llama_memory_elastic_set_min_free(lctx, 0);
        printf("    refusal: decode of %u tokens returned %d with %u cells\n", n, r, after.n_cells);

        // the same with the threshold in the file: a valid number replaces it, anything else falls back
        if (!g_min_free_file.empty()) {
            const size_t huge = (size_t) 1073741824*1024*1024;
            write_file(g_min_free_file, "1073741824\n");
            CHECK(info().bytes_min_free == huge, "min free file: %zu bytes, expected %zu", info().bytes_min_free, huge);

            const int32_t r2 = decode_tokens(0, &data.tokens[it], n, false);
            CHECK(r2 == 1, "refusal with the min free file: decode returned %d, expected 1", r2);
            CHECK(info().n_cells == before.n_cells && info().bytes == before.bytes, "refusal with the min free file: cells %u -> %u",
                    before.n_cells, info().n_cells);

            write_file(g_min_free_file, "no number\n");
            CHECK(info().bytes_min_free == 0, "invalid min free file: %zu bytes, expected the fallback 0", info().bytes_min_free);

            std::remove(g_min_free_file.c_str());
            CHECK(info().bytes_min_free == 0, "missing min free file: %zu bytes, expected the fallback 0", info().bytes_min_free);
            printf("    refusal with the min free file: decode returned %d\n", r2);
        }
    }

    // force a shrink; returns the info before and after
    std::pair<llama_memory_elastic_info, llama_memory_elastic_info> shrink() {
        const auto before = info();
        const int32_t r = llama_memory_elastic_shrink(lctx, true);
        CHECK(r == 0, "shrink returned %d", r);
        const auto after = info();
        track();
        return { before, after };
    }

    void page_cycle() {
        const auto before = info();
        llama_memory_page_params p = llama_memory_page_default_params();
        llama_memory_page_stats st = {};
        CHECK(llama_memory_page_out(lctx, &p, &st) == 0, "page_out failed");
        if (elastic && llama_memory_is_paged(lctx)) {
            CHECK(llama_memory_elastic_shrink(lctx, true) == 1, "shrink while paged out was not refused");
        }
        CHECK(llama_memory_page_in(lctx, nullptr) == 0, "page_in failed");
        const auto after = info();
        CHECK(after.n_cells == before.n_cells && after.bytes == before.bytes, "page in: cells %u -> %u, bytes %zu -> %zu",
                before.n_cells, after.n_cells, before.bytes, after.bytes);
    }

    bool state_seq_cycle() {
        const size_t size = llama_state_seq_get_size(lctx, 0);
        std::vector<uint8_t> buf(size);
        CHECK(llama_state_seq_get_data(lctx, buf.data(), size, 0) == size, "state_seq_get_data failed");

        llama_memory_clear(mem(), true);
        const auto sh = shrink();
        if (elastic) {
            CHECK(sh.second.n_cells == sh.second.n_cells_min, "after clear: %u cells, min %u", sh.second.n_cells, sh.second.n_cells_min);
        }

        const size_t r = llama_state_seq_set_data(lctx, buf.data(), size, 0);
        CHECK(r > 0, "state_seq_set_data failed");
        track();
        print_info("seq state restored");
        return r > 0;
    }

    bool state_cycle() {
        const size_t size = llama_state_get_size(lctx);
        std::vector<uint8_t> buf(size);
        CHECK(llama_state_get_data(lctx, buf.data(), size) == size, "state_get_data failed");

        llama_memory_clear(mem(), true);
        shrink();

        const size_t r = llama_state_set_data(lctx, buf.data(), size);
        CHECK(r > 0, "state_set_data failed");
        track();
        print_info("state restored");
        return r > 0;
    }

    void run() {
        print_info("start");

        if (!text("prompt", 0, 300, false) || !text("gen", 0, 8, true) || !embd("embd", 0) || !text("fill", 0, 700, false)) {
            return;
        }
        print_info("after fill");

        check_refusal(300);
        if (!text("after refusal", 0, 300, false)) {
            return;
        }
        print_info("after refusal");

        // a second sequence, then removed: the shrink releases its cells
        if (!text("seq 1", 1, 600, false)) {
            return;
        }
        print_info("seq 1");
        llama_memory_seq_rm(mem(), 1, -1, -1);
        pos[1] = 0;
        {
            const auto sh = shrink();
            if (elastic) {
                CHECK(sh.second.bytes < sh.first.bytes, "shrink after removal: bytes %zu -> %zu", sh.first.bytes, sh.second.bytes);
                CHECK(sh.second.n_cells >= sh.second.n_cells_used, "shrink: %u cells, %u used", sh.second.n_cells, sh.second.n_cells_used);
                printf("    shrink after removal: %u -> %u cells, %.3f -> %.3f MiB\n", sh.first.n_cells, sh.second.n_cells,
                        sh.first.bytes/1048576.0, sh.second.bytes/1048576.0);
            }
        }
        if (!text("after shrink", 0, 8, true)) {
            return;
        }

        page_cycle();
        if (!text("after page in", 0, 8, true)) {
            return;
        }

        if (!state_seq_cycle() || !text("after seq state", 0, 8, true)) {
            return;
        }
        if (!state_cycle() || !text("after state", 0, 8, true)) {
            return;
        }

        // context shift: drop 256 positions after the first 64
        if (llama_memory_can_shift(mem())) {
            const llama_pos n_keep    = 64;
            const llama_pos n_discard = 256;
            CHECK(llama_memory_seq_rm(mem(), 0, n_keep, n_keep + n_discard), "context shift: seq_rm failed");
            llama_memory_seq_add(mem(), 0, n_keep + n_discard, -1, -n_discard);
            pos[0] -= n_discard;
            if (!text("after shift", 0, 8, true)) {
                return;
            }
        }

        // a second sequence above the first one, which is then removed: the live cells sit above the usual target
        if (!text("seq 1 long", 1, 900, false)) {
            return;
        }
        llama_memory_seq_rm(mem(), 1, -1, -1);
        pos[1] = 0;
        if (!text("seq 1 again", 1, 600, false)) {
            return;
        }
        llama_memory_seq_rm(mem(), 0, -1, -1);
        print_info("seq 0 removed");
        {
            const auto sh = shrink();
            if (elastic) {
                const uint32_t target_used = round_up(sh.first.n_cells_used, sh.first.n_chunk) + sh.first.n_chunk;
                CHECK(sh.second.n_cells < sh.first.n_cells, "high cells: no shrink, %u cells", sh.second.n_cells);
                CHECK(sh.second.n_cells > target_used, "high cells: shrank to %u cells, not above %u", sh.second.n_cells, target_used);
                printf("    shrink with high live cells: %u -> %u cells (used %u, a contiguous cache would go to %u)\n",
                        sh.first.n_cells, sh.second.n_cells, sh.second.n_cells_used, target_used);
            }
        }
        if (!text("seq 1 after shrink", 1, 8, true)) {
            return;
        }
        print_info("end");
    }
};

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

static void test_model(const std::string & path, ggml_backend_dev_t dev) {
    printf("model %s on %s, KV type %s, flash attention %s, n_ctx %u, chunk %u\n", path.c_str(), ggml_backend_dev_name(dev),
            ggml_type_name(g_kv_type), llama_flash_attn_type_name(g_fa), g_n_ctx, g_chunk);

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
    cp.n_seq_max       = 2;
    cp.kv_unified      = true;
    cp.n_threads       = 4;
    cp.n_threads_batch = 4;
    cp.flash_attn_type = g_fa;
    if (g_kv_type != GGML_TYPE_F16) {
        // a quantized V cache needs flash attention (no transposed V)
        cp.type_k          = g_kv_type;
        cp.type_v          = g_kv_type;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    }

    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    const uint32_t n_embd  = llama_model_n_embd_inp(model.get());

    test_data data;
    data.n_embd_tokens = 48;

    std::mt19937 rng(42);
    std::uniform_int_distribution<int> dt(0, (int) n_vocab - 1);
    std::normal_distribution<float> dn(0.0f, 0.1f);
    data.tokens.resize(8192);
    for (auto & t : data.tokens) {
        t = dt(rng);
    }
    data.embd.resize((size_t) data.n_embd_tokens*n_embd);
    for (auto & x : data.embd) {
        x = dn(rng);
    }

    // the reference: elastic off
    set_env("LLAMA_KV_ELASTIC", "0");
    llama_context_ptr ctx_ref(llama_init_from_model(model.get(), cp));
    if (!ctx_ref) {
        CHECK(false, "cannot create the reference context");
        return;
    }
    {
        llama_memory_elastic_info in;
        CHECK(!llama_memory_elastic_get(ctx_ref.get(), &in), "the reference context is elastic");
    }
    runner ref(model.get(), ctx_ref.get(), false, data);
    ref.run();

    set_env("LLAMA_KV_ELASTIC", "1");
    llama_context_ptr ctx_el(llama_init_from_model(model.get(), cp));
    set_env("LLAMA_KV_ELASTIC", "0");
    if (!ctx_el) {
        CHECK(false, "cannot create the elastic context");
        return;
    }
    {
        llama_memory_elastic_info in = {};
        CHECK(llama_memory_elastic_get(ctx_el.get(), &in), "the context is not elastic");
        CHECK(in.n_cells == std::min(g_chunk, g_n_ctx), "start: %u cells, expected %u", in.n_cells, std::min(g_chunk, g_n_ctx));
        CHECK(in.n_cells_max == g_n_ctx, "start: max %u cells, expected %u", in.n_cells_max, g_n_ctx);
        CHECK(llama_n_ctx(ctx_el.get()) == g_n_ctx, "n_ctx %u, expected %u", llama_n_ctx(ctx_el.get()), g_n_ctx);
    }
    runner el(model.get(), ctx_el.get(), true, data);
    el.run();

    printf("  elastic: %u grows, %u shrinks\n", el.n_grow, el.n_shrink);
    CHECK(el.n_grow >= 3, "only %u grows", el.n_grow);
    CHECK(el.n_shrink >= 2, "only %u shrinks", el.n_shrink);

    CHECK(el.steps.size() == ref.steps.size(), "%zu steps, the reference has %zu", el.steps.size(), ref.steps.size());

    // see the comment at the top
    const bool exact = g_fa != LLAMA_FLASH_ATTN_TYPE_DISABLED || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU;
    if (!exact) {
        printf("  flash attention off on a GPU: the logits must agree to 1e-5 with the same top tokens\n");
    }
    for (size_t s = 0; s < std::min(el.steps.size(), ref.steps.size()); ++s) {
        const auto & a = ref.steps[s].logits;
        const auto & b = el.steps[s].logits;
        CHECK(a.size() == b.size(), "%s: %zu logits, the reference has %zu", ref.steps[s].name.c_str(), b.size(), a.size());
        if (a.size() != b.size()) {
            continue;
        }
        size_t n_diff = 0;
        size_t n_top  = 0;
        double max_diff = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            if (a[i] != b[i]) {
                ++n_diff;
                max_diff = std::max(max_diff, (double) std::fabs(a[i] - b[i]));
            }
        }
        for (size_t r = 0; r < a.size()/n_vocab; ++r) {
            const auto ia = std::max_element(a.begin() + r*n_vocab, a.begin() + (r + 1)*n_vocab) - a.begin();
            const auto ib = std::max_element(b.begin() + r*n_vocab, b.begin() + (r + 1)*n_vocab) - b.begin();
            n_top += ia != ib;
        }
        printf("  step %-20s outputs %4zu, top token differs %zu, logits differ %zu, max abs diff %g\n",
                ref.steps[s].name.c_str(), a.size()/n_vocab, n_top, n_diff, max_diff);
        if (exact) {
            CHECK(n_diff == 0, "%s: %zu of %zu logits differ from the reference, max abs diff %g, top token differs in %zu rows",
                    ref.steps[s].name.c_str(), n_diff, a.size(), max_diff, n_top);
        } else {
            CHECK(n_top == 0 && max_diff <= 1e-5, "%s: max abs diff %g, top token differs in %zu rows",
                    ref.steps[s].name.c_str(), max_diff, n_top);
        }
    }
}

int main(int argc, char ** argv) {
    std::vector<std::string> models;
    const char * dev_name = nullptr;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-m") == 0 && i + 1 < argc) {
            models.push_back(argv[++i]);
        } else if (strcmp(argv[i], "-b") == 0 && i + 1 < argc) {
            dev_name = argv[++i];
        } else if (strcmp(argv[i], "-c") == 0 && i + 1 < argc) {
            g_n_ctx = (uint32_t) atoi(argv[++i]);
        } else if (strcmp(argv[i], "--chunk") == 0 && i + 1 < argc) {
            g_chunk = (uint32_t) atoi(argv[++i]);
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
        } else if (strcmp(argv[i], "--fa") == 0 && i + 1 < argc) {
            const char * v = argv[++i];
            if (strcmp(v, "on") == 0) {
                g_fa = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            } else if (strcmp(v, "off") == 0) {
                g_fa = LLAMA_FLASH_ATTN_TYPE_DISABLED;
            } else if (strcmp(v, "auto") == 0) {
                g_fa = LLAMA_FLASH_ATTN_TYPE_AUTO;
            } else {
                fprintf(stderr, "unknown flash attention mode %s\n", v);
                return 1;
            }
        } else {
            fprintf(stderr, "usage: %s -m model.gguf [-m ...] [-b device] [-c n_ctx] [--chunk N] [--kv-type T] [--fa on|off|auto]\n", argv[0]);
            return 1;
        }
    }
    if (models.empty() || g_chunk == 0 || g_chunk % 256 != 0) {
        fprintf(stderr, "usage: %s -m model.gguf [-m ...] [-b device] [-c n_ctx] [--chunk N (a multiple of 256)] [--kv-type T] [--fa on|off|auto]\n", argv[0]);
        return 1;
    }
    if (g_kv_type != GGML_TYPE_F16 && g_fa == LLAMA_FLASH_ATTN_TYPE_DISABLED) {
        fprintf(stderr, "a quantized KV cache needs flash attention\n");
        return 1;
    }

    // one buffer per KV layer, read once before any context exists; the elastic mode is read at each context creation
    set_env("LLAMA_KV_PAGING", "1");
    set_env("LLAMA_KV_ELASTIC_CHUNK", std::to_string(g_chunk).c_str());
    set_env("LLAMA_KV_ELASTIC_MIN_FREE_MIB", "0");

    // created and removed by check_refusal
    g_min_free_file = (std::filesystem::temp_directory_path() / ("test-kv-elastic-min-free-" + std::to_string(std::random_device{}()))).string();
    set_env("LLAMA_KV_ELASTIC_MIN_FREE_FILE", g_min_free_file.c_str());

    llama_backend_init();
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level >= GGML_LOG_LEVEL_WARN || strstr(text, "elastic KV") || getenv("TEST_ELASTIC_VERBOSE")) {
            fputs(text, stderr);
        }
    }, nullptr);

    ggml_backend_dev_t dev = pick_device(dev_name);
    if (!dev) {
        fprintf(stderr, "unknown device\n");
        return 1;
    }

    for (const auto & m : models) {
        test_model(m, dev);
    }

    llama_backend_free();

    std::remove(g_min_free_file.c_str());

    printf("%s: %d failure(s)\n", g_failures == 0 ? "OK" : "FAILED", g_failures);
    return g_failures == 0 ? 0 : 1;
}
