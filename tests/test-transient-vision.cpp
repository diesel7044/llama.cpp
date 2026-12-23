// Tests for transient vision: mtmd_init_from_file_meta() and mtmd_helper_transient_*().
//
// A tiny random llava-style projector is written for the text model under test. Then:
//  1. a metadata-only context tokenizes exactly like a full context (same chunks, ids, token counts) and cannot encode
//  2. mtmd_get_memory_usage() measures weights and compute without allocating them
//  3. reference: a resident projector encodes the image; the text model decodes a prompt, the image and a few tokens
//  4. transient: the same session, but the projector is loaded by mtmd_helper_transient_acquire() with a margin that
//     forces the KV cache to page out (tails compacted, live blocks spilled), the image chunk of the metadata-only
//     context is encoded, the projector freed and the memory paged in; embeddings and logits must equal the reference
//     bit for bit (no prefill, no lost KV)
//  5. refusal: a need that no page out can meet; acquire fails, the memory is restored, the session goes on with
//     logits equal to the reference
//
// usage: test-transient-vision -m model.gguf [-m ...] [-b device] [-c n_ctx] [--spill-dir DIR] [--kv-type T]
//        test-transient-vision -m model.gguf --write-mmproj PATH   (only write the projector for that model)

#include "llama.h"
#include "llama-cpp.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#endif

static int g_failures = 0;
static uint32_t g_n_ctx = 8192;
static ggml_type g_kv_type = GGML_TYPE_F16;

#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s: ", __FILE__, __LINE__, #cond); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
        ++g_failures; \
    } \
} while (0)

// a llava (mlp projector) vision encoder: 64x64 image, 16x16 patches -> 16 tokens of n_embd_text
static bool write_tiny_mmproj(const std::string & path, int n_embd_text) {
    const int E = 64, FF = 128, H = 96, N_LAYER = 2, IMG = 64, PATCH = 16;
    const int n_pos = (IMG/PATCH)*(IMG/PATCH);

    ggml_init_params ip = { 64u*1024*1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) {
        return false;
    }
    gguf_context * g = gguf_init_empty();

    gguf_set_val_str (g, "general.architecture", "clip");
    gguf_set_val_bool(g, "clip.has_vision_encoder", true);
    gguf_set_val_str (g, "clip.projector_type", "mlp");
    gguf_set_val_bool(g, "clip.use_gelu", true);
    gguf_set_val_u32 (g, "clip.vision.embedding_length", E);
    gguf_set_val_u32 (g, "clip.vision.feed_forward_length", FF);
    gguf_set_val_u32 (g, "clip.vision.block_count", N_LAYER);
    gguf_set_val_u32 (g, "clip.vision.projection_dim", n_embd_text);
    gguf_set_val_u32 (g, "clip.vision.attention.head_count", 2);
    gguf_set_val_f32 (g, "clip.vision.attention.layer_norm_epsilon", 1e-6f);
    gguf_set_val_u32 (g, "clip.vision.image_size", IMG);
    gguf_set_val_u32 (g, "clip.vision.patch_size", PATCH);
    const float mean[3] = { 0.5f, 0.5f, 0.5f };
    const float stdv[3] = { 0.5f, 0.5f, 0.5f };
    gguf_set_arr_data(g, "clip.vision.image_mean", GGUF_TYPE_FLOAT32, mean, 3);
    gguf_set_arr_data(g, "clip.vision.image_std",  GGUF_TYPE_FLOAT32, stdv, 3);

    std::mt19937 rng(7);
    std::normal_distribution<float> dn(0.0f, 0.05f);
    auto add = [&](const std::string & name, std::vector<int64_t> ne, float fill = NAN) {
        ggml_tensor * t = ggml_new_tensor(ctx, GGML_TYPE_F32, (int) ne.size(), ne.data());
        ggml_set_name(t, name.c_str());
        float * d = (float *) t->data;
        for (int64_t i = 0; i < ggml_nelements(t); ++i) {
            d[i] = std::isnan(fill) ? dn(rng) : fill;
        }
        gguf_add_tensor(g, t);
    };

    add("v.patch_embd.weight", { PATCH, PATCH, 3, E });
    add("v.position_embd.weight", { E, n_pos });
    for (int il = 0; il < N_LAYER; ++il) {
        const std::string p = "v.blk." + std::to_string(il) + ".";
        add(p + "ln1.weight", { E }, 1.0f);
        add(p + "ln1.bias",   { E }, 0.0f);
        add(p + "ln2.weight", { E }, 1.0f);
        add(p + "ln2.bias",   { E }, 0.0f);
        for (const char * w : { "attn_q", "attn_k", "attn_v", "attn_out" }) {
            add(p + w + ".weight", { E, E });
            add(p + w + ".bias",   { E });
        }
        add(p + "ffn_up.weight",   { E, FF });
        add(p + "ffn_up.bias",     { FF });
        add(p + "ffn_down.weight", { FF, E });
        add(p + "ffn_down.bias",   { E });
    }
    add("mm.0.weight", { E, H });
    add("mm.0.bias",   { H });
    add("mm.2.weight", { H, n_embd_text });
    add("mm.2.bias",   { n_embd_text });

    const bool ok = gguf_write_to_file(g, path.c_str(), false);
    gguf_free(g);
    ggml_free(ctx);
    return ok;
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

static int32_t decode_tokens(llama_context * lctx, const llama_token * tok, uint32_t n, llama_pos & pos) {
    llama_batch_ext_ptr batch(llama_batch_ext_init(lctx));
    for (uint32_t i = 0; i < n; ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch.get(), 0, tok[i]);
        if (idx < 0) {
            return -100;
        }
        const llama_pos p[4] = { pos, pos, pos, 0 };
        llama_batch_ext_set_pos(batch.get(), idx, p);
        llama_batch_ext_set_output_logits(batch.get(), idx, i + 1 == n);
        ++pos;
    }
    return llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
}

struct session {
    std::vector<llama_token> prompt;
    std::vector<llama_token> after;
};

// decodes the prompt, calls between(lctx) which returns the image embeddings (empty: stop), decodes the image and
// the tokens after it one by one; returns the logits of every output after the image
template <typename F>
static std::vector<float> run_session(llama_model * model, llama_context * lctx, mtmd_context * meta,
        const mtmd_input_chunk * img, const session & s, F && between) {
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    llama_pos pos = 0;
    std::vector<float> res;

    for (size_t i = 0; i < s.prompt.size(); i += 256) {
        const uint32_t n = (uint32_t) std::min<size_t>(256, s.prompt.size() - i);
        if (decode_tokens(lctx, &s.prompt[i], n, pos) != 0) {
            CHECK(false, "prompt decode failed");
            return {};
        }
    }

    std::vector<float> embd = between(lctx);
    if (embd.empty()) {
        return {};
    }

    llama_pos new_pos = pos;
    if (mtmd_helper_decode_image_chunk(meta, lctx, img, embd.data(), pos, 0, (int32_t) llama_n_batch(lctx), &new_pos, nullptr, nullptr) != 0) {
        CHECK(false, "image decode failed");
        return {};
    }
    pos = new_pos;
    for (llama_token t : s.after) {
        if (decode_tokens(lctx, &t, 1, pos) != 0) {
            CHECK(false, "decode after the image failed");
            return {};
        }
        const float * l = llama_get_logits_ith(lctx, -1);
        res.insert(res.end(), l, l + n_vocab);
    }
    return res;
}

static void compare(const char * tag, const std::vector<float> & out, const std::vector<float> & ref) {
    CHECK(out.size() == ref.size(), "%s: %zu values, reference has %zu", tag, out.size(), ref.size());
    if (out.size() != ref.size()) {
        return;
    }
    size_t n_diff = 0;
    double max_diff = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (out[i] != ref[i]) {
            ++n_diff;
            max_diff = std::max(max_diff, (double) std::fabs(out[i] - ref[i]));
        }
    }
    CHECK(n_diff == 0, "%s: %zu of %zu values differ from the reference, max abs diff %g", tag, n_diff, ref.size(), max_diff);
    printf("  %s: %s (%zu values)\n", tag, n_diff == 0 ? "identical" : "DIFFER", ref.size());
}

// simulated memory budget for the transient helper: `want` bytes short of `need` until the memory is paged out
struct sim_budget {
    llama_context * lctx;
    size_t          need;
    size_t          want;
};

static size_t sim_available(ggml_backend_dev_t /*dev*/, void * user_data) {
    const sim_budget * b = (const sim_budget *) user_data;
    if (llama_memory_is_paged(b->lctx)) {
        return b->need;
    }
    return b->need > b->want ? b->need - b->want : 0;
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
    const int n_embd = llama_model_n_embd_inp(model.get());

#ifndef _WIN32
    const std::string mmproj = dir + "/test-transient-vision-" + std::to_string((long) getpid()) + ".gguf";
#else
    const std::string mmproj = dir + "/test-transient-vision.gguf";
#endif
    if (!write_tiny_mmproj(mmproj, n_embd)) {
        CHECK(false, "cannot write %s", mmproj.c_str());
        return;
    }

    const bool gpu = ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU;
    mtmd_context_params mparams = mtmd_context_params_default();
    mparams.use_gpu       = gpu;
    mparams.device        = gpu ? dev : nullptr;
    mparams.print_timings = false;
    mparams.n_threads     = 4;
    mparams.warmup        = true;

    // 2. measured without allocation
    {
        const mtmd_memory_usage usage = mtmd_get_memory_usage(mmproj.c_str(), mparams);
        size_t total = 0;
        for (const auto & [d, size] : usage.backend_mem_usage) {
            total += size;
        }
        printf("  projector estimate %.3f MiB\n", total/1048576.0);
        CHECK(total > 0, "mtmd_get_memory_usage returned nothing");
    }

    // 1. metadata only vs full
    mtmd_context_params mparams_meta = mparams;
    mparams_meta.warmup = false;
    mtmd::context_ptr meta(mtmd_init_from_file_meta(mmproj.c_str(), model.get(), mparams_meta));
    mtmd::context_ptr full(mtmd_init_from_file(mmproj.c_str(), model.get(), mparams));
    CHECK(meta && full, "cannot create the projector contexts");
    if (!meta || !full) {
        std::filesystem::remove(mmproj);
        return;
    }
    CHECK(mtmd_is_meta(meta.get()) && !mtmd_is_meta(full.get()), "mtmd_is_meta is wrong");
    CHECK(mtmd_support_vision(meta.get()), "the metadata-only context has no vision");

    std::vector<unsigned char> rgb(96*80*3);
    for (size_t i = 0; i < rgb.size(); ++i) {
        rgb[i] = (unsigned char) ((i*37 + i/3) & 0xff);
    }
    mtmd::bitmap bmp(mtmd_bitmap_init(96, 80, rgb.data()));
    const std::string text = std::string("look: ") + mtmd_default_marker() + " what is it?";
    mtmd_input_text it = { text.c_str(), text.size(), false, true };
    const mtmd_bitmap * bmps[1] = { bmp.ptr.get() };

    mtmd::input_chunks ch_meta(mtmd_input_chunks_init());
    mtmd::input_chunks ch_full(mtmd_input_chunks_init());
    CHECK(mtmd_tokenize(meta.get(), ch_meta.ptr.get(), &it, bmps, 1) == 0, "meta tokenize failed");
    CHECK(mtmd_tokenize(full.get(), ch_full.ptr.get(), &it, bmps, 1) == 0, "full tokenize failed");
    const size_t n_ch = mtmd_input_chunks_size(ch_meta.ptr.get());
    CHECK(n_ch == mtmd_input_chunks_size(ch_full.ptr.get()), "chunk counts differ");
    const mtmd_input_chunk * img = nullptr;
    for (size_t i = 0; i < n_ch && i < mtmd_input_chunks_size(ch_full.ptr.get()); ++i) {
        auto a = mtmd_input_chunks_get(ch_meta.ptr.get(), i);
        auto b = mtmd_input_chunks_get(ch_full.ptr.get(), i);
        CHECK(mtmd_input_chunk_get_type(a) == mtmd_input_chunk_get_type(b), "chunk %zu: types differ", i);
        CHECK(mtmd_input_chunk_get_n_tokens(a) == mtmd_input_chunk_get_n_tokens(b), "chunk %zu: token counts differ", i);
        CHECK(mtmd_input_chunk_get_n_pos(a) == mtmd_input_chunk_get_n_pos(b), "chunk %zu: positions differ", i);
        if (mtmd_input_chunk_get_type(a) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
            CHECK(strcmp(mtmd_input_chunk_get_id(a), mtmd_input_chunk_get_id(b)) == 0, "chunk %zu: ids differ", i);
            img = a;
        }
    }
    CHECK(img != nullptr, "no image chunk");
    if (!img) {
        std::filesystem::remove(mmproj);
        return;
    }
    const size_t n_img = mtmd_input_chunk_get_n_tokens(img);
    printf("  image chunk: %zu tokens\n", n_img);
    CHECK(mtmd_encode_chunk(meta.get(), img) != 0, "the metadata-only context encoded");

    // 3. reference embeddings from the resident projector, for the chunk of the metadata-only context
    std::vector<float> embd_ref;
    CHECK(mtmd_encode_chunk(full.get(), img) == 0, "resident encode failed");
    {
        const float * e = mtmd_get_output_embd(full.get());
        embd_ref.assign(e, e + n_img*n_embd);
    }
    full.reset();

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = g_n_ctx;
    cp.n_batch         = 512;
    cp.n_ubatch        = 128;
    cp.n_threads       = 4;
    cp.n_threads_batch = 4;
    if (g_kv_type != GGML_TYPE_F16) {
        cp.type_k          = g_kv_type;
        cp.type_v          = g_kv_type;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    }

    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    session s;
    {
        std::mt19937 rng(42);
        std::uniform_int_distribution<int> dt(0, (int) n_vocab - 1);
        // a short session in a large context: big unused KV tails, a quick prefill also on the CPU
        s.prompt.resize(std::min<uint32_t>(g_n_ctx/2, 2048));
        s.after.resize(6);
        for (auto & t : s.prompt) { t = dt(rng); }
        for (auto & t : s.after)  { t = dt(rng); }
    }

    std::vector<float> ref;
    {
        llama_context_ptr lctx(llama_init_from_model(model.get(), cp));
        ref = run_session(model.get(), lctx.get(), meta.get(), img, s, [&](llama_context *) { return embd_ref; });
        CHECK(!ref.empty(), "reference session failed");
    }

    mtmd_helper_transient_params tp = mtmd_helper_transient_params_default();
    tp.mmproj_path = mmproj.c_str();
    tp.mparams     = mparams;
    tp.spill_dir   = dir.c_str();

    // 4. transient with a forced page out
    // The real available memory moves with every other process on the machine, so a margin derived from it is
    // not deterministic. The helper gets a simulated budget instead: short by exactly `want` bytes until the memory
    // is paged out, enough afterwards. The real release of device memory is checked by test-memory-paging.
    {
        llama_context_ptr lctx(llama_init_from_model(model.get(), cp));
        bool paged = false;
        std::vector<float> embd_tv;
        const std::vector<float> out = run_session(model.get(), lctx.get(), meta.get(), img, s, [&](llama_context * c) -> std::vector<float> {
            // the KV sizes, from a tail-only cycle
            llama_memory_page_stats st = {};
            llama_memory_page_params pp = llama_memory_page_default_params();
            if (llama_memory_page_out(c, &pp, &st) != 0 || llama_memory_page_in(c, nullptr) != 0) {
                CHECK(false, "measure cycle failed");
                return {};
            }
            const size_t tail = st.bytes_resident_before - st.bytes_resident_after;
            const size_t live = st.bytes_live;
            printf("  KV resident %.3f MiB, live %.3f MiB\n", st.bytes_resident_before/1048576.0, live/1048576.0);

            // all tails and half of the live data: compaction and spill
            sim_budget budget = { c, 0, tail + live/2 };
            tp.margin_bytes            = 0;
            tp.mem_available           = sim_available;
            tp.mem_available_user_data = &budget;

            mtmd_helper_transient * tv = mtmd_helper_transient_init(model.get(), c, &tp);
            CHECK(tv != nullptr, "transient init failed");
            if (!tv) {
                return {};
            }
            budget.need = mtmd_helper_transient_bytes_needed(tv);
            mtmd_context * fc = mtmd_helper_transient_acquire(tv);
            CHECK(fc != nullptr, "transient acquire failed");
            paged = llama_memory_is_paged(c);
            if (fc) {
                if (paged) {
                    // nothing may decode into the released buffers; the refused decode changes no state
                    llama_pos p0 = 1 << 20;
                    const llama_token t0 = s.after[0];
                    CHECK(decode_tokens(c, &t0, 1, p0) != 0, "a decode succeeded while the memory was paged out");
                }
                CHECK(mtmd_encode_chunk(fc, img) == 0, "transient encode failed");
                const float * e = mtmd_get_output_embd(fc);
                embd_tv.assign(e, e + n_img*n_embd);
            }
            CHECK(mtmd_helper_transient_release(tv) == 0, "transient release failed");
            CHECK(!llama_memory_is_paged(c), "the memory is still paged after the release");
            mtmd_helper_transient_free(tv);
            tp.mem_available           = nullptr;
            tp.mem_available_user_data = nullptr;
            return embd_tv;
        });
        CHECK(paged, "the simulated budget did not page the memory out");
        printf("  transient: memory paged out during the encode: %s\n", paged ? "yes" : "no");
        compare("transient embeddings", embd_tv, embd_ref);
        compare("transient logits", out, ref);
    }

    // 5. refusal: nothing can free that much; the session must go on unchanged
    {
        llama_context_ptr lctx(llama_init_from_model(model.get(), cp));
        tp.margin_bytes = SIZE_MAX/4;
        const std::vector<float> out = run_session(model.get(), lctx.get(), meta.get(), img, s, [&](llama_context * c) -> std::vector<float> {
            mtmd_helper_transient * tv = mtmd_helper_transient_init(model.get(), c, &tp);
            CHECK(tv != nullptr, "transient init failed");
            if (!tv) {
                return {};
            }
            mtmd_context * fc = mtmd_helper_transient_acquire(tv);
            CHECK(fc == nullptr, "acquire succeeded with an impossible need");
            CHECK(!llama_memory_is_paged(c), "the memory is paged after a refused acquire");
            mtmd_helper_transient_free(tv);
            return embd_ref;
        });
        compare("refused acquire, logits", out, ref);
    }

    meta.reset();
    std::filesystem::remove(mmproj);
}

int main(int argc, char ** argv) {
    std::vector<std::string> models;
    const char * dev_name = nullptr;
    std::string dir = std::filesystem::temp_directory_path().string();
    std::string write_path;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-m") == 0 && i + 1 < argc) {
            models.push_back(argv[++i]);
        } else if (strcmp(argv[i], "-b") == 0 && i + 1 < argc) {
            dev_name = argv[++i];
        } else if (strcmp(argv[i], "-c") == 0 && i + 1 < argc) {
            g_n_ctx = (uint32_t) atoi(argv[++i]);
        } else if (strcmp(argv[i], "--spill-dir") == 0 && i + 1 < argc) {
            dir = argv[++i];
        } else if (strcmp(argv[i], "--write-mmproj") == 0 && i + 1 < argc) {
            write_path = argv[++i];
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
            models.clear();
            break;
        }
    }
    if (models.empty()) {
        fprintf(stderr, "usage: %s -m model.gguf [-m ...] [-b device] [-c n_ctx] [--spill-dir DIR] [--kv-type T] [--write-mmproj PATH]\n", argv[0]);
        return 1;
    }

    llama_backend_init();
    auto quiet = [](ggml_log_level level, const char * text, void *) {
        if (level >= GGML_LOG_LEVEL_WARN || getenv("TEST_TRANSIENT_VERBOSE")) {
            fputs(text, stderr);
        }
    };
    llama_log_set(quiet, nullptr);
    mtmd_helper_log_set(quiet, nullptr); // also sets the mtmd log

    if (!write_path.empty()) {
        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        llama_model_ptr model(llama_model_load_from_file(models[0].c_str(), mp));
        const bool ok = model && write_tiny_mmproj(write_path, llama_model_n_embd_inp(model.get()));
        printf("%s %s\n", ok ? "wrote" : "FAILED to write", write_path.c_str());
        llama_backend_free();
        return ok ? 0 : 1;
    }

    ggml_backend_dev_t dev = pick_device(dev_name);
    if (!dev) {
        fprintf(stderr, "unknown device\n");
        return 1;
    }

    for (const auto & m : models) {
        test_model(m, dev, dir);
    }

    llama_backend_free();

    printf("%s: %d failure(s)\n", g_failures == 0 ? "OK" : "FAILED", g_failures);
    return g_failures == 0 ? 0 : 1;
}
