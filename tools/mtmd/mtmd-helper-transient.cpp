// transient vision: the projector is loaded only for an encode, see mtmd_helper_transient_init() in mtmd-helper.h

#include "mtmd.h"
#include "mtmd-helper.h"
#include "mtmd-helper-common.h"
#include "llama.h"
#include "ggml-backend.h"
#include "../src/llama-ext.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <string>

static constexpr double MiB = 1024.0*1024.0;

size_t mtmd_helper_memory_available(ggml_backend_dev_t dev) {
    size_t res = SIZE_MAX;

    if (dev != nullptr) {
        size_t free = 0, total = 0;
        ggml_backend_dev_memory(dev, &free, &total);
        res = free;
    }

#if defined(__linux__)
    // one memory pool for CPU and GPU on unified-memory boards: the device budget alone misses what the CPU side uses
    if (const size_t avail = llama_get_memory_available()) {
        res = std::min(res, avail);
    }
#endif

    if (res == SIZE_MAX) {
        // no device and no MemAvailable: what the CPU device reports
        ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        size_t free = 0, total = 0;
        if (cpu) {
            ggml_backend_dev_memory(cpu, &free, &total);
        }
        res = free;
    }

    return res;
}

struct mtmd_helper_transient {
    llama_context * lctx = nullptr;
    const llama_model * model = nullptr;

    std::string         mmproj_path;
    std::string         media_marker;
    std::string         spill_dir;
    mtmd_context_params mparams = {};
    ggml_backend_dev_t  dev = nullptr; // the device of the projector, nullptr: CPU

    size_t est    = 0; // projector weights + compute
    size_t margin = 0;

    size_t (*mem_available_cb)(ggml_backend_dev_t, void *) = nullptr;
    void * mem_available_ud = nullptr;

    size_t available() const {
        return mem_available_cb ? mem_available_cb(dev, mem_available_ud) : mtmd_helper_memory_available(dev);
    }

    mtmd_context * ctx = nullptr; // the full context, only between acquire and release

    // page out until bytes_needed more are free; returns 0 on success, 1 if not possible, -1 on error
    int32_t transient_page_out(size_t bytes) {
        llama_memory_page_params p = llama_memory_page_default_params();
        p.bytes_needed = bytes;
        p.spill_dir    = spill_dir.empty() ? nullptr : spill_dir.c_str();
        llama_memory_page_stats st = {};
        const int32_t r = llama_memory_page_out(lctx, &p, &st);
        LOG_INF("%s: need %.2f MiB: ret %d, resident %.2f -> %.2f MiB, on disk %.2f MiB, %d compact, %d spilled, %.1f ms\n",
                __func__, bytes/MiB, r, st.bytes_resident_before/MiB, st.bytes_resident_after/MiB, st.bytes_spilled/MiB,
                st.n_compact, st.n_spilled, st.t_ms);
        return r;
    }

    // returns 0 on success
    int32_t transient_page_in() {
        if (!llama_memory_is_paged(lctx)) {
            return 0;
        }
        for (int attempt = 0; attempt < 2; ++attempt) {
            llama_memory_page_stats st = {};
            if (llama_memory_page_in(lctx, &st) == 0) {
                LOG_INF("%s: resident %.2f -> %.2f MiB in %.1f ms\n", __func__,
                        st.bytes_resident_before/MiB, st.bytes_resident_after/MiB, st.t_ms);
                return 0;
            }
        }
        LOG_ERR("%s: cannot restore the LLM memory, it stays paged out (the data is safe)\n", __func__);
        return -1;
    }
};

struct mtmd_helper_transient_params mtmd_helper_transient_params_default(void) {
    mtmd_helper_transient_params res;
    res.mmproj_path  = nullptr;
    res.mparams      = mtmd_context_params_default();
    res.spill_dir    = nullptr;
    res.margin_bytes = 512u*1024*1024;
    res.mem_available           = nullptr;
    res.mem_available_user_data = nullptr;
    return res;
}

mtmd_helper_transient * mtmd_helper_transient_init(const llama_model * model, llama_context * lctx,
        const mtmd_helper_transient_params * params) {
    if (!model || !lctx || !params || !params->mmproj_path) {
        LOG_ERR("%s: invalid arguments\n", __func__);
        return nullptr;
    }

    auto * tv = new mtmd_helper_transient();
    tv->lctx         = lctx;
    tv->model        = model;
    tv->mmproj_path  = params->mmproj_path;
    tv->media_marker = params->mparams.media_marker ? params->mparams.media_marker : mtmd_default_marker();
    tv->spill_dir    = params->spill_dir ? params->spill_dir : "";
    tv->mparams      = params->mparams;
    tv->margin       = params->margin_bytes;
    tv->mem_available_cb = params->mem_available;
    tv->mem_available_ud = params->mem_available_user_data;

    // the caller's pointers may not outlive this call
    tv->mparams.media_marker                = tv->media_marker.c_str();
    tv->mparams.progress_callback           = nullptr;
    tv->mparams.progress_callback_user_data = nullptr;

    if (tv->mparams.use_gpu) {
        tv->dev = tv->mparams.device;
        if (!tv->dev) {
            tv->dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        }
        if (!tv->dev) {
            tv->dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
        }
    }

    // measured without any allocation; the warmup graph gives the compute buffer
    mtmd_context_params mp = tv->mparams;
    mp.warmup = true;
    const mtmd_memory_usage usage = mtmd_get_memory_usage(tv->mmproj_path.c_str(), mp);
    for (const auto & [d, size] : usage.backend_mem_usage) {
        tv->est += size;
    }
    if (tv->est == 0) {
        LOG_ERR("%s: cannot estimate the memory of the projector %s\n", __func__, tv->mmproj_path.c_str());
        delete tv;
        return nullptr;
    }

    LOG_INF("%s: transient vision: projector %.2f MiB + margin %.2f MiB on %s, spill dir: %s\n", __func__,
            tv->est/MiB, tv->margin/MiB, tv->dev ? ggml_backend_dev_name(tv->dev) : "CPU",
            tv->spill_dir.empty() ? "(none, the unused KV tail only)" : tv->spill_dir.c_str());

    return tv;
}

void mtmd_helper_transient_free(mtmd_helper_transient * tv) {
    if (!tv) {
        return;
    }
    if (tv->ctx) {
        mtmd_helper_transient_release(tv);
    }
    delete tv;
}

size_t mtmd_helper_transient_bytes_needed(const mtmd_helper_transient * tv) {
    return tv->est + tv->margin;
}

mtmd_context * mtmd_helper_transient_acquire(mtmd_helper_transient * tv) {
    if (tv->ctx) {
        return tv->ctx;
    }

    const int64_t t_start = ggml_time_us();
    const size_t  need    = tv->est + tv->margin;

    // two rounds: the reported free memory can grow by less than the released bytes (alignment, driver caching)
    size_t avail = tv->available();
    for (int round = 0; round < 2 && avail < need; ++round) {
        const int32_t r = tv->transient_page_out(need - avail);
        if (r != 0) {
            LOG_ERR("%s: not enough memory for the projector: need %.2f MiB, available %.2f MiB, %s\n", __func__,
                    need/MiB, avail/MiB, r == 1 ? "the LLM memory cannot release the rest" : "paging out failed");
            tv->transient_page_in();
            return nullptr;
        }
        avail = tv->available();
    }
    if (avail < need) {
        LOG_ERR("%s: not enough memory for the projector after paging out: need %.2f MiB, available %.2f MiB\n", __func__,
                need/MiB, avail/MiB);
        tv->transient_page_in();
        return nullptr;
    }

    tv->ctx = mtmd_init_from_file(tv->mmproj_path.c_str(), tv->model, tv->mparams);
    if (!tv->ctx) {
        LOG_ERR("%s: cannot load the projector %s\n", __func__, tv->mmproj_path.c_str());
        tv->transient_page_in();
        return nullptr;
    }

    LOG_INF("%s: projector loaded in %.1f ms (available before the load %.2f MiB, need %.2f MiB)\n", __func__,
            (ggml_time_us() - t_start)/1000.0, avail/MiB, need/MiB);

    return tv->ctx;
}

int32_t mtmd_helper_transient_release(mtmd_helper_transient * tv) {
    if (tv->ctx) {
        mtmd_free(tv->ctx);
        tv->ctx = nullptr;
        LOG_INF("%s: projector freed\n", __func__);
    }
    return tv->transient_page_in();
}
