#include "llama-memory-elastic.h"

#include "llama-ext.h"

#include "llama-impl.h"
#include "llama-kv-cache.h"

#include "ggml.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <limits>

// n_kv is padded to this many cells, see llama_kv_cache::get_n_kv
static constexpr uint32_t LLAMA_KV_ELASTIC_PAD = 256;

static uint32_t llama_kv_elastic_round_up(uint64_t n, uint32_t m) {
    return (uint32_t) std::min<uint64_t>(((n + m - 1)/m)*m, std::numeric_limits<uint32_t>::max());
}

static double llama_kv_elastic_mib(size_t n) {
    return n/1024.0/1024.0;
}

llama_memory_elastic::llama_memory_elastic(llama_memory_i & mem, uint32_t n_chunk, size_t min_free, std::function<void()> before_resize) :
    n_chunk(n_chunk), min_free(min_free), min_free_file(min_free_file_from_env()), before_resize(std::move(before_resize)) {
    mem.elastic_caches(caches);

    if (caches.empty()) {
        return;
    }

    n_min = caches[0]->get_size();

    for (auto * c : caches) {
        GGML_ASSERT(c->get_size() == n_min && c->get_size_max() == caches[0]->get_size_max());

        c->elastic_set_grow_cb([this](uint32_t n) {
            return grow(n);
        });
    }

    // the device of the KV buffers, for the free memory where /proc/meminfo is missing
    for (const auto & [buft, size] : caches[0]->memory_breakdown()) {
        if (ggml_backend_buft_get_device(buft)) {
            dev = ggml_backend_buft_get_device(buft);
            break;
        }
    }
    if (!dev) {
        dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    }

    const size_t min_free_cur = min_free_now();

    LLAMA_LOG_INFO("%s: elastic KV: %u of %u cells, chunk %u cells, %.2f MiB per chunk, min free %.2f MiB, free %.2f MiB\n", __func__,
            n_min, caches[0]->get_size_max(), n_chunk, llama_kv_elastic_mib((size_t) n_chunk*bytes_per_cell()),
            llama_kv_elastic_mib(min_free_cur), llama_kv_elastic_mib(mem_free()));
}

llama_memory_elastic::~llama_memory_elastic() {
    for (auto * c : caches) {
        c->elastic_set_grow_cb(nullptr);
    }
}

bool llama_memory_elastic::requested() {
    const char * env = getenv("LLAMA_KV_ELASTIC");

    return env && atoi(env) != 0;
}

uint32_t llama_memory_elastic::chunk_from_env() {
    uint32_t res = 8192;

    const char * env = getenv("LLAMA_KV_ELASTIC_CHUNK");
    if (env && atoll(env) > 0) {
        res = (uint32_t) std::min<long long>(atoll(env), std::numeric_limits<uint32_t>::max()/2);
    }

    return llama_kv_elastic_round_up(res, LLAMA_KV_ELASTIC_PAD);
}

size_t llama_memory_elastic::min_free_from_env() {
    size_t res = 512;

    const char * env = getenv("LLAMA_KV_ELASTIC_MIN_FREE_MIB");
    if (env && atoll(env) >= 0) {
        res = (size_t) atoll(env);
    }

    return res*1024*1024;
}

std::string llama_memory_elastic::min_free_file_from_env() {
    const char * env = getenv("LLAMA_KV_ELASTIC_MIN_FREE_FILE");

    return env ? env : "";
}

size_t llama_memory_elastic::min_free_now() const {
    if (min_free_file.empty()) {
        return min_free;
    }

    // one decimal number of MiB, optionally followed by white space; a valid value is a multiple of 1 MiB, so it is
    // never one of these two
    const size_t unreadable = SIZE_MAX;
    const size_t invalid    = SIZE_MAX - 1;

    size_t res = unreadable;
    if (FILE * f = fopen(min_free_file.c_str(), "r")) {
        char buf[32] = {};
        const size_t n = fread(buf, 1, sizeof(buf) - 1, f);
        fclose(f);

        res = invalid;
        char * end = nullptr;
        errno = 0;
        const long long mib = n > 0 ? strtoll(buf, &end, 10) : -1;
        if (n > 0 && errno == 0 && end != buf && mib >= 0 && (unsigned long long) mib <= SIZE_MAX/(1024*1024)) {
            while (*end == ' ' || *end == '\t' || *end == '\n' || *end == '\r') {
                ++end;
            }
            if (*end == '\0') {
                res = (size_t) mib*1024*1024;
            }
        }
    }

    if (!min_free_file_read || res != min_free_file_last) {
        if (res == unreadable) {
            LLAMA_LOG_INFO("%s: elastic KV: cannot read %s, min free %.2f MiB\n", __func__, min_free_file.c_str(), llama_kv_elastic_mib(min_free));
        } else if (res == invalid) {
            LLAMA_LOG_INFO("%s: elastic KV: no valid number in %s, min free %.2f MiB\n", __func__, min_free_file.c_str(), llama_kv_elastic_mib(min_free));
        } else {
            LLAMA_LOG_INFO("%s: elastic KV: min free %.2f MiB from %s\n", __func__, llama_kv_elastic_mib(res), min_free_file.c_str());
        }
        min_free_file_read = true;
        min_free_file_last = res;
    }

    return res == unreadable || res == invalid ? min_free : res;
}

size_t llama_memory_elastic::mem_free() const {
#if defined(__linux__)
    // MemAvailable counts the memory that can be used without swapping, page cache included; 0: unknown
    if (const size_t avail = llama_get_memory_available()) {
        return avail;
    }
#endif
    size_t free  = 0;
    size_t total = 0;
    if (dev) {
        ggml_backend_dev_memory(dev, &free, &total);
    }
    return free;
}

size_t llama_memory_elastic::bytes() const {
    size_t res = 0;
    for (const auto * c : caches) {
        res += c->elastic_bytes();
    }
    return res;
}

size_t llama_memory_elastic::bytes_per_cell() const {
    size_t res = 0;
    for (const auto * c : caches) {
        res += c->elastic_bytes_per_cell();
    }
    return res;
}

uint32_t llama_memory_elastic::used() const {
    uint32_t res = 0;
    for (const auto * c : caches) {
        res = std::max(res, c->elastic_used());
    }
    return res;
}

void llama_memory_elastic::get_info(llama_memory_elastic_info & res) const {
    res = {};

    if (caches.empty()) {
        return;
    }

    const uint32_t n_cur = caches[0]->get_size();
    const uint32_t n_max = caches[0]->get_size_max();

    const size_t bpc          = std::max<size_t>(1, bytes_per_cell());
    const size_t free         = mem_free();
    const size_t min_free_cur = min_free_now();

    // the capacity a growth can reach now: whole padding steps that keep the threshold
    uint64_t fit = n_cur + (free > min_free_cur ? (free - min_free_cur)/bpc : 0);
    if (fit < n_max) {
        fit = std::max<uint64_t>(n_cur, fit/LLAMA_KV_ELASTIC_PAD*LLAMA_KV_ELASTIC_PAD);
    }

    res.n_cells        = n_cur;
    res.n_cells_max    = n_max;
    res.n_cells_min    = n_min;
    res.n_cells_used   = used();
    res.n_cells_fit    = (uint32_t) std::min<uint64_t>(fit, n_max);
    res.n_chunk        = n_chunk;
    res.bytes          = bytes();
    res.bytes_per_cell = bytes_per_cell();
    res.bytes_free     = free;
    res.bytes_min_free = min_free_cur;
}

bool llama_memory_elastic::grow(uint32_t n) {
    if (caches.empty()) {
        return false;
    }

    const uint32_t n_cur = caches[0]->get_size();
    const uint32_t n_max = caches[0]->get_size_max();

    n = std::min(n, n_max);
    if (n <= n_cur) {
        return true;
    }

    const size_t bpc          = bytes_per_cell();
    const size_t free         = mem_free();
    const size_t min_free_cur = min_free_now();

    auto fits = [&](uint32_t target) {
        return free >= (size_t) (target - n_cur)*bpc + min_free_cur;
    };

    // a whole chunk if the memory allows, else only what is needed
    uint32_t target = std::min(n_max, llama_kv_elastic_round_up(n, n_chunk));
    if (!fits(target)) {
        target = std::min(n_max, llama_kv_elastic_round_up(n, LLAMA_KV_ELASTIC_PAD));
    }

    if (!fits(target)) {
        LLAMA_LOG_WARN("%s: elastic KV: cannot grow %u -> %u cells: needs %.2f MiB, free %.2f MiB, min free %.2f MiB\n", __func__,
                n_cur, target, llama_kv_elastic_mib((size_t) (target - n_cur)*bpc), llama_kv_elastic_mib(free), llama_kv_elastic_mib(min_free_cur));
        return false;
    }

    return resize(target, "grow");
}

int32_t llama_memory_elastic::shrink(bool force) {
    if (caches.empty()) {
        return 0;
    }

    const uint32_t n_cur = caches[0]->get_size();
    const uint32_t n_max = caches[0]->get_size_max();

    uint32_t used_max_p1 = 0;
    for (const auto * c : caches) {
        used_max_p1 = std::max(used_max_p1, c->elastic_used_max_p1());
    }

    // keep one chunk of room, and never drop a live cell
    uint32_t target = std::max({
        n_min,
        llama_kv_elastic_round_up(used(), n_chunk) + n_chunk,
        llama_kv_elastic_round_up(used_max_p1, LLAMA_KV_ELASTIC_PAD),
    });
    target = std::min(target, n_max);

    if (target >= n_cur) {
        return 0;
    }

    if (!force && mem_free() >= min_free_now()) {
        return 0;
    }

    return resize(target, "shrink") ? 0 : -1;
}

bool llama_memory_elastic::consistent() const {
    for (const auto * c : caches) {
        if (!c->elastic_consistent() || c->get_size() != caches[0]->get_size()) {
            return false;
        }
    }
    return true;
}

bool llama_memory_elastic::repair() {
    if (consistent()) {
        return true;
    }

    // the smallest capacity holds all live cells: the caches hold the same cells
    uint32_t n = std::numeric_limits<uint32_t>::max();
    for (const auto * c : caches) {
        n = std::min(n, c->get_size());
    }

    before_resize();

    for (auto * c : caches) {
        c->elastic_resize(n);
    }

    const bool res = consistent();

    LLAMA_LOG_WARN("%s: elastic KV: repair to %u cells %s\n", __func__, n, res ? "done" : "failed");

    return res;
}

void llama_memory_elastic::reserve(bool full) {
    for (auto * c : caches) {
        c->elastic_reserve(full);
    }
}

bool llama_memory_elastic::resize(uint32_t n, const char * what) {
    const uint32_t n_old     = caches[0]->get_size();
    const size_t   bytes_old = bytes();

    const int64_t t_start_us = ggml_time_us();

    before_resize();

    // the wait for a graph that is still running is not part of the resize
    const int64_t t_ready_us = ggml_time_us();

    for (size_t i = 0; i < caches.size(); ++i) {
        if (!caches[i]->elastic_resize(n)) {
            // the caches hold the same cells, so they go back together
            for (size_t j = 0; j < i; ++j) {
                caches[j]->elastic_resize(n_old);
            }

            LLAMA_LOG_WARN("%s: elastic KV: %s %u -> %u cells failed, free %.2f MiB%s\n", __func__, what, n_old, n,
                    llama_kv_elastic_mib(mem_free()), consistent() ? "" : ", the buffers are not consistent");

            return false;
        }
    }

    LLAMA_LOG_INFO("%s: elastic KV: %s %u -> %u cells, %.2f -> %.2f MiB, free %.2f MiB, %.2f ms (after %.2f ms of wait for the running graph)\n", __func__,
            what, n_old, n, llama_kv_elastic_mib(bytes_old), llama_kv_elastic_mib(bytes()), llama_kv_elastic_mib(mem_free()),
            (ggml_time_us() - t_ready_us)/1000.0, (t_ready_us - t_start_us)/1000.0);

    return true;
}
