#pragma once

#include "llama.h"
#include "llama-memory.h"

#include "ggml-backend.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

class llama_kv_cache;

//
// llama_memory_elastic
//

// Elastic KV capacity (opt-in: LLAMA_KV_ELASTIC=1 with LLAMA_KV_PAGING=1, see llama_memory_elastic_get in llama.h).
//
// The elastic caches of a memory module (the attention cache, and the indexer cache that mirrors its cells) hold
// the cells [0, n) of the configured size n_max, in tensors of n cells. A decode that needs more cells grows n in
// chunks before the graph is built, if the free memory stays at or above min_free after the growth. A shrink
// releases the unused tail. A resize allocates each layer buffer again and copies its live cells, one layer at a
// time, so it needs one layer buffer of extra memory. The worst-case graphs are reserved for n_max, so the compute
// buffers are the same as without elastic capacity.
class llama_memory_elastic {
public:
    // before_resize: called before any buffer changes; no graph may use the buffers after it
    llama_memory_elastic(llama_memory_i & mem, uint32_t n_chunk, size_t min_free, std::function<void()> before_resize);
    ~llama_memory_elastic();

    llama_memory_elastic(const llama_memory_elastic &) = delete;
    llama_memory_elastic & operator=(const llama_memory_elastic &) = delete;

    // env LLAMA_KV_ELASTIC, read when a context is created
    static bool requested();

    // env LLAMA_KV_ELASTIC_CHUNK (cells, default 8192), a multiple of the n_kv padding
    static uint32_t chunk_from_env();

    // env LLAMA_KV_ELASTIC_MIN_FREE_MIB (default 512), in bytes
    static size_t min_free_from_env();

    // env LLAMA_KV_ELASTIC_MIN_FREE_FILE: a file with the threshold in MiB that replaces min_free while it is valid,
    // read at each growth and each shrink, so that another program can change the threshold at run time
    static std::string min_free_file_from_env();

    // false if the memory has no elastic cache
    bool enabled() const { return !caches.empty(); }

    void get_info(llama_memory_elastic_info & res) const;

    // used cells of the fullest stream
    uint32_t used() const;

    // make the capacity at least n cells (in chunks, at most n_max) if the free memory allows
    // returns true if the capacity is at least min(n, n_max) afterwards
    bool grow(uint32_t n);

    // see llama_memory_elastic_shrink
    int32_t shrink(bool force);

    // all caches have the same capacity in their cells and in all layer buffers
    bool consistent() const;

    // bring all caches to one capacity again after a failed undo; true if consistent afterwards
    bool repair();

    // set or clear the maximum shapes for the reserve of the worst-case graphs
    void reserve(bool full);

    // replaces the threshold from the environment; a valid LLAMA_KV_ELASTIC_MIN_FREE_FILE still takes precedence
    void set_min_free(size_t bytes) { min_free = bytes; }

    // the threshold now: the value in min_free_file if it is valid, else min_free
    size_t min_free_now() const;

    // MemAvailable on Linux (device memory is carved from system RAM on a unified memory machine), else the free
    // memory of the device of the KV buffers
    size_t mem_free() const;

private:
    std::vector<llama_kv_cache *> caches;

    uint32_t n_chunk  = 0;
    uint32_t n_min    = 0;
    size_t   min_free = 0;

    std::string min_free_file;

    // the last threshold read from min_free_file (SIZE_MAX: not valid), to log each change once
    mutable bool   min_free_file_read = false;
    mutable size_t min_free_file_last = SIZE_MAX;

    ggml_backend_dev_t dev = nullptr;

    std::function<void()> before_resize;

    size_t bytes() const;
    size_t bytes_per_cell() const;

    bool resize(uint32_t n, const char * what);
};

// sets the maximum shapes of the elastic caches for its lifetime, while the worst-case graphs are reserved
struct llama_memory_elastic_reserve {
    explicit llama_memory_elastic_reserve(llama_memory_elastic * elastic) : elastic(elastic) {
        if (elastic) {
            elastic->reserve(true);
        }
    }

    ~llama_memory_elastic_reserve() {
        if (elastic) {
            elastic->reserve(false);
        }
    }

    llama_memory_elastic_reserve(const llama_memory_elastic_reserve &) = delete;
    llama_memory_elastic_reserve & operator=(const llama_memory_elastic_reserve &) = delete;

    llama_memory_elastic * elastic;
};
