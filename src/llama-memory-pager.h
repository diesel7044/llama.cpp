#pragma once

#include "llama.h"
#include "llama-memory.h"

#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cstdint>
#include <string>
#include <vector>

//
// llama_memory_pager
//

// Releases and restores the backend buffers of a memory module (opt-in, see llama_memory_page_out in llama.h).
//
// A unit is one (ggml context, backend buffer) pair of the memory. Each unit is in one of three states:
//   RESIDENT - the original buffer, the tensors point into it
//   COMPACT  - the live byte ranges are packed into a smaller buffer of the same type, the original buffer is freed
//   SPILLED  - the live byte ranges are in the spill file, no device memory is used
// While a unit is not resident, its tensors have no buffer and no data, and the memory keeps a zero-size dummy
// buffer of the same type in its place, so that size queries and clears stay valid.
// On restore, the context tensors are allocated again with the same layout, the buffer is cleared to zero (as
// at creation) and the live ranges are copied back. The live ranges come from the memory module: for a KV cache
// they are the cells [0, used_max_p1) of each stream, so nothing that a later graph can read is lost.
//
// Device memory is unified on the target (AMD BC-250), so a host copy frees nothing: data leaves the device
// buffers either into a smaller device buffer or into a file that bypasses the page cache where possible.

class llama_memory_pager {
public:
    llama_memory_pager() = default;
    ~llama_memory_pager();

    llama_memory_pager(const llama_memory_pager &) = delete;
    llama_memory_pager & operator=(const llama_memory_pager &) = delete;

    // see llama_memory_page_out
    int32_t page_out(llama_memory_i & mem, const llama_memory_page_params & params, llama_memory_page_stats * stats);

    // see llama_memory_page_in
    int32_t page_in(llama_memory_page_stats * stats);

    // true if any unit is not resident
    bool is_paged() const;

    // env LLAMA_KV_PAGING: one buffer per KV layer, so that a single unit is small
    static bool split_enabled();

private:
    enum unit_state {
        UNIT_RESIDENT,
        UNIT_COMPACT,
        UNIT_SPILLED,
    };

    struct region {
        ggml_tensor * t;
        size_t        offs;
        size_t        size;
    };

    struct unit_rec {
        llama_memory_page_unit unit;

        ggml_backend_buffer_type_t buft = nullptr;

        size_t size_full = 0; // size of the original buffer
        size_t size_live = 0; // sum of the live ranges

        std::vector<region> live; // live ranges of the tensors of the context, in order

        unit_state state = UNIT_RESIDENT;

        // COMPACT: the live ranges packed into segments of at most seg_max bytes
        ggml_context_ptr        ctx_compact;
        ggml_backend_buffer_ptr buf_compact;
        std::vector<region>     seg_compact;

        // SPILLED: header at file_offs, data after it
        uint64_t file_offs = 0;
        uint64_t hash      = 0;
    };

    std::vector<unit_rec> units;

    // spill file, unlinked after creation
    int      fd         = -1;
    bool     fd_direct  = false;
    uint64_t file_end   = 0;
    size_t   bytes_disk = 0;

    // aligned host bounce buffer, only alive during a call
    uint8_t * bounce      = nullptr;
    size_t    bounce_size = 0;

    // operations done in the current call, for the test fault injection
    int32_t n_ops    = 0;
    int32_t fail_at  = -1;

    bool collect(llama_memory_i & mem);

    size_t resident_bytes() const;
    void   fill_stats(llama_memory_page_stats * stats, size_t before, int64_t t_start_us) const;

    bool bounce_alloc();
    void bounce_free();

    bool fault();

    bool file_open(const char * dir);
    void file_close();

    // RESIDENT -> COMPACT
    bool unit_compact(unit_rec & u);
    // RESIDENT or COMPACT -> SPILLED
    bool unit_spill(unit_rec & u);
    // COMPACT or SPILLED -> RESIDENT
    bool unit_restore(unit_rec & u);

    // free the original buffer of a unit whose live data is saved elsewhere
    bool unit_release(unit_rec & u);

    void copy_regions(const std::vector<region> & src, const std::vector<region> & dst);
    bool write_regions(const std::vector<region> & src, uint64_t offs, size_t size, uint64_t & hash);
    bool read_regions (const std::vector<region> & dst, uint64_t offs, size_t size, uint64_t & hash);
};
