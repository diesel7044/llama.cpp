#include "llama-memory-pager.h"

#include "llama-impl.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <numeric>

#ifndef _WIN32
#include <fcntl.h>
#include <unistd.h>
#endif

// the bounce buffer: one chunk of the spill stream, a multiple of the direct I/O alignment
static constexpr size_t LLAMA_PAGER_CHUNK    = 16u*1024*1024;
// direct I/O wants page-aligned buffers, offsets and lengths
static constexpr size_t LLAMA_PAGER_IO_ALIGN = 4096;
// each unit starts on a 1 MiB boundary, so ZFS records (up to 1M) are written whole
static constexpr size_t LLAMA_PAGER_FILE_ALIGN = 1024*1024;
// the unit header block in the spill file
static constexpr size_t LLAMA_PAGER_HDR = LLAMA_PAGER_IO_ALIGN;
// a smaller unused tail is not worth a copy when only the tails are released
static constexpr size_t LLAMA_PAGER_MIN_TAIL = 1024*1024;
// largest compact segment, below the Vulkan default suballocation block
static constexpr size_t LLAMA_PAGER_SEG_MAX = 256u*1024*1024;

static constexpr char     LLAMA_PAGER_MAGIC[8] = { 'L', 'L', 'K', 'V', 'P', 'G', '0', '1' };
static constexpr uint32_t LLAMA_PAGER_VERSION  = 1;

struct llama_pager_hdr {
    char     magic[8];
    uint32_t version;
    uint32_t unit;
    uint64_t size_full;
    uint64_t size_live;
    uint64_t n_regions;
    uint64_t hash;
};

static size_t llama_pager_align_up(size_t n, size_t a) {
    return (n + a - 1)/a*a;
}

// 64-bit multiply-xorshift over words, FNV-1a for the tail bytes
static uint64_t llama_pager_hash(uint64_t h, const uint8_t * p, size_t n) {
    constexpr uint64_t prime = 0x100000001b3ULL;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w;
        memcpy(&w, p + i, 8);
        h ^= w;
        h *= prime;
        h ^= h >> 29;
    }
    for (; i < n; ++i) {
        h ^= p[i];
        h *= prime;
    }
    return h;
}

static constexpr uint64_t LLAMA_PAGER_HASH_SEED = 0xcbf29ce484222325ULL;

static void llama_pager_detach(ggml_context * ctx) {
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
        t->buffer = nullptr;
        t->data   = nullptr;
        t->extra  = nullptr;
    }
}

bool llama_memory_pager::split_enabled() {
    static const bool res = [] {
        const char * env = getenv("LLAMA_KV_PAGING");
        return env != nullptr && atoi(env) != 0;
    }();
    return res;
}

llama_memory_pager::~llama_memory_pager() {
    bounce_free();
    file_close();
}

bool llama_memory_pager::is_paged() const {
    for (const auto & u : units) {
        if (u.state != UNIT_RESIDENT) {
            return true;
        }
    }
    return false;
}

bool llama_memory_pager::collect(llama_memory_i & mem) {
    std::vector<llama_memory_page_unit> res;
    mem.page_units(res);
    if (res.empty()) {
        LLAMA_LOG_ERROR("%s: the memory type does not support paging\n", __func__);
        return false;
    }

    std::vector<unit_rec> recs;
    std::vector<llama_memory_page_range> ranges;

    for (auto & pu : res) {
        GGML_ASSERT(pu.bufs != nullptr && pu.idx < pu.bufs->bufs.size());
        if (pu.bufs->no_alloc) {
            LLAMA_LOG_ERROR("%s: the memory has no real buffers (no_alloc)\n", __func__);
            return false;
        }

        ggml_context          * ctx = pu.bufs->bufs[pu.idx].first.get();
        ggml_backend_buffer_t   buf = pu.bufs->bufs[pu.idx].second.get();
        if (buf == nullptr || ggml_backend_buffer_get_size(buf) == 0) {
            continue;
        }

        unit_rec u;
        u.unit      = pu;
        u.buft      = ggml_backend_buffer_get_type(buf);
        u.size_full = ggml_backend_buffer_get_size(buf);

        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (t->view_src != nullptr) {
                continue;
            }
            if (t->data == nullptr || t->buffer == nullptr) {
                LLAMA_LOG_ERROR("%s: tensor %s is not allocated\n", __func__, t->name);
                return false;
            }

            const size_t nbytes = ggml_nbytes(t);

            ranges.clear();
            if (pu.live_ranges) {
                pu.live_ranges(t, ranges);
            } else {
                ranges.push_back({ 0, nbytes });
            }

            size_t end = 0;
            for (const auto & r : ranges) {
                if (r.size == 0) {
                    continue;
                }
                if (r.offs < end || r.offs + r.size > nbytes) {
                    LLAMA_LOG_ERROR("%s: bad live range [%zu, %zu) of tensor %s (%zu bytes)\n", __func__, r.offs, r.offs + r.size, t->name, nbytes);
                    return false;
                }
                // merge adjacent ranges
                if (!u.live.empty() && u.live.back().t == t && u.live.back().offs + u.live.back().size == r.offs) {
                    u.live.back().size += r.size;
                } else {
                    u.live.push_back({ t, r.offs, r.size });
                }
                end = r.offs + r.size;
                u.size_live += r.size;
            }
        }

        recs.push_back(std::move(u));
    }

    if (recs.empty()) {
        LLAMA_LOG_ERROR("%s: no buffers to page\n", __func__);
        return false;
    }

    units = std::move(recs);

    return true;
}

size_t llama_memory_pager::resident_bytes() const {
    size_t res = 0;
    for (const auto & u : units) {
        switch (u.state) {
            case UNIT_RESIDENT: res += u.size_full; break;
            case UNIT_COMPACT:  res += u.buf_compact ? ggml_backend_buffer_get_size(u.buf_compact.get()) : 0; break;
            case UNIT_SPILLED:  break;
        }
    }
    return res;
}

void llama_memory_pager::fill_stats(llama_memory_page_stats * stats, size_t before, int64_t t_start_us) const {
    if (stats == nullptr) {
        return;
    }
    *stats = {};
    stats->bytes_resident_before = before;
    stats->bytes_resident_after  = resident_bytes();
    stats->bytes_spilled         = bytes_disk;
    stats->n_units               = (int32_t) units.size();
    for (const auto & u : units) {
        stats->bytes_live += u.size_live;
        stats->n_compact  += u.state == UNIT_COMPACT;
        stats->n_spilled  += u.state == UNIT_SPILLED;
    }
    stats->t_ms = (ggml_time_us() - t_start_us)/1000.0;
}

bool llama_memory_pager::bounce_alloc() {
    if (bounce != nullptr) {
        return true;
    }
    void * p = nullptr;
#ifdef _WIN32
    p = _aligned_malloc(LLAMA_PAGER_CHUNK, LLAMA_PAGER_IO_ALIGN);
#else
    if (posix_memalign(&p, LLAMA_PAGER_IO_ALIGN, LLAMA_PAGER_CHUNK) != 0) {
        p = nullptr;
    }
#endif
    if (p == nullptr) {
        LLAMA_LOG_ERROR("%s: failed to allocate the %zu MiB bounce buffer\n", __func__, LLAMA_PAGER_CHUNK/1024/1024);
        return false;
    }
    bounce      = (uint8_t *) p;
    bounce_size = LLAMA_PAGER_CHUNK;
    return true;
}

void llama_memory_pager::bounce_free() {
    if (bounce == nullptr) {
        return;
    }
#ifdef _WIN32
    _aligned_free(bounce);
#else
    free(bounce);
#endif
    bounce      = nullptr;
    bounce_size = 0;
}

bool llama_memory_pager::fault() {
    const int32_t n = n_ops++;
    if (fail_at >= 0 && n >= fail_at) {
        LLAMA_LOG_WARN("%s: injected fault at operation %d\n", __func__, n);
        return true;
    }
    return false;
}

//
// spill file
//

#ifndef _WIN32

static bool llama_pager_pwrite(int fd, const uint8_t * p, size_t n, uint64_t offs) {
    while (n > 0) {
        const ssize_t r = pwrite(fd, p, n, (off_t) offs);
        if (r < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (r == 0) {
            errno = EIO;
            return false;
        }
        p    += r;
        n    -= (size_t) r;
        offs += (uint64_t) r;
    }
    return true;
}

static bool llama_pager_pread(int fd, uint8_t * p, size_t n, uint64_t offs) {
    while (n > 0) {
        const ssize_t r = pread(fd, p, n, (off_t) offs);
        if (r < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (r == 0) {
            errno = EIO;
            return false;
        }
        p    += r;
        n    -= (size_t) r;
        offs += (uint64_t) r;
    }
    return true;
}

// drop the cached pages of a range, so the spilled data does not stay in (unified) RAM as page cache
static void llama_pager_drop_cache(int fd, uint64_t offs, uint64_t size) {
#if defined(__linux__)
    fdatasync(fd);
    posix_fadvise(fd, (off_t) offs, (off_t) size, POSIX_FADV_DONTNEED);
#else
    (void) fd; (void) offs; (void) size;
#endif
}

#endif // _WIN32

bool llama_memory_pager::file_open(const char * dir) {
    if (fd >= 0) {
        return true;
    }
#ifdef _WIN32
    (void) dir;
    LLAMA_LOG_ERROR("%s: spilling is not implemented on Windows\n", __func__);
    return false;
#else
    static uint32_t counter = 0;

    const std::string path = std::string(dir) + "/llama-kv-spill-" + std::to_string((long) getpid()) + "-" + std::to_string(++counter) + ".bin";

    int flags = O_RDWR | O_CREAT | O_EXCL;
#ifdef O_CLOEXEC
    flags |= O_CLOEXEC;
#endif
    bool direct = false;
#if defined(__linux__) && defined(O_DIRECT)
    int f = open(path.c_str(), flags | O_DIRECT, 0600);
    if (f >= 0) {
        direct = true;
    } else {
        f = open(path.c_str(), flags, 0600);
    }
#else
    int f = open(path.c_str(), flags, 0600);
#endif
    if (f < 0) {
        LLAMA_LOG_ERROR("%s: cannot create spill file %s: %s\n", __func__, path.c_str(), strerror(errno));
        return false;
    }

    // the data lives only as long as the descriptor: nothing stays on disk after a crash
    if (unlink(path.c_str()) != 0) {
        LLAMA_LOG_WARN("%s: cannot unlink spill file %s: %s\n", __func__, path.c_str(), strerror(errno));
    }

#if defined(__APPLE__)
    fcntl(f, F_NOCACHE, 1);
#endif

    fd         = f;
    fd_direct  = direct;
    file_end   = 0;
    bytes_disk = 0;

    LLAMA_LOG_INFO("%s: spill file in %s (direct I/O: %s)\n", __func__, dir, direct ? "yes" : "no");

    return true;
#endif
}

void llama_memory_pager::file_close() {
#ifndef _WIN32
    if (fd >= 0) {
        close(fd);
    }
#endif
    fd         = -1;
    fd_direct  = false;
    file_end   = 0;
    bytes_disk = 0;
}

//
// data movement
//

void llama_memory_pager::copy_regions(const std::vector<region> & src, const std::vector<region> & dst) {
    size_t is = 0, os = 0;
    size_t id = 0, od = 0;

    while (is < src.size() && id < dst.size()) {
        const region & rs = src[is];
        const region & rd = dst[id];

        const size_t n = std::min({ rs.size - os, rd.size - od, bounce_size });

        ggml_backend_tensor_get(rs.t, bounce, rs.offs + os, n);
        ggml_backend_tensor_set(rd.t, bounce, rd.offs + od, n);

        os += n;
        od += n;
        if (os == rs.size) { ++is; os = 0; }
        if (od == rd.size) { ++id; od = 0; }
    }

    GGML_ASSERT(is == src.size() && id == dst.size());
}

bool llama_memory_pager::write_regions(const std::vector<region> & src, uint64_t offs, size_t size, uint64_t & hash) {
#ifdef _WIN32
    (void) src; (void) offs; (void) size; (void) hash;
    return false;
#else
    uint64_t h    = LLAMA_PAGER_HASH_SEED;
    uint64_t pos  = offs;
    size_t   fill = 0;
    size_t   done = 0;

    auto flush = [&]() -> bool {
        h = llama_pager_hash(h, bounce, fill);
        const size_t n = llama_pager_align_up(fill, LLAMA_PAGER_IO_ALIGN);
        memset(bounce + fill, 0, n - fill);
        if (!llama_pager_pwrite(fd, bounce, n, pos)) {
#if defined(__linux__) && defined(O_DIRECT)
            // the file system can refuse direct I/O at write time: retry once without it
            if (errno == EINVAL && fd_direct) {
                const int fl = fcntl(fd, F_GETFL);
                if (fl >= 0 && fcntl(fd, F_SETFL, fl & ~O_DIRECT) == 0) {
                    fd_direct = false;
                    LLAMA_LOG_WARN("%s: direct I/O refused, using buffered I/O\n", __func__);
                    if (llama_pager_pwrite(fd, bounce, n, pos)) {
                        pos += n;
                        fill = 0;
                        return true;
                    }
                }
            }
#endif
            LLAMA_LOG_ERROR("%s: write to the spill file failed: %s\n", __func__, strerror(errno));
            return false;
        }
        pos += n;
        fill = 0;
        return true;
    };

    for (const region & r : src) {
        size_t o = 0;
        while (o < r.size) {
            const size_t n = std::min(r.size - o, bounce_size - fill);
            ggml_backend_tensor_get(r.t, bounce + fill, r.offs + o, n);
            fill += n;
            o    += n;
            done += n;
            if (fill == bounce_size && !flush()) {
                return false;
            }
        }
    }
    if (fill > 0 && !flush()) {
        return false;
    }

    GGML_ASSERT(done == size);
    hash = h;

    return true;
#endif
}

bool llama_memory_pager::read_regions(const std::vector<region> & dst, uint64_t offs, size_t size, uint64_t & hash) {
#ifdef _WIN32
    (void) dst; (void) offs; (void) size; (void) hash;
    return false;
#else
    uint64_t h      = LLAMA_PAGER_HASH_SEED;
    uint64_t pos    = offs;
    size_t   left   = size; // data bytes not read from the file yet
    size_t   avail  = 0;    // data bytes in the bounce buffer
    size_t   cursor = 0;

    auto refill = [&]() -> bool {
        const size_t n  = std::min(left, bounce_size);
        const size_t na = llama_pager_align_up(n, LLAMA_PAGER_IO_ALIGN);
        if (!llama_pager_pread(fd, bounce, na, pos)) {
            LLAMA_LOG_ERROR("%s: read from the spill file failed: %s\n", __func__, strerror(errno));
            return false;
        }
        h = llama_pager_hash(h, bounce, n);
        pos   += na;
        left  -= n;
        avail  = n;
        cursor = 0;
        return true;
    };

    for (const region & r : dst) {
        size_t o = 0;
        while (o < r.size) {
            if (cursor == avail && !refill()) {
                return false;
            }
            const size_t n = std::min(r.size - o, avail - cursor);
            ggml_backend_tensor_set(r.t, bounce + cursor, r.offs + o, n);
            cursor += n;
            o      += n;
        }
    }

    GGML_ASSERT(left == 0 && cursor == avail);

    if (!fd_direct) {
        llama_pager_drop_cache(fd, offs, llama_pager_align_up(size, LLAMA_PAGER_IO_ALIGN));
    }

    hash = h;

    return true;
#endif
}

//
// unit state changes
//

bool llama_memory_pager::unit_release(unit_rec & u) {
    auto & pr = u.unit.bufs->bufs[u.unit.idx];

    ggml_backend_buffer_t dummy = ggml_backend_buft_alloc_buffer(u.buft, 0);
    if (dummy == nullptr) {
        return false;
    }

    llama_pager_detach(pr.first.get());

    // frees the original buffer
    pr.second.reset(dummy);

    return true;
}

bool llama_memory_pager::unit_compact(unit_rec & u) {
    GGML_ASSERT(u.state == UNIT_RESIDENT);

    if (u.size_live == 0) {
        // nothing live: just drop the buffer
        if (!unit_release(u)) {
            return false;
        }
        u.state = UNIT_COMPACT;
        return true;
    }

    const size_t seg_max = std::min(ggml_backend_buft_get_max_size(u.buft), LLAMA_PAGER_SEG_MAX) / LLAMA_PAGER_IO_ALIGN * LLAMA_PAGER_IO_ALIGN;
    GGML_ASSERT(seg_max > 0);

    const size_t n_seg = (u.size_live + seg_max - 1)/seg_max;

    ggml_init_params params = {
        /*.mem_size   =*/ n_seg*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx(ggml_init(params));
    if (!ctx) {
        return false;
    }

    std::vector<region> segs;
    for (size_t i = 0; i < n_seg; ++i) {
        const size_t n = std::min(seg_max, u.size_live - i*seg_max);
        ggml_tensor * t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, (int64_t) n);
        ggml_format_name(t, "page_compact_%zu", i);
        segs.push_back({ t, 0, n });
    }

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), u.buft));
    if (!buf) {
        LLAMA_LOG_WARN("%s: cannot allocate a compact buffer of %.2f MiB\n", __func__, u.size_live/1024.0/1024.0);
        return false;
    }

    copy_regions(u.live, segs);

    if (!unit_release(u)) {
        return false;
    }

    u.ctx_compact = std::move(ctx);
    u.buf_compact = std::move(buf);
    u.seg_compact = std::move(segs);
    u.state       = UNIT_COMPACT;

    return true;
}

bool llama_memory_pager::unit_spill(unit_rec & u) {
    GGML_ASSERT(u.state == UNIT_RESIDENT || u.state == UNIT_COMPACT);
    GGML_ASSERT(fd >= 0);

    const uint64_t offs = llama_pager_align_up(file_end, LLAMA_PAGER_FILE_ALIGN);

    uint64_t h = 0;
    if (u.size_live > 0) {
        const std::vector<region> & src = u.state == UNIT_COMPACT ? u.seg_compact : u.live;
        if (!write_regions(src, offs + LLAMA_PAGER_HDR, u.size_live, h)) {
            return false;
        }
    }

#ifndef _WIN32
    {
        llama_pager_hdr hdr = {};
        memcpy(hdr.magic, LLAMA_PAGER_MAGIC, sizeof(hdr.magic));
        hdr.version   = LLAMA_PAGER_VERSION;
        hdr.unit      = (uint32_t) (&u - units.data());
        hdr.size_full = u.size_full;
        hdr.size_live = u.size_live;
        hdr.n_regions = u.live.size();
        hdr.hash      = h;

        memset(bounce, 0, LLAMA_PAGER_HDR);
        memcpy(bounce, &hdr, sizeof(hdr));
        if (!llama_pager_pwrite(fd, bounce, LLAMA_PAGER_HDR, offs)) {
            LLAMA_LOG_ERROR("%s: write to the spill file failed: %s\n", __func__, strerror(errno));
            return false;
        }
    }
#endif

    // test: a write error after the data, before anything is released
    if (fault()) {
        return false;
    }

    const uint64_t size_file = LLAMA_PAGER_HDR + llama_pager_align_up(u.size_live, LLAMA_PAGER_IO_ALIGN);

#ifndef _WIN32
    if (!fd_direct) {
        llama_pager_drop_cache(fd, offs, size_file);
    }
#endif

    if (u.state == UNIT_COMPACT) {
        u.buf_compact.reset();
        u.ctx_compact.reset();
        u.seg_compact.clear();
    } else if (!unit_release(u)) {
        return false;
    }

    u.file_offs = offs;
    u.hash      = h;
    u.state     = UNIT_SPILLED;

    file_end    = offs + size_file;
    bytes_disk += u.size_live;

    return true;
}

bool llama_memory_pager::unit_restore(unit_rec & u) {
    GGML_ASSERT(u.state == UNIT_COMPACT || u.state == UNIT_SPILLED);

    auto & pr = u.unit.bufs->bufs[u.unit.idx];
    ggml_context * ctx = pr.first.get();

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, u.buft);
    if (buf == nullptr) {
        // a failed allocation can leave some tensors with stale pointers
        llama_pager_detach(ctx);
        LLAMA_LOG_ERROR("%s: cannot allocate %.2f MiB to restore a memory buffer\n", __func__, u.size_full/1024.0/1024.0);
        return false;
    }
    if (ggml_backend_buffer_get_size(buf) != u.size_full) {
        LLAMA_LOG_WARN("%s: restored buffer size %zu differs from the original %zu\n", __func__, ggml_backend_buffer_get_size(buf), u.size_full);
    }

    // as at creation: no NaNs in the padding and in the unused cells
    ggml_backend_buffer_clear(buf, 0);

    if (u.state == UNIT_COMPACT) {
        if (u.size_live > 0) {
            copy_regions(u.seg_compact, u.live);
        }
    } else if (u.size_live > 0) {
        bool ok = false;
#ifndef _WIN32
        if (llama_pager_pread(fd, bounce, LLAMA_PAGER_HDR, u.file_offs)) {
            llama_pager_hdr hdr;
            memcpy(&hdr, bounce, sizeof(hdr));
            ok = memcmp(hdr.magic, LLAMA_PAGER_MAGIC, sizeof(hdr.magic)) == 0 && hdr.version == LLAMA_PAGER_VERSION &&
                 hdr.unit == (uint32_t) (&u - units.data()) && hdr.size_full == u.size_full && hdr.size_live == u.size_live &&
                 hdr.n_regions == u.live.size() && hdr.hash == u.hash;
            if (!ok) {
                LLAMA_LOG_ERROR("%s: spill header mismatch for unit %zu\n", __func__, (size_t) (&u - units.data()));
            }
        } else {
            LLAMA_LOG_ERROR("%s: read from the spill file failed: %s\n", __func__, strerror(errno));
        }
#endif
        uint64_t h = 0;
        if (ok) {
            ok = read_regions(u.live, u.file_offs + LLAMA_PAGER_HDR, u.size_live, h);
        }
        if (ok && h != u.hash) {
            LLAMA_LOG_ERROR("%s: spill data checksum mismatch for unit %zu: %016llx != %016llx\n", __func__,
                    (size_t) (&u - units.data()), (unsigned long long) h, (unsigned long long) u.hash);
            ok = false;
        }
        if (!ok) {
            ggml_backend_buffer_free(buf);
            llama_pager_detach(ctx);
            return false;
        }
    }

    // frees the dummy buffer
    pr.second.reset(buf);

    if (u.state == UNIT_SPILLED) {
        bytes_disk -= u.size_live;
    }

    u.buf_compact.reset();
    u.ctx_compact.reset();
    u.seg_compact.clear();
    u.state = UNIT_RESIDENT;

    return true;
}

//
// public
//

int32_t llama_memory_pager::page_out(llama_memory_i & mem, const llama_memory_page_params & params, llama_memory_page_stats * stats) {
    const int64_t t_start_us = ggml_time_us();

    if (units.empty() && !collect(mem)) {
        return -1;
    }

    const size_t before = resident_bytes();

    n_ops   = 0;
    fail_at = params.debug_fail_after;

    const bool can_spill = params.spill_dir != nullptr && params.spill_dir[0] != '\0';

    auto gain_tail = [&](const unit_rec & u) -> size_t {
        return u.state == UNIT_RESIDENT ? u.size_full - u.size_live : 0;
    };

    std::vector<size_t> order(units.size());
    std::iota(order.begin(), order.end(), 0);

    std::vector<size_t> plan_c; // to compact
    std::vector<size_t> plan_s; // to spill

    size_t total_tail = 0;
    for (const auto & u : units) {
        total_tail += gain_tail(u);
    }

    const size_t need = params.bytes_needed;

    if (params.spill_all) {
        if (!can_spill) {
            LLAMA_LOG_ERROR("%s: spill_all needs a spill directory\n", __func__);
            return -1;
        }
        for (size_t i : order) {
            if (units[i].state != UNIT_SPILLED) {
                plan_s.push_back(i);
            }
        }
    } else if (need == 0 || (need == SIZE_MAX && !can_spill)) {
        for (size_t i : order) {
            if (gain_tail(units[i]) >= LLAMA_PAGER_MIN_TAIL || (units[i].state == UNIT_RESIDENT && units[i].size_live == 0)) {
                plan_c.push_back(i);
            }
        }
    } else if (need <= total_tail) {
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return gain_tail(units[a]) > gain_tail(units[b]); });
        size_t got = 0;
        for (size_t i : order) {
            if (got >= need || gain_tail(units[i]) == 0) {
                break;
            }
            plan_c.push_back(i);
            got += gain_tail(units[i]);
        }
    } else {
        if (!can_spill) {
            LLAMA_LOG_WARN("%s: %.2f MiB requested, only %.2f MiB of unused tails and no spill directory\n", __func__,
                    need/1024.0/1024.0, total_tail/1024.0/1024.0);
            fill_stats(stats, before, t_start_us);
            if (!is_paged()) {
                units.clear();
            }
            return 1;
        }

        // the tails of all units are needed, plus the live part of some units on disk: the largest first, fewest writes
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return units[a].size_live > units[b].size_live; });

        size_t rem = need == SIZE_MAX ? SIZE_MAX : need - total_tail;
        std::vector<bool> in_s(units.size(), false);
        for (size_t i : order) {
            if (rem == 0) {
                break;
            }
            // a spilled unit, or a compact one without live data, holds no device memory
            if (units[i].state == UNIT_SPILLED || (units[i].state == UNIT_COMPACT && units[i].size_live == 0)) {
                continue;
            }
            plan_s.push_back(i);
            in_s[i] = true;
            rem = rem == SIZE_MAX ? SIZE_MAX : rem - std::min(rem, units[i].size_live);
        }
        if (rem > 0 && need != SIZE_MAX) {
            LLAMA_LOG_WARN("%s: %.2f MiB requested, at most %.2f MiB can be released\n", __func__,
                    need/1024.0/1024.0, (need - rem)/1024.0/1024.0);
            fill_stats(stats, before, t_start_us);
            if (!is_paged()) {
                units.clear();
            }
            return 1;
        }
        for (size_t i = 0; i < units.size(); ++i) {
            if (!in_s[i] && gain_tail(units[i]) > 0) {
                plan_c.push_back(i);
            }
        }
    }

    if (plan_c.empty() && plan_s.empty()) {
        fill_stats(stats, before, t_start_us);
        if (!is_paged()) {
            units.clear();
        }
        return 0;
    }

    if (!bounce_alloc()) {
        return -1;
    }
    if (!plan_s.empty() && !file_open(params.spill_dir)) {
        bounce_free();
        return -1;
    }

    std::vector<size_t> done;
    bool ok = true;

    // spill first: it frees memory without new allocations, which gives the compact buffers room
    for (size_t i : plan_s) {
        if (fault() || !unit_spill(units[i])) {
            ok = false;
            break;
        }
        done.push_back(i);
    }

    if (ok) {
        for (size_t i : plan_c) {
            if (fault()) {
                ok = false;
                break;
            }
            if (!unit_compact(units[i])) {
                // no room for the compact copy: put the unit on disk instead
                if (!can_spill || !file_open(params.spill_dir) || !unit_spill(units[i])) {
                    ok = false;
                    break;
                }
            }
            done.push_back(i);
        }
    }

    if (!ok) {
        bool undone = true;
        for (auto it = done.rbegin(); it != done.rend(); ++it) {
            if (!unit_restore(units[*it])) {
                undone = false;
            }
        }
        bounce_free();
        fill_stats(stats, before, t_start_us);
        if (!is_paged()) {
            file_close();
            units.clear();
        }
        LLAMA_LOG_ERROR("%s: paging out failed, %s\n", __func__, undone ? "all changes undone" : "undo incomplete, the memory stays paged out");
        return undone ? -1 : -2;
    }

    bounce_free();

    fill_stats(stats, before, t_start_us);

    LLAMA_LOG_INFO("%s: resident %.2f -> %.2f MiB (%zu units compacted, %zu spilled, %.2f MiB on disk) in %.1f ms\n", __func__,
            before/1024.0/1024.0, resident_bytes()/1024.0/1024.0, plan_c.size(), plan_s.size(), bytes_disk/1024.0/1024.0,
            (ggml_time_us() - t_start_us)/1000.0);

    return 0;
}

int32_t llama_memory_pager::page_in(llama_memory_page_stats * stats) {
    const int64_t t_start_us = ggml_time_us();

    const size_t before = resident_bytes();

    if (!is_paged()) {
        fill_stats(stats, before, t_start_us);
        units.clear();
        file_close();
        return 0;
    }

    if (!bounce_alloc()) {
        return -1;
    }

    bool ok = true;
    for (auto it = units.rbegin(); it != units.rend(); ++it) {
        if (it->state != UNIT_RESIDENT && !unit_restore(*it)) {
            ok = false;
        }
    }

    bounce_free();

    fill_stats(stats, before, t_start_us);

    if (!ok) {
        LLAMA_LOG_ERROR("%s: some memory buffers could not be restored, the memory stays paged out\n", __func__);
        return -1;
    }

    LLAMA_LOG_INFO("%s: resident %.2f -> %.2f MiB in %.1f ms\n", __func__, before/1024.0/1024.0, resident_bytes()/1024.0/1024.0,
            (ggml_time_us() - t_start_us)/1000.0);

    units.clear();
    file_close();

    return 0;
}
