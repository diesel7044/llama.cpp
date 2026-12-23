<div align="right">

**English** | [Русский](ru/api.md)

</div>

# C API

Two layers: the pager in `libllama` (`include/llama.h`) and the transient vision helper in `libmtmd`
(`tools/mtmd/mtmd-helper.h`). Applications that only want images without a resident projector use the helper; the
pager can also be used directly, for example to free memory for something else for a while.

## libllama: paging the context memory

```c
struct llama_memory_page_params {
    size_t       bytes_needed;     // device bytes to release; 0: the unused tails only; SIZE_MAX: all that is possible
    const char * spill_dir;        // local directory for spilled blocks; NULL or "": never spill
    bool         spill_all;        // test only: spill every block, even when the tail release is enough
    int32_t      debug_fail_after; // test only: fail after this many block operations; -1: never
};

struct llama_memory_page_stats {
    size_t  bytes_resident_before; // device bytes of the memory buffers before the call
    size_t  bytes_resident_after;  // device bytes of the memory buffers after the call
    size_t  bytes_live;            // bytes with live data in all blocks
    size_t  bytes_spilled;         // bytes on disk after the call
    int32_t n_units;               // blocks
    int32_t n_compact;             // blocks kept on the device without their unused tail
    int32_t n_spilled;             // blocks on disk
    double  t_ms;                  // time of the call
};

struct llama_memory_page_params llama_memory_page_default_params(void);

int32_t llama_memory_page_out(struct llama_context * ctx,
                              const struct llama_memory_page_params * params,
                              struct llama_memory_page_stats * stats);   // stats may be NULL

int32_t llama_memory_page_in (struct llama_context * ctx,
                              struct llama_memory_page_stats * stats);   // stats may be NULL

bool    llama_memory_is_paged(const struct llama_context * ctx);
```

### `llama_memory_page_out`

Releases device memory of the context memory without losing its contents. See [How it works](how-it-works.md#page-out-order)
for the order.

| Return | Meaning |
|---|---|
| `0` | Success. At least `bytes_needed` released (or all unused tails for `0`). |
| `1` | `bytes_needed` cannot be released (no spill directory and not enough tails, or more than all live data). Nothing changed. |
| `-1` | Error. Every change of this call was undone. |
| `-2` | Error with an incomplete undo. The data is safe, the memory stays paged out: call `llama_memory_page_in`. |

A second call while paged out releases more.

### `llama_memory_page_in`

Restores every released block. Returns `0` on success, `-1` on error; blocks that were not restored stay paged out with
their data, and the call can be repeated.

### `llama_memory_is_paged`

`true` while any block is released. While it is `true`, `llama_decode`, `llama_encode` and the state save/load functions
fail without changing any state.

### Per-layer buffers

Set `LLAMA_KV_PAGING=1` in the environment before the first context is created. Each KV layer then gets its own buffer,
so blocks are small and a tail release does not need the whole live cache twice.

### Example: free memory for something else

```c
llama_memory_page_params pp = llama_memory_page_default_params();
pp.bytes_needed = 800u*1024*1024;      // 800 MiB
pp.spill_dir    = "/var/tmp/kv";

llama_memory_page_stats st;
if (llama_memory_page_out(ctx, &pp, &st) == 0) {
    printf("resident %zu -> %zu bytes, %zu on disk\n",
           st.bytes_resident_before, st.bytes_resident_after, st.bytes_spilled);

    run_something_that_needs_800_mib();

    if (llama_memory_page_in(ctx, NULL) != 0) {
        // the data is safe; retry later, decoding is refused until it succeeds
    }
}
// llama_decode() continues from the same position: nothing is processed again
```

## libllama: elastic KV capacity

Elastic KV is opt-in with `LLAMA_KV_ELASTIC=1` and `LLAMA_KV_PAGING=1`. `LLAMA_KV_ELASTIC` is read each time a context
is created, `LLAMA_KV_PAGING` once per process before the first context. The functions below report and control the
capacity of the elastic buffers. See
[How it works](how-it-works.md#elastic-kv) for the growth and shrink rules.

```c
struct llama_memory_elastic_info {
    uint32_t n_cells;        // cells per stream that the buffers hold now
    uint32_t n_cells_max;    // cells per stream at most (the configured context of a sequence)
    uint32_t n_cells_min;    // a shrink stops here
    uint32_t n_cells_used;   // used cells of the fullest stream
    uint32_t n_cells_fit;    // cells per stream the buffers can reach now with the free memory, >= n_cells
    uint32_t n_chunk;        // growth step in cells
    size_t   bytes;          // device bytes of the elastic buffers
    size_t   bytes_per_cell; // device bytes of one cell in all streams and layers
    size_t   bytes_free;     // free memory now
    size_t   bytes_min_free; // the free memory a growth keeps
};

// returns false if the context has no elastic memory
LLAMA_API bool llama_memory_elastic_get(struct llama_context * ctx, struct llama_memory_elastic_info * info);

// release the unused tail of the elastic buffers, down to max(used cells + one chunk, n_cells_min)
// force: shrink now; else only if the free memory is below min_free
// returns 0 on success or if there was nothing to do, 1 if the memory is paged out, -1 on error
LLAMA_API int32_t llama_memory_elastic_shrink(struct llama_context * ctx, bool force);

// replace LLAMA_KV_ELASTIC_MIN_FREE_MIB for this context
LLAMA_API void llama_memory_elastic_set_min_free(struct llama_context * ctx, size_t bytes);
```

`llama_memory_elastic_get` fills the info and returns `false` when the context has no elastic memory.
`llama_memory_elastic_set_min_free` changes the threshold for this context; the environment variable stays as it was.
A valid number in `LLAMA_KV_ELASTIC_MIN_FREE_FILE` takes precedence over both; `bytes_min_free` in the info is the
threshold in effect.

`llama_memory_elastic_shrink` returns:

| Return | Meaning |
|---|---|
| `0` | Success, or there was nothing to shrink. |
| `1` | The memory is paged out. |
| `-1` | Error. |

### Example: give memory back while idle, check a long prompt

```c
// once a second, while no task runs
while (idle) {
    if (!llama_memory_is_paged(ctx)) {
        llama_memory_elastic_shrink(ctx, false);
    }
    sleep(1);
}

// before a long prompt
struct llama_memory_elastic_info info;
if (llama_memory_elastic_get(ctx, &info) &&
    info.n_cells_used + n_new_tokens + 1 <= info.n_cells_fit) {
    llama_decode(ctx, batch);
} else {
    // fail the request now: not enough free memory for this prompt
}
```

## libmtmd: transient vision

```c
struct mtmd_helper_transient_params {
    const char *               mmproj_path;
    struct mtmd_context_params mparams;      // of the full context
    const char *               spill_dir;    // NULL or "": the unused KV tail only
    size_t                     margin_bytes; // kept free on top of the projector estimate (default 512 MiB)

    // optional: the memory a new allocation on dev can use; NULL: mtmd_helper_memory_available(dev)
    size_t (*mem_available)(ggml_backend_dev_t dev, void * user_data);
    void *                     mem_available_user_data;
};

struct mtmd_helper_transient_params mtmd_helper_transient_params_default(void);

mtmd_helper_transient * mtmd_helper_transient_init(const struct llama_model * model,
                                                   struct llama_context * lctx,
                                                   const struct mtmd_helper_transient_params * params);
void          mtmd_helper_transient_free   (mtmd_helper_transient * tv);
mtmd_context *mtmd_helper_transient_acquire(mtmd_helper_transient * tv);
int32_t       mtmd_helper_transient_release(mtmd_helper_transient * tv);
size_t        mtmd_helper_transient_bytes_needed(const mtmd_helper_transient * tv);
size_t        mtmd_helper_memory_available(ggml_backend_dev_t dev);

// a projector context that tokenizes and preprocesses but holds no weights
mtmd_context *mtmd_init_from_file_meta(const char * mmproj_fname, const struct llama_model * text_model,
                                       const struct mtmd_context_params ctx_params);
bool          mtmd_is_meta(const mtmd_context * ctx);
```

| Function | What it does |
|---|---|
| `mtmd_helper_transient_init` | Measures the projector without allocating anything. Returns `NULL` on failure. |
| `mtmd_helper_transient_acquire` | Pages the context memory out as far as needed and loads the projector. Returns the full context, owned by the helper until the release, or `NULL` with the memory restored (not enough memory even with everything paged out, or a load error). |
| `mtmd_helper_transient_release` | Frees the projector and restores the memory. Returns `0`, or `-1` if the memory could not be restored: it stays paged out with its data safe, and decoding fails until a later release succeeds. |
| `mtmd_helper_transient_free` | Releases first if needed. |
| `mtmd_helper_transient_bytes_needed` | Projector estimate plus margin. |
| `mtmd_helper_memory_available` | Free memory the device reports and, on Linux, at most `MemAvailable`. `dev == NULL`: host memory only. |

Not thread-safe: acquire, encode, copy the embeddings and release on the thread that decodes with `lctx`, with no decode,
state save or state load in between.

### Example

```c
// tokenize with a metadata-only context: same file, same mparams as the full context
mtmd_context * meta = mtmd_init_from_file_meta(mmproj_path, model, mparams);
mtmd_tokenize(meta, chunks, &text, bitmaps, n_bitmaps);

mtmd_helper_transient_params tp = mtmd_helper_transient_params_default();
tp.mmproj_path = mmproj_path;
tp.mparams     = mparams;
tp.spill_dir   = "/var/tmp/kv";
mtmd_helper_transient * tv = mtmd_helper_transient_init(model, lctx, &tp);

// for each image chunk:
mtmd_context * full = mtmd_helper_transient_acquire(tv);   // the context memory is paged out here
if (full) {
    mtmd_encode_chunk(full, image_chunk);
    copy_embeddings(mtmd_get_output_embd(full));           // to host memory, before the release
}
mtmd_helper_transient_release(tv);                         // projector freed, memory restored

// decode the embeddings into the restored context with the metadata-only context
mtmd_helper_decode_image_chunk(meta, lctx, image_chunk, embeddings, n_past, seq_id, n_batch, &n_past, NULL, NULL);
```

The complete, working use is in `tools/mtmd/mtmd-cli.cpp` and `tools/server/server-context.cpp`.
