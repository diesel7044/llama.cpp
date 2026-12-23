<div align="right">

**English** | [Русский](ru/how-it-works.md)

</div>

# How it works

## The problem

A multimodal model needs three things in memory at the same time when a request with an image arrives:

1. the weights of the language model,
2. the context memory (KV cache, and for hybrid models also the indexer cache and the recurrent state),
3. the vision projector (mmproj): its weights plus its compute buffer.

Stock llama.cpp keeps the projector loaded for the whole life of the server, so its memory is lost for the context
even when no image is ever sent. On a machine with unified memory (one pool for CPU and GPU) moving the projector to
the CPU does not help either: it is the same RAM.

The projector is only needed for a few seconds per image. This fork gives its memory to the context the rest of the
time, and when an image arrives it borrows that memory back from the context for the few seconds of the encode, without
losing the context.

```mermaid
flowchart LR
    subgraph idle["Text only (most of the time)"]
        direction TB
        W1["Language model weights"]
        K1["Context memory: full size"]
    end
    subgraph img["Request with an image (a few seconds)"]
        direction TB
        W2["Language model weights"]
        K2["Context memory: live part"]
        P2["Vision projector"]
    end
    D[("Local disk:<br/>spilled KV blocks")]
    idle -- "page out" --> img
    img -- "page in, projector freed" --> idle
    K2 -. "only if needed" .-> D
```

## The request flow

```mermaid
sequenceDiagram
    participant C as Client
    participant S as llama-server
    participant P as Pager
    participant V as Projector
    participant D as Spill file
    C->>S: chat request with images
    S->>S: tokenize with the metadata-only projector context (no weights)
    S->>P: page out (projector estimate + margin - available memory)
    P->>P: release unused KV tails (compaction on the device)
    P-->>D: if still short: write live blocks, release them
    S->>V: load the projector
    V->>S: embeddings of all images of the request (kept in host memory)
    S->>V: free the projector
    S->>P: page in
    D-->>P: read spilled blocks, verify checksums
    P->>S: context memory restored, graphs rebuilt
    S->>S: decode the image embeddings and the new text
    S->>C: answer (no prompt processed again)
```

## Memory units

The pager works on **units**. A unit is one pair of a ggml context and its backend buffer inside the memory module of
a `llama_context`. With `LLAMA_KV_PAGING=1` every KV layer gets its own buffer, so units are small (one layer each) and
can be released one by one; without it a whole cache is one unit.

For every unit the memory module reports its **live ranges**: the bytes that a later graph can read. For a KV cache these
are the cells `[0, used_max_p1)` of each stream; everything after that is the unused tail. The recurrent state and the
indexer cache report their own ranges. Supported memory types: plain KV cache, recurrent memory, and the hybrid memory
(attention + recurrent, with or without an indexer cache). Other types (sliding window, DSA) return an error.

The metadata of the cache (cells, positions, sequences) never leaves host memory. Only device buffers move.

Each unit is in one of three states:

| State | Device memory | Where the live data is |
|---|---|---|
| `RESIDENT` | the original buffer | in place |
| `COMPACT` | a smaller buffer of the same type | packed into the smaller buffer; the original buffer is freed |
| `SPILLED` | none | in the spill file |

While a unit is not resident its tensors have no buffer, and the memory module keeps a zero-size dummy buffer in its
place, so that size queries and clears stay valid.

## Page-out order

`llama_memory_page_out(ctx, {bytes_needed, spill_dir})` plans the cheapest way to free `bytes_needed`:

1. **Unused tails first.** If the tails of all units together are enough, the units with the largest tails are compacted
   until the requested amount is reached. Compaction copies the live ranges into a new, smaller buffer on the same device
   and frees the original buffer. No disk I/O.
2. **Then live blocks to disk.** If the tails are not enough and a spill directory is set, all tails are released and the
   units with the most live data are written to the spill file first (fewest writes for the bytes needed).
3. **Spill before compact.** Spilling frees memory without new allocations, which gives the compact copies room. If a
   compact copy cannot be allocated, that unit is spilled instead.
4. **Refusal.** If the request cannot be met (no spill directory and not enough tails, or more than all live data), nothing
   is changed and the call returns `1`.

A second call while the memory is already paged out releases more. This is how a second image arrives in a nearly
full context.

## Why the data never goes to plain host RAM

On a discrete GPU, copying a buffer to host RAM frees VRAM. On a unified-memory machine it frees nothing: host RAM and
device memory are the same chips. So the pager has only two exits for live data:

- a smaller buffer on the device (compaction: frees exactly the unused tail), or
- a file on disk that bypasses the page cache.

The spill file is opened with `O_DIRECT` on Linux. If the file system refuses direct I/O, the pager falls back to
buffered writes and drops the cached pages after each write with `posix_fadvise(POSIX_FADV_DONTNEED)`, so the spilled data
does not stay in RAM as page cache. On macOS the file uses `F_NOCACHE`. Each unit starts on a 1 MiB boundary of the file, so ZFS records of up to 1 MiB are
written whole.

## The spill file

- Created in `spill_dir` with mode `0600` and **unlinked immediately**: the data lives only as long as the descriptor.
  Nothing stays on disk after a crash or a kill.
- Each spilled unit has a header block and its data. A 64-bit checksum (multiply-xorshift over 64-bit words, FNV-1a over
  the tail bytes) is computed on write and verified on read.
- The file is closed and its space returned as soon as everything is paged back in.

## Page-in

`llama_memory_page_in(ctx)` restores every unit that is not resident:

1. allocate the tensors of the unit again with the original layout and buffer type,
2. clear the buffer to zero, as at creation (no NaNs in padding and unused cells),
3. copy the live ranges back from the compact buffer or read them from the spill file and verify the checksum,
4. free the compact buffer.

The compute graphs are rebuilt afterwards, because the tensor addresses changed. The prompt is not processed again: the
restored bytes are identical to the bytes before the page-out, which the tests verify bit for bit.

## Safety

- While the memory is paged out, `llama_decode`, `llama_encode` and state save/load fail instead of touching released
  buffers. A refused decode changes no state.
- If a page-out fails half way, every step of that call is undone and the call returns `-1`. If the undo itself fails,
  it returns `-2`: the data is safe (in a compact buffer or in the spill file) and `llama_memory_page_in` can be retried.
- If a page-in fails, the units that could not be restored stay paged out with their data, and the call can be repeated.
- In the server, a failed projector load restores the memory and fails only that request with an HTTP 500; text requests
  keep working. If a restore fails, the server retries it before the next decode and fails the busy slots instead of
  decoding into missing memory.

## Elastic KV

Elastic KV is an opt-in mode on top of KV paging. `LLAMA_KV_ELASTIC=1` enables it and `LLAMA_KV_PAGING=1` is required:
the resize works on one buffer per KV layer. `LLAMA_KV_ELASTIC` is read each time a context is created,
`LLAMA_KV_PAGING` once per process before the first context. Without them the code paths, the buffers and the speed
are unchanged.

The elastic parts are the attention K/V cache and the indexer cache (Qwen4 `idx_` cache). The recurrent state is small
and keeps its full size. Elastic memories are the plain KV cache, the hybrid attention + recurrent memory and the
hybrid with indexer (qwen4exp). Other memory types keep the full size.

Free memory is `MemAvailable` from `/proc/meminfo` on Linux. On a unified-memory machine the GPU memory comes from
system RAM, so the device number alone is not enough. On other systems elastic KV uses the free memory the ggml backend
reports for the device of the KV buffers.

### Capacity and start

`LLAMA_KV_ELASTIC_CHUNK` sets the growth step and the capacity at start. The default is 8192 cells, rounded up to a
multiple of 256. Each elastic cache starts with one chunk of cells, or `n_ctx` if the context is smaller.
`llama_n_ctx()` still reports the configured maximum.

The compute graphs are reserved for the full `n_ctx`. The tensors get their full shape only for the reserve, so the
compute buffer has the same size as without elastic KV and a growth never needs a new reserve. The server timings show
`graph reallocs = 0`.

### Growth

When `llama_decode` cannot place a batch, it grows the capacity to the cells needed rounded up to a chunk. If a full
chunk does not fit in the free memory, the target is a multiple of 256 cells. The capacity never goes above `n_ctx`,
and decode is tried again once.

The resize goes one layer at a time: allocate the new buffer of the layer, clear it, copy the live cells on the device
and free the old buffer. The extra memory during a resize is one layer. If a layer fails, the layers already done are
resized back. If growth is not possible at all, `llama_decode` returns `1`, as with a full KV cache, and the cache is
unchanged.

The logits are the same as without elastic KV. The capacity is always a multiple of 256 cells and attention uses the
same padded number of cells, so the same cells are used.

### Shrink and the server loop

A shrink targets `max(capacity at start, used cells rounded up to a chunk + one chunk, highest live cell + 1 rounded up to 256)`.
A shrink never drops live cells: if live cells sit beyond the target (cells in use are not contiguous), it stops at the
highest live cell.

About once per second, while no task runs, `llama-server` calls `llama_memory_elastic_shrink(ctx, false)`. That shrinks
only when the free memory is below `LLAMA_KV_ELASTIC_MIN_FREE_MIB`. The server also shrinks right after a slot's prompt
is cleared. So the server gives memory back when another program, a desktop or a game, takes it while the model idles.
With `LLAMA_KV_ELASTIC_MIN_FREE_FILE` the threshold comes from a file that is read at each growth and each shrink
check, so it can change at run time.

Before it processes a new prompt, the server checks that used cells + new prompt tokens + 1 fit in the cells reachable
with the free memory now. If not, the request fails at once with HTTP 503 (`unavailable_error`):

```
not enough free memory for the KV cache of this request: it needs 176193 tokens, 16384 tokens fit in the KV cache with the memory that is free now (16384 of 204800 cells allocated, 6149 used, free memory 46 MiB, kept free 256 MiB)
```

The cached prompt of the slot stays, so a shorter follow-up still uses the cache. If memory is taken while a prompt is
processed and a growth fails, the server first clears an idle slot (unified KV) and retries. Otherwise it fails the
request with HTTP 503 `not enough free memory to grow the KV cache: ...`. There is no batch halving and no context
shift for this case.

### Paging and logs

`llama_memory_page_in` restores the capacity that existed before `llama_memory_page_out`, not `n_ctx`. A shrink while
paged out is refused and returns `1`; decoding is refused while paged out anyway. Transient vision works unchanged.

The startup and resize lines are INFO log messages:

```
llama_kv_cache: elastic capacity (LLAMA_KV_ELASTIC): 8192 of 204800 cells, 5.62 KiB per cell
llama_memory_elastic: elastic KV: 8192 of 204800 cells, chunk 8192 cells, 56.25 MiB per chunk, min free 128.00 MiB, free 2831.74 MiB
resize: elastic KV: grow 81920 -> 90112 cells, 562.50 -> 618.75 MiB, free 1049.29 MiB, 128.06 ms (after 1914.73 ms of wait for the running graph)
resize: elastic KV: shrink 24576 -> 16384 cells, 168.75 -> 112.50 MiB, free 60.52 MiB, 218.19 ms (after 21.27 ms of wait for the running graph)
```

The first time is the resize itself. The wait is for the graph of the previous batch that was still running on the GPU;
that time is not lost, because the GPU was busy. A refused growth logs a warning:

```
elastic KV: cannot grow A -> B cells: needs X MiB, free Y MiB, min free Z MiB
```

## Transient vision

The `mtmd_helper_transient_*` helper (in `tools/mtmd/mtmd-helper-transient.cpp`) builds on the pager:

- **Metadata-only projector context.** `mtmd_init_from_file_meta` reads only the metadata of the mmproj file. It tokenizes
  and preprocesses images exactly like a full context of the same file and parameters, so its chunks are interchangeable
  with those of the full context, but it holds no weights and cannot encode. The server uses it in the request threads.
- **Estimate without allocation.** `mtmd_get_memory_usage` measures the projector weights and the compute buffer of the
  warmup graph without allocating them. The estimate plus a margin (default 512 MiB, `MTMD_VISION_MARGIN_MIB`) is what the
  projector may need.
- **Real memory budget.** The available memory is the smaller of what the device reports as free and, on Linux,
  `MemAvailable`. On a unified-memory machine the device number alone misses what the CPU side uses.
- **Acquire.** Up to two rounds of `page_out(need - available)` (the reported free memory can grow by less than the
  released bytes because of alignment and driver caching), then the full projector is loaded.
- **Encode and release.** All images of the request are encoded with one load; their embeddings are copied to host memory
  (at most 256 MiB per load, at least one batch). Then the projector is freed and the memory paged back in, and the
  embeddings are decoded into the restored context.

`llama-mtmd-cli` uses the same helper.
