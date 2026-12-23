<div align="right">

**English** | [Русский](ru/configuration.md)

</div>

# Configuration

## Environment variables

| Variable | Default | Used by | Meaning |
|---|---|---|---|
| `LLAMA_KV_PAGING` | off | libllama | `1`: give every KV layer its own buffer, so that layers can be released one by one. Read once per process, before the first context is created. Without it a whole cache is one block, and releasing its tail needs the live part twice for a short time. |
| `LLAMA_KV_ELASTIC` | off | libllama | `1`: the KV buffers follow the context used and the memory free, instead of holding `n_ctx` cells from the start. Needs `LLAMA_KV_PAGING=1`. Read when a context is created. Without it nothing changes. |
| `LLAMA_KV_ELASTIC_CHUNK` | `8192` | libllama | Cells in one growth step and in the buffer at start. Rounded up to a multiple of 256. |
| `LLAMA_KV_ELASTIC_MIN_FREE_MIB` | `512` | libllama, `llama-server` | A growth must leave at least this much free memory. The server shrink loop uses it too: at idle it shrinks the cache when the free memory is below the threshold. See below. |
| `LLAMA_KV_ELASTIC_MIN_FREE_FILE` | unset | libllama, `llama-server` | Path of a file with the threshold in MiB (one decimal number). While the file holds a valid number it replaces `LLAMA_KV_ELASTIC_MIN_FREE_MIB`; when it is missing or invalid, that value applies again. Read at each growth and each shrink check (`llama-server`: about once per second while idle), so another program can change the threshold without a restart. |
| `MTMD_TRANSIENT_VISION` | off | `llama-server`, `llama-mtmd-cli` | `1`: do not keep the projector in memory; load it only to encode images. Needs `--mmproj`. Projectors with audio are refused in this mode. |
| `LLAMA_KV_SPILL_DIR` | unset | `llama-server`, `llama-mtmd-cli` | Directory on a local disk for spilled KV blocks. Unset: only the unused KV tail can be released. |
| `MTMD_VISION_MARGIN_MIB` | `512` | `llama-server`, `llama-mtmd-cli` | Memory kept free on top of the projector estimate, in MiB. |

Without these variables the server behaves exactly like upstream llama.cpp.

## Recommended server flags

| Flag | Why |
|---|---|
| `-np 1` | Paging works on the whole context of the server. With more slots it is still safe, but one image request pauses all slots while the memory is paged out. |
| `-fa on` | Needed for a quantized V cache. |
| `-ctk q4_0 -ctv q4_0` | Halves the KV cache compared to `q8_0`. In our tests a key hidden in the middle of a 198K-token prompt was still found exactly. Use `q8_0` if you have the memory. |
| `--cache-ram 0` | On a unified-memory machine a host-side prompt cache takes the same RAM as the context. With `--cache-disk` the disk cache still works: a state goes straight between the context and the file. |
| `-c N` | See below. |

The automatic memory fit of llama.cpp does not reserve projector memory in transient mode: that memory comes from the
paged-out context when an image arrives.

## Choosing the context size

With transient vision, the context no longer competes with the projector. The limit is what is left after the model
weights, the context memory and the compute buffers of the language model.

1. Start the server with a moderate context, text only, and read `MemAvailable` (Linux) or the free device memory.
2. The KV cache grows linearly with the context. Read its size per token from the startup log
   (`llama_kv_cache: KV buffer size = ... MiB`) and divide by the context.
3. The compute buffer of the language model grows too, slower (it is printed as `sched_reserve: ... compute buffer size`).
4. Keep headroom for the operating system, and on Linux remember that the ZFS ARC is not counted in `MemAvailable`.

Example: Qwen4-35B-A3B (10 attention layers with KV, 2 KV heads of 256, plus the attention indexer cache):

| K/V type | Bytes per token (KV + indexer) | 128K | 160K | 200K (204,800) |
|---|---:|---:|---:|---:|
| `q8_0` | 13.28 KiB | 1,700 MiB | 2,125 MiB | 2,656 MiB |
| `q4_0` | 7.03 KiB | 900 MiB | 1,125 MiB | 1,406 MiB |

These numbers are from the server logs on our test machine; other models differ.

## Choosing LLAMA_KV_ELASTIC_MIN_FREE_MIB and the chunk

The threshold is the memory the server leaves to other programs. A growth must leave at least this much free memory,
and at idle the server shrinks the cache when free memory falls below it. The default is 512 MiB. Raise it if a desktop
or another program needs more room; lower it only if you have measured the result.

With Q4_0 K/V on Qwen4-35B-A3B a cell takes 7.03 KiB: 5.62 KiB for the main KV and 1.41 KiB for the indexer. One chunk
of 8192 cells is 56.25 MiB; all 204,800 cells are 1406.25 MiB. The chunk is also the capacity at start, so a smaller
chunk starts with less memory and grows more often.

On the reference machine with 16 GB of unified memory, the default 512 MiB stops the context at about 147K cells:
`MemAvailable` was 501 MiB after the growth to 147,456 cells. To reach 204,800 cells the threshold must be below about
390 MiB (`MemAvailable` was 395 MiB at 204,800 cells). The memory-pressure run in [Testing](testing.md) uses 256 MiB.
On a machine with more free memory the default is fine.

The threshold can follow what else runs on the machine without a restart: start the server with
`LLAMA_KV_ELASTIC_MIN_FREE_FILE=/run/llama/kv-min-free-mib` and write a number of MiB into that file, for example a low
value while nothing else runs (the full context fits) and a higher one while a desktop runs (more room for it). Each
change is logged once (`elastic KV: min free 1024.00 MiB from /run/llama/kv-min-free-mib`). A higher threshold makes the
idle server release the unused tail of the KV buffers; the cells of the cached conversation stay until the slot is
cleared.

## The spill directory

- Use a fast local disk (NVMe). A network file system works but is slow and is not recommended.
- The space needed is at most the live part of the context memory: in our 200K test 756 MiB for the first image and
  975 MiB for the second.
- The file is unlinked right after it is opened, so it is not visible in the directory. A file system snapshot taken in the
  seconds while it exists can still pin its blocks until the snapshot is deleted.
- On Linux the file is written with direct I/O when the file system allows it (ext4, xfs, and ZFS 2.3 or newer with
  `direct=standard`), otherwise with buffered I/O and the page cache dropped afterwards.

## The margin

The projector estimate covers its weights and the compute buffer of the warmup image size. Larger images can need a
larger compute buffer, and the memory reported as available may not grow by exactly the released bytes. The default
margin of 512 MiB covered every case in our tests. Lower it only if you send small images and measure the result.
