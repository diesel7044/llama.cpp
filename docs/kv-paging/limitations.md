<div align="right">

**English** | [Русский](ru/limitations.md)

</div>

# Limitations and FAQ

## Limitations

| Area | Limitation |
|---|---|
| Memory types | Plain KV cache, recurrent memory and hybrid memory (attention + recurrent, with or without indexer) are supported. Sliding-window (SWA) and DSA caches are not: `llama_memory_page_out` returns `-1`. |
| Speculative decoding | A draft model or MTP head that shares the memory of the target context is not guarded. Do not combine it with paging yet. |
| Multi-GPU | Tensor split mode is not supported. |
| Platforms | Spilling to disk is implemented for POSIX systems. On Windows only the unused tails can be released. |
| Slots | Paging covers the whole context. With `-np` greater than 1 it is safe, but a request with images pauses all slots for the paging time. |
| Audio | In transient mode, projectors with audio input or output are refused at startup. |
| Language model compute buffer | Stays allocated; only the context memory is paged. |
| Projector estimate | The compute buffer is estimated at the warmup image size. Larger images can need more; the margin (`MTMD_VISION_MARGIN_MIB`, 512 MiB by default) covers that. |
| Linux memory budget | `MemAvailable` does not count the ZFS ARC as free, so the budget errs on the low side and may page out more than strictly needed. |
| Snapshots | The spill file is unlinked at once, but a file system snapshot taken in the seconds while it exists pins its blocks until the snapshot is deleted. |
| Tested backends | Vulkan (Mesa RADV) and CPU on Linux x86_64; unit tests also on Apple Metal during development. CUDA, ROCm/HIP, SYCL and others are untested. |

### Elastic KV

Elastic KV needs `LLAMA_KV_ELASTIC=1` and `LLAMA_KV_PAGING=1`. With it on, the following cases are refused or limited:

1. Without `LLAMA_KV_PAGING=1` the cache keeps the full size and warns `LLAMA_KV_ELASTIC: LLAMA_KV_PAGING=1 is not set, using the full size`. The resize works on one buffer per KV layer.
2. Sliding-window attention caches (SWA / iSWA) and a quantized transposed V cache (quantized V without flash attention) warn and keep the full size; only the memory types listed above are elastic. A model whose memory has no elastic cache at all warns `LLAMA_KV_ELASTIC: the memory of this model has no elastic cache, the KV cache has the full size`.
3. A context that shares the memory of another context (for example draft heads that use the KV of the target model) keeps the full size if the other cache is not elastic. If the other cache is elastic, creating that context fails with `a context cannot share the memory of an elastic KV cache (LLAMA_KV_ELASTIC)`: the shared buffers would change size under it.
4. The automatic memory fit (`no_alloc` contexts) counts the full size, so its estimates are those of the full context.
5. K-shift / context shift, sequence ops (rm, cp, keep, add, div) and clear work on the cells that exist. Clear keeps the capacity; the server then shrinks.
6. State save/load (whole context and per sequence): loading first grows the cache to the stored cell count. If free memory is not enough, the load fails cleanly, as a load into a too small cache.
7. There is no defragmentation, so a shrink stops at the highest live cell.
8. The compute buffer stays sized for `n_ctx`. Elastic mode saves KV memory only.
9. Resizing is not possible while the memory is paged out: shrink returns `1`. Decoding is refused while paged out anyway.

## FAQ

**Does paging change the answers of the model?**
No. The restored memory is byte-identical to what was paged out. Every test compares logits bit for bit with a run
without paging.

**Does it make inference faster?**
No. It makes room: a larger context fits next to the vision projector. Each request with images pays the paging and the
projector load, on our test machine about 7 to 8 seconds in total. Text-only requests pay nothing.

**Why not simply keep the projector on the CPU?**
On a unified-memory machine the CPU uses the same RAM, so nothing is gained. On our machine the CPU encode was also
about 2.5 times slower than on the GPU.

**Why not let the operating system swap?**
Swap is not under the application's control: it can push out model weights at the worst moment and slows everything
down. The pager moves exactly the blocks that are not needed during the encode, writes them in large sequential
chunks with direct I/O, and brings them back in one pass before the next decode.

**Is it useful on a discrete GPU?**
Yes, the same mechanism gives the projector's VRAM to the context. On a discrete GPU a host-RAM target for the live
blocks would be faster than disk; the pager currently compacts on the device and spills to disk only.

**What happens if the machine crashes while the memory is paged out?**
The spill file was already deleted from its directory when it was opened, so nothing stays on disk. The conversation
is lost like any in-memory context after a crash.

**What if there is not enough memory even with everything paged out?**
The request with images fails with an error, the context memory is restored, and the conversation continues. Text
requests are not affected.

**Will this go into upstream llama.cpp?**
That is the goal. Large changes need a discussion with the maintainers first, so the plan is an issue with these
results, then a pull request from a branch without the presentation files of this fork.

**Why can the server answer 503 with elastic KV?**
Before a new prompt it checks that used cells + new prompt tokens + 1 fit in the cells reachable with the memory free
now. If not, it fails the request at once with `unavailable_error` and HTTP 503; the cached prompt of the slot stays.
If memory is taken while a prompt is processed and a growth fails, the server first clears an idle slot (unified KV) and
retries, otherwise it fails with HTTP 503 `not enough free memory to grow the KV cache: ...`. There is no batch halving
and no context shift for this case.

**Why does the compute buffer not shrink?**
The compute graphs are reserved for the full `n_ctx`. The tensors get their full shape only for the reserve, so a
growth needs no new reserve and the server reports `graph reallocs = 0`. Elastic mode saves KV memory only.

**Why can a shrink stop above the target?**
A shrink never drops live cells. If live cells sit beyond the target, because cells in use are not contiguous, it stops
at the highest live cell. There is no defragmentation.
