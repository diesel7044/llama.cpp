<div align="right">

**English** | [Русский](ru/README.md)

</div>

# KV paging and transient vision: documentation

This folder documents three opt-in features added to llama.cpp by this fork:

- **KV paging**: the KV cache (and the other memory of a context: indexer cache, recurrent state) can be released
  from device memory and restored later, **without processing the prompt again**. First the unused tail of each
  buffer is released; only if that is not enough, live blocks are written to a file on a local disk.
- **Transient vision**: the vision projector (mmproj) is **not kept in memory**. It is loaded only to encode the
  images of a request. Before the load, the KV is paged out just as far as the projector needs; after the encode the
  projector is freed and the KV is restored.
- **Elastic KV**: with `LLAMA_KV_ELASTIC=1`, the device memory of the KV cache follows the context actually used and
  the memory actually free, instead of holding `n_ctx` cells from the start. It builds on KV paging and needs
  `LLAMA_KV_PAGING=1`; without it nothing changes.

Paging and transient vision together let a machine with little memory run a much larger context with images: the
memory the projector would hold all the time goes to the context instead.

| Document | What it covers |
|---|---|
| [Getting started](getting-started.md) | Build, run `llama-server` with transient vision, send images, read the logs |
| [How it works](how-it-works.md) | Memory model, page-out order, compaction, the spill file, restore, failure handling, elastic capacity |
| [Configuration](configuration.md) | Environment variables, recommended server flags, choosing the context size and the elastic memory threshold |
| [C API](api.md) | `llama_memory_page_out` / `page_in` / `is_paged`, the elastic capacity functions and the `mtmd_helper_transient_*` helper |
| [Benchmarks](benchmarks.md) | Measurements on an AMD BC-250 (16 GB unified memory) with Qwen4-35B-A3B |
| [Testing](testing.md) | Unit tests, the end-to-end test, elastic KV and memory-pressure checks, what each test proves |
| [Persistence and GPU priority](persistence-and-priority.md) | Disk prompt cache, old cache files, lower Vulkan queue priority |
| [Install: persistence and priority](INSTALL-persist-prio.md) | Binary copy, systemd environment, disk cache directory, live verification and revert |
| [Limitations and FAQ](limitations.md) | What is not supported yet, known caveats, common questions, elastic mode refusals |

## Status

Experimental. Tested on Linux x86_64 with the Vulkan (Mesa RADV) and CPU backends; the unit tests also passed on
Apple Metal during development. Other backends should work through the generic ggml backend API but are not
verified. All opt-in features are off unless enabled, and without them the code paths of upstream llama.cpp are
unchanged. Elastic KV is experimental too: it needs both `LLAMA_KV_ELASTIC=1` and `LLAMA_KV_PAGING=1`.
