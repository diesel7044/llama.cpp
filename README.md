<div align="center">

# llama.cpp with KV paging and transient vision

**Run a much larger context with images on a machine with little memory:<br/>the vision projector borrows memory from the context for a few seconds per image, and gives it back without losing a single token.**

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Based on llama.cpp b13712](https://img.shields.io/badge/based%20on-llama.cpp%20b13712-orange.svg)](https://github.com/ggml-org/llama.cpp/releases/tag/b13712)
[![Tested: Vulkan + CPU](https://img.shields.io/badge/tested-Vulkan%20%7C%20CPU-green.svg)](docs/kv-paging/testing.md)
[![Status: experimental](https://img.shields.io/badge/status-experimental-yellow.svg)](docs/kv-paging/limitations.md)

**English** | [Русский](README.ru.md)

</div>

---

## In one picture

```mermaid
flowchart LR
    A["Text request"] --> B["Context memory: full size<br/>projector: not loaded"]
    C["Request with images"] --> D["1. page out: release unused KV,<br/>spill live blocks to NVMe if needed"]
    D --> E["2. load projector, encode all images"]
    E --> F["3. free projector, page KV back in"]
    F --> G["4. continue the same conversation:<br/>no prompt processed again"]
```

## Results on a 16 GB unified-memory board

Qwen4-35B-A3B (2.75 bits per weight) with vision on an AMD BC-250, Vulkan, one 16 GB memory pool for CPU and GPU:

| | Stock llama.cpp | **This fork** |
|---|---:|---:|
| Largest context with images that ran to the end | 131,072 | **204,800** (+56%) |
| Vision projector in memory between images | always, 586 MiB file | **none** |
| Second image in a 197K-token conversation | did not fit | **13.9 s**, 197,159 tokens reused from cache |
| Follow-up question after two images | | **2.1 s**, 198,041 tokens reused |
| Paging cost per request with images | | ~2 s out + ~2 s in + projector load |
| Answers changed by paging | | **none: logits identical bit for bit in all tests** |

These numbers were measured on the old base, b12977.

Details: [Benchmarks](docs/kv-paging/benchmarks.md).

## What this fork adds

- **KV paging** (`llama_memory_page_out` / `llama_memory_page_in`): releases the device memory of a context and restores
  it later without a new prefill. First the unused tail of every buffer is released by compacting the live part on the
  device; only if that is not enough, live blocks go to a file on a local disk, written with direct I/O and deleted from
  the directory the moment it is opened. Works with plain KV caches, recurrent memory and hybrid memory with an attention
  indexer (Qwen3.5 / Qwen4 style).
- **Transient vision** (`MTMD_TRANSIENT_VISION=1`): `llama-server` and `llama-mtmd-cli` keep no projector in memory. A
  metadata-only projector context tokenizes the requests; the real projector is loaded only to encode the images of a
  request, after paging the context out just as far as it needs.
- **Safety first**: every failure is undone or leaves the data safe; decoding is refused while memory is paged out;
  a request that cannot get enough memory fails alone, and the conversation goes on.
- **Off by default**: without the environment variables, everything behaves exactly like upstream llama.cpp.

## Quick start

```bash
git clone https://github.com/diesel7044/llama.cpp
cd llama.cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON     # or -DGGML_CUDA=ON, or CPU only
cmake --build build -j --target llama-server

export LLAMA_KV_PAGING=1 MTMD_TRANSIENT_VISION=1 LLAMA_KV_SPILL_DIR=/var/tmp/kv
mkdir -p "$LLAMA_KV_SPILL_DIR"
./build/bin/llama-server -m model.gguf --mmproj mmproj.gguf \
    -ngl 999 -fa on -ctk q4_0 -ctv q4_0 -np 1 -c 204800 --port 8080
```

Clients do not change: send images to `/v1/chat/completions` as usual. Step by step: [Getting started](docs/kv-paging/getting-started.md).

## Documentation

| | |
|---|---|
| [Getting started](docs/kv-paging/getting-started.md) | Build, run, send images, read the logs |
| [How it works](docs/kv-paging/how-it-works.md) | Memory units, page-out order, compaction, the spill file, restore, failure handling |
| [Configuration](docs/kv-paging/configuration.md) | Environment variables, server flags, choosing the context size |
| [C API](docs/kv-paging/api.md) | `llama_memory_page_*` and `mtmd_helper_transient_*` with examples |
| [Benchmarks](docs/kv-paging/benchmarks.md) | All measurements, including a Q4 vs Q8 projector test for screen reading |
| [Testing](docs/kv-paging/testing.md) | Bit-exact unit tests, the end-to-end test, how to run them |
| [Limitations and FAQ](docs/kv-paging/limitations.md) | What is not supported yet, common questions |

Everything is available in Russian too: [документация на русском](docs/kv-paging/ru/README.md).

## Repository layout

| Path | |
|---|---|
| `src/llama-memory-pager.{h,cpp}` | The pager: units, compaction, spill file, restore, undo |
| `include/llama.h` | Public paging API |
| `tools/mtmd/mtmd-helper-transient.cpp`, `mtmd-helper.h` | Transient vision helper |
| `tools/mtmd/mtmd.{h,cpp}`, `mtmd-model.cpp`, `mtmd-subcontext.*` | Metadata-only projector context, estimate without allocation |
| `tools/server/server-context.cpp`, `tools/mtmd/mtmd-cli.cpp` | Integration in the server and the CLI |
| `tests/test-memory-paging.cpp`, `tests/test-transient-vision.cpp` | Bit-exact tests |
| `tools/kv-paging/` | Test runner, end-to-end script and client |
| `docs/kv-paging/` | Documentation (English and Russian) |

The original llama.cpp README is in [README.llama.cpp.md](README.llama.cpp.md).

## Credits

- [llama.cpp](https://github.com/ggml-org/llama.cpp) and ggml by Georgi Gerganov and contributors: everything this fork builds on.
- The GSQ-RCO quantization of Qwen4-35B-A3B used in the benchmarks is by ISTA-DASLab; the model is by the Qwen team.

## License

MIT, like llama.cpp. See [LICENSE](LICENSE).

## Contact

mike@tolok.us
