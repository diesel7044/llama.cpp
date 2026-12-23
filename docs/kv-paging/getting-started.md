<div align="right">

**English** | [Русский](ru/getting-started.md)

</div>

# Getting started

## 1. Build

Any backend that llama.cpp supports can be used. The features were developed and measured with Vulkan:

```bash
git clone https://github.com/diesel7044/llama.cpp
cd llama.cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON
cmake --build build -j --target llama-server llama-mtmd-cli
```

For CUDA use `-DGGML_CUDA=ON`, for Metal nothing extra is needed on macOS, for CPU only leave the backend flags out.
The full build instructions of llama.cpp are in [docs/build.md](../build.md).

## 2. Run llama-server with transient vision

Three environment variables turn the features on:

```bash
export LLAMA_KV_PAGING=1                 # one KV buffer per layer: small blocks that can be released one by one
export MTMD_TRANSIENT_VISION=1           # do not keep the projector in memory
export LLAMA_KV_SPILL_DIR=/var/tmp/kv    # local disk for spilled KV blocks (optional, see below)
mkdir -p "$LLAMA_KV_SPILL_DIR"

./build/bin/llama-server \
    -m  model.gguf \
    --mmproj mmproj.gguf \
    -ngl 999 -fa on \
    -ctk q4_0 -ctv q4_0 \
    -np 1 -c 204800 \
    --host 127.0.0.1 --port 8080
```

At startup the log shows that no projector is resident:

```
mtmd_helper_transient_init: transient vision: projector 711.94 MiB + margin 512.00 MiB on Vulkan0, spill dir: /var/tmp/kv
srv    load_model: transient vision: no resident projector, 'mmproj.gguf' is loaded only to encode (1223.94 MiB with margin)
```

Without `LLAMA_KV_SPILL_DIR` only the unused part of the KV cache can be released. That is enough while the context
is not full; with a nearly full context the projector load fails and the request gets an error (the session and the
server stay intact). Put the spill directory on a fast local disk (NVMe). The spill file is deleted from the directory
right after it is opened, so it never stays on disk, even after a crash.

## 3. Send images

Nothing changes for clients. Use the OpenAI-compatible endpoint as usual:

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": [
    {"type": "text", "text": "What is written on this screen?"},
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,'"$(base64 -w0 screen.png)"'"}}
  ]}]
}'
```

All images of one request are encoded with one projector load. Text-only requests never load the projector.

## 4. Read the logs

For each request with images the server prints one page-out, the projector load and one page-in:

```
transient_page_out: need 922.81 MiB: ret 0, resident 1469.34 -> 442.18 MiB, on disk 974.78 MiB, 11 compact, 9 spilled, 2173.1 ms
mtmd_helper_transient_acquire: projector loaded in 3285.4 ms (available before the load 1398.94 MiB, need 1223.94 MiB)
page_in: resident 442.18 -> 1469.34 MiB in 2199.5 ms
```

- `resident A -> B`: device memory of the context memory buffers before and after.
- `compact`: blocks kept on the device without their unused tail.
- `spilled`: blocks written to the spill file.
- `on disk`: bytes in the spill file.

The follow-up request is then served from the cache: in `timings`, `cache_n` stays close to the previous prompt
length and `prompt_n` covers only the new message.

## 5. Check it on your machine

```bash
# unit tests on tiny random models (a few MB, no downloads)
cmake --build build -j --target test-llama-archs test-memory-paging test-transient-vision
tools/kv-paging/run-tests.sh build Vulkan0 CPU

# end-to-end: long text + two pictures in a three-turn chat with your model
tools/kv-paging/e2e.sh model.gguf mmproj.gguf 65536 60000
```

See [Testing](testing.md) for what the tests check, and [Configuration](configuration.md) for choosing the context size.
