<div align="right">

**English** | [Русский](ru/testing.md)

</div>

# Testing

The tests do not compare "close enough" numbers. Every paging test runs the same token sequence twice, once without
paging and once with it, and requires the logits (and for vision the embeddings) to be **identical bit for bit**.
Any lost or changed byte of KV cells, indexer rows or recurrent state shows up as a difference.

## Quick run

```bash
cmake --build build -j --target test-llama-archs test-memory-paging test-kv-elastic test-transient-vision
tools/kv-paging/run-tests.sh build CPU            # add your GPU device, e.g. Vulkan0, CUDA0, Metal
```

The script generates tiny random models (a few MB, nothing is downloaded) for three architectures and runs every test
on every device you name:

| Model | Why |
|---|---|
| `qwen4exp-moe` | hybrid memory: attention KV + attention indexer cache + recurrent (DeltaNet) state |
| `qwen35-dense` | hybrid memory without the indexer |
| `llama-dense` | plain KV cache |

## test-memory-paging

`tests/test-memory-paging.cpp`. The token sequence: a prompt, generated tokens, an embedding block like an image, more
text up to a nearly full context, a second embedding block. Each run pages the memory out and in at three points of that
sequence, with one of these variants:

| Variant | What it does |
|---|---|
| `tail-only` | `bytes_needed = 0`: release the unused tails only |
| `tail-need` | a request that the tails alone can meet |
| `spill-all` | write every block to the spill file; checks that nothing stays resident and that exactly the live bytes are written |
| `need-max` | `bytes_needed = SIZE_MAX`: release everything possible |
| `mixed` | all tails plus part of the live data: compaction and spill together |
| `incremental` | a tail release, then a second call while paged out that releases everything |
| `refused` | more than the tails without a spill directory: must return `1` and change nothing |
| `fault` | an injected failure after every possible step of a page-out: each must be undone completely (`-1`), memory resident and unchanged |
| `fault compact` | a failure while allocating a compact buffer: falls back to spilling or undoes |

Options: `-b <device>`, `--split` (sets `LLAMA_KV_PAGING=1`), `--kv-type q4_0`, `-c <n_ctx>`, `--spill-dir <dir>`, one or
more `-m <model>`. The output also prints how much free device memory each release returned, to show that buffers are
really freed and not just marked as unused.

## test-kv-elastic

`tests/test-kv-elastic.cpp`, CTest names `test-kv-elastic-f16`, `test-kv-elastic-q4_0` and
`test-kv-elastic-f16-fa-off` (flash attention off: the V cache is transposed and the resize copies it row by row). It
uses the `paging-models` fixture: the same tiny random models `qwen4exp-moe`, `qwen35-dense` and `llama-dense` as the
paging tests.

Usage:

```bash
test-kv-elastic -m model.gguf [-m ...] [-b device] [-c n_ctx] [--chunk N] [--kv-type T] [--fa on|off|auto]
```

`n_ctx` defaults to 4096 and the chunk to 256. `--fa` defaults to `auto`; a quantized KV type always uses flash
attention. The test sets `LLAMA_KV_PAGING=1`, the chunk and a minimum free memory of 0 itself.

Every step compares the logits bit for bit with a context of the full size. The one exception is `--fa off` on a
GPU: the transposed V view is contiguous only when the capacity equals the padded number of used cells, and Vulkan then
multiplies a single row with another shader than for the non-contiguous view of the full-size cache, so the sums are
rounded differently (seen: max abs diff 1.5e-7). There the logits must agree to 1e-5 with the same top token in every
row. The steps are:

- a prompt across several chunks, generation and embeddings,
- a refused growth with an impossible free-memory threshold: `llama_decode` returns `1` and the cache is unchanged
  (cells, used cells, bytes and positions),
- a forced shrink after removing a sequence: the buffer bytes drop, then decoding continues,
- a page out / page in cycle: the capacity is kept and shrink while paged out returns `1`,
- sequence and whole state save / clear / shrink / load,
- K-shift,
- a shrink with live cells at high positions: it stops at the highest live cell.

The test requires at least 3 grows and 2 shrinks. Run it from the build directory after the paging models fixture:

```bash
ctest -R test-kv-elastic
```

`tools/kv-paging/run-tests.sh` also runs it on every device in three configurations: `--kv-type f16`,
`--kv-type f16 --fa off` and `--kv-type q4_0`.

## test-transient-vision

`tests/test-transient-vision.cpp`. It writes a tiny random projector next to the test models and checks:

1. **Metadata-only context.** `mtmd_init_from_file_meta` produces the same chunks (types, token counts, positions, image
   ids) as a full context, and refuses to encode.
2. **Estimate without allocation.** `mtmd_get_memory_usage` returns a non-zero estimate.
3. **Transient encode with a forced page-out.** The helper gets a simulated memory budget that is short by exactly "all
   unused tails plus half of the live data", so the acquire must both compact and spill. The test checks that the memory
   is paged out during the encode, that a decode in that state is refused, that the embeddings equal those of a resident
   projector, and that the session continues with identical logits after the release.
4. **Refusal.** An impossible margin: the acquire fails, the memory is not paged, the session continues unchanged.

The simulated budget is deliberate: the real free memory of a machine moves with every other process, so a test that
derives its margin from it cannot be deterministic. The real release of device memory is covered by test-memory-paging.

## End-to-end with a real model

```bash
tools/kv-paging/e2e.sh model.gguf mmproj.gguf <ctx> <prompt_tokens>
```

The script starts `llama-server` with transient vision and paging, and `tools/kv-paging/kv-paging-chat.py` holds a
three-turn conversation:

1. a long text (built from the markdown files of this repository) with a random key in the middle, plus picture A with a
   random six-digit code,
2. a new picture B and picture A again,
3. text only: the key and the code of picture A.

Eight checks must pass: both codes, the shape and color, the key in turns 1 and 3, and that turns 2 and 3 did **not**
process the long text again (`prompt_n` stays small). The output JSON holds the answers and the server timings; the
script prints the paging lines of the server log.

With elastic KV, add `LLAMA_KV_ELASTIC=1` and `LLAMA_KV_ELASTIC_MIN_FREE_MIB` to the environment of the server. The
same three-turn check then runs with the KV buffers following the context.

## Memory pressure with a second process

This check starts `llama-server` with elastic KV at 204,800 cells. A 100K-token warm-up conversation makes the buffers
large, then a 30K-token conversation runs. A second process allocates 1.5 GiB and keeps touching it:

1. the server must shrink by itself within seconds (a resize line in the log),
2. a follow-up turn must come from the cache: `prompt_n` stays small and `cache_n` is close to the previous prompt,
3. a request too long for the remaining memory must get HTTP 503 while the server stays up; the message names the
   tokens needed and the tokens that fit,
4. after the other process exits, a 197K-token request must work again.

`MemAvailable` is sampled every second during the check.

### Results

Run on the reference machine with `LLAMA_KV_ELASTIC_MIN_FREE_MIB=256`, all 10 checks passed:

| Step | Result |
|---|---|
| Warm-up, 100,057 tokens | capacity 106,496 cells (731 MiB), pp 310 tok/s |
| Conversation of 30,055 tokens | from the start of the cache (`cache_n` 13); the capacity stays 106,496 cells |
| Second process allocates 1.5 GiB and keeps touching it | `MemAvailable` 749 -> 241 -> 109 MiB; the server shrank by itself 1.4 s after the allocation began: 106,496 -> 40,960 cells, 731 -> 281 MiB, in 172 ms |
| Follow-up turn | `prompt_n` 23, `cache_n` 30,118, tg 45 tok/s |
| Request that needs 200,198 tokens | HTTP 503 after 1.5 s: `... 40960 tokens fit in the KV cache with the memory that is free now (40960 of 204800 cells allocated, 30154 used, free memory 53 MiB, kept free 256 MiB)`; the server stayed up |
| Second follow-up turn | `prompt_n` 21, `cache_n` 30,154 |
| The second process exits | `MemAvailable` back to 1,333 MiB within 2 s |
| New request of 197,053 tokens | answered, key found, pp 268 tok/s, tg 37.8 tok/s; 21 grows 40,960 -> 204,800 cells (74 to 317 ms each), `MemAvailable` 444 MiB after the last growth |

The lowest `MemAvailable` of the run was 109 MiB, while the second process held its memory; no process was killed.

## Results on the reference machine

AMD BC-250, Linux x86_64, Vulkan (RADV) and CPU backends. All results below were measured on the old base, b12977:

| Suite | Result |
|---|---|
| test-memory-paging: 3 models x 3 buffer modes (`""`, `--split`, `--split --kv-type q4_0`) x Vulkan0 + CPU | all passed |
| test-memory-paging: 131,072-cell context, `q4_0`, Vulkan0 | passed |
| test-transient-vision: 3 models x `f16` + `q4_0` x Vulkan0 + CPU | all passed, memory paged out in every case |
| test-kv-elastic: 3 models x `f16`, `f16 --fa off`, `q4_0` x Vulkan0 + CPU | all passed, 7 grows and 4 shrinks per model; logits identical bit for bit at every step (max abs diff 0), except `--fa off` on Vulkan0: max abs diff 1.5e-7, same top tokens (see [test-kv-elastic](#test-kv-elastic)) |
| `LLAMA_KV_ELASTIC_MIN_FREE_FILE` in llama-server (tiny model, CPU) | the threshold follows the file at run time: 1 TiB in the file made the idle server shrink 3072 -> 512 cells within 1 s and refuse a 3000-token request with HTTP 503; 256, a missing file and a file with no number (fallback to the environment value) let it grow again |
| Existing paging and transient vision tests, built with elastic KV (mode off) | all passed |
| `tools/kv-paging/run-tests.sh build Vulkan0 CPU` | ALL PASSED |
| End-to-end, Qwen4-35B-A3B, 204,800 context, 197K-token prompt | 8 of 8 checks passed (see [Benchmarks](benchmarks.md)) |
| End-to-end, 204,800 context, 19K-token prompt, final build | 8 of 8 checks passed |
| `tools/kv-paging/e2e.sh`, 65,536 context, 19K-token prompt, final build | 8 of 8 checks passed |
| Three-turn chat at 197K tokens, `LLAMA_KV_ELASTIC=1 LLAMA_KV_ELASTIC_MIN_FREE_MIB=128` | 6 of 8: the KV checks passed (key in turns 1 and 3, turns 2 and 3 from the cache); the code of picture A, 261604, was read as 21604 in turns 1 and 2 (the same pixels encoded twice). Turn 1 pp 250.96 tok/s vs 193.49 without elastic (see [Benchmarks](benchmarks.md)) |
| Memory pressure with a second process, 204,800 context | 10 of 10 checks passed (see above) |
| Spill files left behind | none |
| Upstream `ctest` suite | 78 of 82 passed; the 4 failures need files or Python modules that were not installed (`ggml-vocabs` test vocabularies, `jinja2`, `torch`), not this change |
