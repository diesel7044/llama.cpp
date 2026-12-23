# Disk prompt cache and GPU queue priority

Two optional server features for a machine that shares its GPU with a desktop session:

- `--cache-disk PATH` keeps prompts on disk across slot switches, sleep, restart and SIGTERM. This is
  upstream's disk prompt cache.
- `GGML_VK_QUEUE_PRIORITY=low|medium` asks the Vulkan driver for a lower global queue priority, so a
  compositor or game wins scheduling contention while generation continues.

Both are off by default. With neither set, the device is created exactly as before and no file is written.

## Disk prompt cache

The disk prompt cache of upstream b13710 does the work of our old `LLAMA_KV_PERSIST_DIR`,
`LLAMA_PROMPT_CACHE_DIR`, `LLAMA_PROMPT_CACHE_DISK_MIB` and `LLAMA_PROMPT_CACHE_CHECKPOINTS`. Those four
variables are gone.

| Flag | Environment | Meaning |
|---|---|---|
| `--cache-disk PATH` | `LLAMA_ARG_CACHE_DISK` | Directory of the disk cache. It must exist before the start. |
| `--cache-disk-max-size N` | `LLAMA_ARG_CACHE_DISK_MAX_SIZE` | Cap in MiB; the least recently used files are removed first. Default -1, no limit. |
| `--cache-disk-min-tokens N` | `LLAMA_ARG_CACHE_DISK_MIN_TOKENS` | Shorter prompts are not saved, and a load must gain this many tokens. Default 1024. |

What upstream does (`tools/server/README.md`, "Prompt cache on disk"):

- A prompt is saved when the RAM cache drops it, and on shutdown or sleep, including idle slots.
- A disk entry is loaded only if it matches at least 25% of its prompt, matches more tokens and keeps a
  larger fraction than the best slot or RAM match, and beats it by `--cache-disk-min-tokens` tokens. The
  longest matching prefix wins.
- Files are compatible only with the same model, mmproj, draft model, LoRA adapters, control vectors, KV
  cache types, `--swa-full` and RoPE/YaRN options. Other files are ignored but count in the size limit.
- With a hybrid or SWA model a file keeps the checkpoints of the last request and the nearest checkpoint
  at or before the first and last user message.

Our only addition: the disk cache also works with `--cache-ram 0`, where upstream ignores it. A state
then goes straight between the context and the file, never whole through RAM. On a unified-memory board
this is the point: a host-side prompt cache costs as much as the context itself.

Files of our old caches are not read any more. They can be deleted, and each dialog is processed once
from zero.

### Measured on the old build (base b12977)

These numbers are from our own implementation and are kept for reference; the new code is upstream's.

Cost about 7 KiB per token with Q4_0 KV. A 23,000-token state was 349 MiB (365,274,564 bytes); 204,800
tokens would be about 1.4 GiB. Save time on NVMe was 3.95 s for 23,000 tokens (1.34 s for the follow-up
save), restore time 0.63 s. The write rate was about 90 MB/s, so a full 204,800-token save could take
around 15 s: systemd's default `TimeoutStopSec=15s` is marginal, raise it. Two alternating 9.9K-token
conversations: a switch saved 321 MiB in 0.7 s and restored in 1.2 s, and the follow-up took 1.6 s
instead of 17-20 s of prefill.

## GPU queue priority

`GGML_VK_QUEUE_PRIORITY=low` or `medium` adds one `VkDeviceQueueGlobalPriorityCreateInfoKHR` to every
`VkDeviceQueueCreateInfo`. Unknown values are ignored with a warning. If the driver does not support the
extension, denies the requested priority, or the spec's `priorityCount > 0` rule is violated (RADV reports
zero), the server logs one warning and retries device creation with the default priority; model loading
never fails for this hint.

The driver treats the global priority as a hint; there is no scheduling guarantee. On this box LOW and
MEDIUM succeed without privileges, HIGH returns `VK_ERROR_NOT_PERMITTED`. With `-lv 5` the log prints

```
ggml_vulkan: creating device queues with global priority low
```

Measured on the old build (base b12977), Qwen4-35B-A3B, 664-token prompt, 64 generated tokens, two runs
each, with and without LOW: pp 589.5/666.8 vs 572.2/665.3 t/s, tg 65.4/68.6 vs 68.7/68.5 t/s - equal
within noise.

## Limitations

- The disk prompt cache is experimental upstream: its behavior, options and file format can change.
- The directory must exist; the server does not create it.
- Old files from our previous caches are ignored, not removed; delete them by hand.
- Several servers may share one directory, and the size limit then applies to all of them together.
- LOW/MEDIUM need no privileges here; HIGH is deliberately not offered.
