<div align="right">

**English** | [Русский](ru/benchmarks.md)

</div>

# Benchmarks

All numbers on this page were measured on one machine, with the same llama.cpp version for the stock runs and
this fork for the paging runs. The measurements were taken on the old base, b12977; the fork now follows b13710.
They show what the features do on a memory-starved board, not general performance.

## Test machine

| | |
|---|---|
| Board | AMD BC-250 (Zen 2 CPU + gfx1013 RDNA GPU on one chip) |
| Memory | 16 GB GDDR6, **one pool for CPU and GPU** (15.1 GiB visible to Linux) |
| Backend | Vulkan, Mesa RADV |
| OS | Linux x86_64, model files on ZFS on an NVMe SSD (PCIe link limited to about 0.8 GB/s reads) |
| Model | Qwen4-35B-A3B, GSQ-RCO IQ2_S quantization (2.75 bits per weight, 11.1 GiB on the GPU) with the BF16 n-gram embedding table (41 GB, memory-mapped from disk) |
| Projector | Qwen4 mmproj, Q4_0 made directly from BF16 (439 MiB file, 712 MiB estimated with compute buffer) |
| KV cache | `q4_0` for K and V, flash attention on |

## Result: context with images

```mermaid
xychart-beta
    title "Largest context with images that ran to the end (tokens)"
    x-axis ["stock, Q8 projector resident", "this fork, transient Q4 projector"]
    y-axis "tokens" 0 --> 220000
    bar [131072, 204800]
```

| | Stock llama.cpp | This fork |
|---|---:|---:|
| Projector | Q8_0, resident | Q4_0, transient |
| Configured context | 131,072 | **204,800** |
| Prompt actually processed | 130,155 tokens + 1 image | 197,065 tokens + 1 image |
| Prompt speed (whole prompt) | 170.1 tok/s | 216.3 tok/s |
| Generation speed at that fill | 42.4 tok/s | 38.0 tok/s |
| Image read correctly / key from the middle found | yes / yes | yes / yes |
| Lowest `MemAvailable` during the run | 60 MiB | 69 MiB |
| Out-of-memory kills | 0 | 0 |

The stock run is the largest context we validated with a resident projector, already at the edge of memory. The fork
ran a **56% larger context** on the same machine. Prompt speed is not something this fork changes; the difference
between the two runs comes from run conditions (mainly how much of the n-gram table was in the file cache). Generation
is slower at 197K than at 130K because attention over a longer context costs more.

## The three-turn conversation at 204,800

Long text with a random key hidden in the middle, then images, then a question from memory
(`tools/kv-paging/kv-paging-chat.py`):

| Turn | Content | Tokens processed | Tokens from cache | Wall time | All answers correct |
|---|---|---:|---:|---:|---|
| 1 | 197K tokens of text + picture A | 197,065 | 0 | 914.2 s | yes (code, shape, color, key) |
| 2 | picture B + picture A again | 818 | 197,159 | **13.9 s** | yes (both codes, shape, color) |
| 3 | text only: the key and the code of A | 32 | 198,041 | **2.1 s** | yes |

Without paging, turn 2 would either not fit at all or, after reloading, process the whole history again: about 15
minutes at this speed.

## Elastic KV

The three-turn chat at 197,000 tokens used `LLAMA_KV_ELASTIC=1 LLAMA_KV_ELASTIC_MIN_FREE_MIB=128`. The plain run is the
run of the same day with the same parameters, without elastic KV (built before the elastic code). Turn 1 sent a
196,066-token prompt plus a picture. The elastic run passed 6 of 8 checks: the key and the code of picture B were right,
and turns 2 and 3 came from the cache, but the code of picture A, 261604, was read as 21604 in turns 1 and 2, where the
same pixels were encoded twice. The plain run passed 8 of 8 with other random codes.

| Turn | prompt_n | cache_n | pp: elastic vs plain (tok/s) | tg: elastic vs plain (tok/s) |
|---|---:|---:|---:|---:|
| 1 | 196,066 | - | 250.96 vs 193.49 | 37.62 vs 37.28 |
| 2 | 819 | 196,161 | - | 38.09 vs 37.49 |
| 3 | 32 | 197,039 | - | 37.37 vs 37.07 |

Generation speed is nearly the same: attention covers the same cells. The long first prompt runs faster with elastic KV.
Without elastic KV the full 1.4 GB KV is allocated from the start and takes that RAM from the page cache of the
memory-mapped model weights for the whole prompt. With elastic KV the KV grows with the prompt.

The run made 24 grows from 8,192 to 204,800 cells. One grow takes 13 ms at 8K cells and up to 305 ms at 196K cells; the
live part is copied on the device. The grows took 4.06 s in total during a 13-minute prompt (0.5 %).

`MemAvailable` right after the growths: 1502 MiB at 16K cells, 932 MiB at 106K, 501 MiB at 147K and 395 MiB at
204,800 cells. The lowest value in the run was 82 MiB, while the projector was loaded (79 MiB without elastic KV).
Page out / page in for the pictures took 2.28 s / 2.16 s (1,413 -> 439 MiB resident, 967 MiB written to the spill file),
the same as without elastic KV.

With the default threshold of 512 MiB this machine stops growing at about 147K cells: `MemAvailable` was 501 MiB after
the growth to 147,456 cells. To reach 204,800 cells the threshold must be below about 390 MiB; the memory-pressure run
uses 256 MiB. On a machine with more free memory the default is fine.

The memory-pressure check (see [Testing](testing.md#memory-pressure-with-a-second-process)) passed: a second process
took 1.5 GiB, the idle server shrank from 106,496 to 40,960 cells (731 -> 281 MiB, 172 ms) 1.4 s later, a follow-up turn
came from the cache, a request that did not fit got HTTP 503, and after the other process exited a 197,053-token request
ran at pp 268 tok/s and tg 37.8 tok/s.

## What the paging costs per image

From the server log of the same run:

| | Image in turn 1 | Images in turn 2 |
|---|---:|---:|
| Context memory before | 1,469 MiB | 1,469 MiB |
| Kept on the device (compacted) | 657 MiB | 442 MiB |
| Written to the spill file | 756 MiB | 975 MiB |
| Page-out time | 1.80 s | 2.17 s |
| Projector load | 3.55 s | 3.29 s |
| Page-in time (read + checksum) | 1.82 s | 2.20 s |
| Spill file left on disk afterwards | none | none |

About 7 to 8 seconds of overhead per request with images, independent of how long the conversation is. The spill file
was written with direct I/O on ZFS.

## Projector quantization for screen reading

Because the projector now only borrows memory for a few seconds, its size matters less. We still checked whether a
Q4_0 projector is good enough for computer-use tasks: 12 synthetic 768x512 desktop screenshots with buttons from
24x18 px up, random labels to read and button centers to click (stock server, resident projector, 16K context):

| | Q8_0 projector | Q4_0 projector |
|---|---:|---:|
| File size | 586 MiB | 439 MiB |
| Labels read exactly | 12 / 12 | 12 / 12 |
| Clicks inside the button | 11 / 12 | 11 / 12 |
| Mean distance from the button center | 5.0 px | 3.0 px |
| Largest distance | 25.5 px | 14.0 px |
| Time per request | 4.38 s | 4.34 s |

Both missed only the smallest button (24x18 px), while still reading its label. On this small sample Q4_0 lost nothing.

## Memory per token of context (Qwen4-35B-A3B)

From the startup logs (10 attention layers with KV, plus the attention indexer cache):

| K/V type | Per token | 131,072 | 204,800 |
|---|---:|---:|---:|
| `q8_0` | 13.28 KiB | 1,700 MiB | 2,656 MiB |
| `q4_0` | 7.03 KiB | 900 MiB | 1,406 MiB |

## Notes

- One run per configuration; the numbers are not averages.
- The lowest `MemAvailable` (69 MiB) was reached near the end of the long prompt, not during the image handling: before
  the projector loads, the pager makes room for it plus the 512 MiB margin. ZFS ARC is not counted in `MemAvailable`,
  so the real headroom was somewhat larger, but for daily use we would leave more room than this test did.
- Raw logs of the runs are not part of the repository; the commands are in [Testing](testing.md).
