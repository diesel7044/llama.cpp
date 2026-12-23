# Install: disk prompt cache and low GPU queue priority

Example for a llama-server that runs as a systemd service. Both features are off until set. The behavior
is in `docs/kv-paging/persistence-and-priority.md`; this note covers installation, live verification and
revert.

## 1. Install the binaries

Build with the KV paging source tree (see the fork README), then replace the installed binaries. The
installed set is the file list in `/opt/llama-kv-paging/bin`; copy it from the build output so no stale
library remains:

```sh
cd build/bin
sudo cp -a --remove-destination $(ls /opt/llama-kv-paging/bin) /opt/llama-kv-paging/bin/
```

`/usr/local/bin/llama-server-kvp` is a launcher for the installed tree and does not need to change.

## 2. Environment and systemd

Set the variables in a new drop-in, for example
`/etc/systemd/system/llama-router.service.d/kv-persist-prio.conf` (the existing `kv-paging.conf` and
`elastic.conf` stay as they are):

```ini
[Service]
Environment=GGML_VK_QUEUE_PRIORITY=low
Environment=LLAMA_ARG_CACHE_DISK=/llm/kv-spill/prompts
Environment=LLAMA_ARG_CACHE_DISK_MAX_SIZE=24576
ReadWritePaths=/llm/kv-spill/prompts
TimeoutStopSec=60
```

Notes:

- The directory must exist before the start: `install -d -m 700 -o <user> -g <group>
  /llm/kv-spill/prompts`. The server does not create it and refuses to start with `not a directory`.
- `ReadWritePaths` is required because the unit uses `ProtectSystem=strict`; the existing
  `ReadWritePaths=/llm/kv-spill` does not by itself cover the subdirectory.
- `LLAMA_ARG_CACHE_DISK_MAX_SIZE=24576` caps the directory at 24 GiB; the least recently used files are
  removed first. Without it there is no limit.
- `TimeoutStopSec=60`: the base unit has 15 s. On the old build a full-context save could take around
  15 s at the measured 90 MB/s, so the default is marginal.
- The disk cache also works with `--cache-ram 0`: a state then goes straight between the context and the
  file, never whole through RAM.
- Use `medium` instead of `low` if the desktop is still starved; `high` is rejected on this box and is not
  offered. Unset `GGML_VK_QUEUE_PRIORITY` to restore the exact old device creation path.
- Files of our old caches (`*.slot0.bin` and the old prompt cache files) are ignored. They stay on disk;
  delete them by hand if the space is needed.

Apply:

```sh
sudo systemctl daemon-reload
sudo systemctl restart llama-router
```

## 3. Verify live

```sh
journalctl -u llama-router -b --no-pager | grep -E 'disk prompt cache|prompt with .* disk|global priority'
```

Expected: at startup one line `disk prompt cache '<dir>': N prompts, M other files, X MiB (limit: Y MiB)`,
then `saved prompt with ... to disk` and `loaded prompt with ... from disk` as conversations switch. With
the priority variable set, a device creation at log level 5 prints
`ggml_vulkan: creating device queues with global priority low`. If RADV refuses the hint, the log prints
one `using default queue priority` warning and the model still loads. With `--metrics`, the
`llamacpp:prompt_cache_disk_*` counters show saves, loads and evictions.

Check the prefix reuse after a restart: send a prompt, stop or wait for sleep, restart, send a follow-up
sharing the prefix; `timings.cache_n` should be close to the original prompt length and `timings.prompt_n`
only the new tail. With the API key in the usual file:

```sh
{ printf 'Authorization: Bearer '; cat /etc/llama/api-key; printf '\n'; } | \
curl -sS -H @- -H 'Content-Type: application/json' \
  -d '{"model":"<preset id>","prompt":"...","cache_prompt":true}' \
  http://127.0.0.1:8081/completion
```

Use `"model":"<preset id>"` from `/etc/llama/router.ini`. The header is piped in from the key file, so the
token never appears in the command line or in a log.

## 4. Revert

Remove the drop-in `/etc/systemd/system/llama-router.service.d/kv-persist-prio.conf`, then:

```sh
sudo systemctl daemon-reload
sudo systemctl restart llama-router
```

This disables both features. The cache files stay on disk and can be deleted by hand if the space is
needed. Never delete anything else under `/llm` or `/opt`. To revert the binaries, rebuild the previous
commit and repeat the copy command from step 1.
