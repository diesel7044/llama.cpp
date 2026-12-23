#!/usr/bin/env bash
# End-to-end check of transient vision in llama-server with a real model.
#
# Usage: tools/kv-paging/e2e.sh <model.gguf> <mmproj.gguf> <ctx> <prompt_tokens> [extra llama-server args ...]
#
# Starts llama-server with transient vision and KV paging, then runs a three-turn chat
# (tools/kv-paging/kv-paging-chat.py):
#   1. a long text with a hidden key + picture A
#   2. a new picture B + picture A again (must not process the long text again)
#   3. text only: the key and the code of picture A (the KV must be intact after two page out/in cycles)
#
# Environment:
#   BUILD      build directory (default: build)
#   PORT       server port (default: 8091)
#   SPILL_DIR  directory on a local disk for spilled KV blocks (default: a new temporary directory)
#   KV_TYPE    K and V cache type (default: q4_0)
#   MARGIN_MIB memory kept free on top of the projector estimate (default: 512)
#   OUT        output JSON (default: kv-paging-e2e.json)
set -uo pipefail

[ "$#" -ge 4 ] || { sed -n '2,20p' "$0" >&2; exit 2; }
MODEL=$1; MMPROJ=$2; CTX=$3; PROMPT=$4; shift 4

HERE=$(cd "$(dirname "$0")" && pwd)
BUILD=${BUILD:-build}
PORT=${PORT:-8091}
KV_TYPE=${KV_TYPE:-q4_0}
MARGIN_MIB=${MARGIN_MIB:-512}
OUT=${OUT:-kv-paging-e2e.json}
OWN_SPILL=0
if [ -z "${SPILL_DIR:-}" ]; then
  SPILL_DIR=$(mktemp -d "${TMPDIR:-/tmp}/kv-spill.XXXXXX") || exit 2
  OWN_SPILL=1
fi
LOG=${OUT%.json}.server.log

SERVER_PID=
cleanup() {
  [ -n "$SERVER_PID" ] && kill "$SERVER_PID" 2>/dev/null && wait "$SERVER_PID" 2>/dev/null
  left=$(ls -A "$SPILL_DIR" 2>/dev/null)
  [ -n "$left" ] && echo "WARN: spill files left in $SPILL_DIR: $left"
  [ "$OWN_SPILL" -eq 1 ] && rm -rf -- "$SPILL_DIR"
}
trap cleanup EXIT

LLAMA_KV_PAGING=1 MTMD_TRANSIENT_VISION=1 LLAMA_KV_SPILL_DIR="$SPILL_DIR" MTMD_VISION_MARGIN_MIB="$MARGIN_MIB" \
  "$BUILD/bin/llama-server" -m "$MODEL" --mmproj "$MMPROJ" \
  -ngl 999 -fa on -ctk "$KV_TYPE" -ctv "$KV_TYPE" -np 1 --cache-ram 0 -c "$CTX" \
  --host 127.0.0.1 --port "$PORT" --no-webui --reasoning off "$@" > "$LOG" 2>&1 &
SERVER_PID=$!

echo "loading $MODEL (log: $LOG)"
until [ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 2 "http://127.0.0.1:$PORT/health")" = 200 ]; do
  kill -0 "$SERVER_PID" 2>/dev/null || { echo "server exited during load, see $LOG" >&2; tail -20 "$LOG" >&2; exit 1; }
  sleep 1
done

python3 "$HERE/kv-paging-chat.py" "$PORT" "$PROMPT" "$OUT"
RC=$?

echo "--- paging in the server log ---"
grep -E "transient vision|transient_page_out|page_in: resident|projector loaded|not enough memory" "$LOG" | head -40
exit "$RC"
