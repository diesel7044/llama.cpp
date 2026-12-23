#!/usr/bin/env bash
# Unit tests of KV paging, transient vision and elastic KV on tiny random models (a few MB, no downloads).
#
# Usage: tools/kv-paging/run-tests.sh [build_dir] [device ...]
#   build_dir  a configured and built tree (default: build); needs the targets test-llama-archs,
#              test-memory-paging, test-transient-vision and test-kv-elastic
#   device     backend device names as printed by llama.cpp, e.g. Vulkan0, CUDA0, Metal, CPU (default: CPU)
#
# Every test compares logits and embeddings bit for bit against a run without paging or elastic KV.
# Exit code 0 if all tests pass.
set -uo pipefail

BUILD=${1:-build}
shift || true
DEVICES=("$@")
[ "${#DEVICES[@]}" -gt 0 ] || DEVICES=(CPU)

BIN=$BUILD/bin
for t in test-llama-archs test-memory-paging test-transient-vision test-kv-elastic; do
  [ -x "$BIN/$t" ] || { echo "missing $BIN/$t: build it with: cmake --build $BUILD --target $t" >&2; exit 2; }
done

WORK=$(mktemp -d "${TMPDIR:-/tmp}/kv-paging-tests.XXXXXX") || exit 2
MODELS=$WORK/models
SPILL=$WORK/spill
mkdir -p "$MODELS" "$SPILL"
trap 'rm -rf -- "$WORK"' EXIT

echo "== generating tiny random models in $MODELS"
"$BIN/test-llama-archs" -a '^(qwen4exp|qwen35|llama)$' -s 1 -o "$MODELS" >/dev/null || exit 1
M=(-m "$MODELS/qwen4exp-moe.gguf" -m "$MODELS/qwen35-dense.gguf" -m "$MODELS/llama-dense.gguf")

RC=0
for dev in "${DEVICES[@]}"; do
  for args in "" "--split" "--split --kv-type q4_0"; do
    echo "== test-memory-paging $dev $args"
    # shellcheck disable=SC2086
    "$BIN/test-memory-paging" -b "$dev" $args --spill-dir "$SPILL" "${M[@]}" | tail -1
    [ "${PIPESTATUS[0]}" -eq 0 ] || RC=1
  done
  for kv in f16 q4_0; do
    echo "== test-transient-vision $dev $kv"
    LLAMA_KV_PAGING=1 "$BIN/test-transient-vision" -b "$dev" -c 65536 --kv-type "$kv" --spill-dir "$SPILL" "${M[@]}" \
      | grep -E "paged out during|OK:|FAILED:|FAIL "
    [ "${PIPESTATUS[0]}" -eq 0 ] || RC=1
  done
  # flash attention off: the V cache is transposed and the resize copies it row by row
  for args in "--kv-type f16" "--kv-type f16 --fa off" "--kv-type q4_0"; do
    echo "== test-kv-elastic $dev $args"
    # shellcheck disable=SC2086
    "$BIN/test-kv-elastic" -b "$dev" $args "${M[@]}" | grep -E "grows|OK:|FAILED:|FAIL "
    [ "${PIPESTATUS[0]}" -eq 0 ] || RC=1
  done
done

left=$(ls -A "$SPILL")
if [ -n "$left" ]; then
  echo "FAIL: spill files left behind: $left"
  RC=1
fi
[ "$RC" -eq 0 ] && echo "ALL PASSED" || echo "SOME TESTS FAILED"
exit "$RC"
