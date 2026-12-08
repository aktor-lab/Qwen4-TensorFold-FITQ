#!/usr/bin/env bash
# Dry-run checks for tools/start.sh UX defaults. No GPU, no CUDA and no network needed.
# Equal collaborators: Lasse (Maxrio9 / @lasse_ai) & Niklas Lenz (Nipale-ai / @niklaslenz_ai)
#   bash tests/start_dry_run_test.sh
set -uo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
START="$ROOT_DIR/tools/start.sh"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/fitq-start-test.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

FAILS=0
pass() { echo "PASS $1"; }
fail() { echo "FAIL $1"; FAILS=$((FAILS + 1)); }

run_start() { # out-file err-file args...
  local out="$1" err="$2"; shift 2
  "$START" --ignore-card-check --dry-run "$@" >"$out" 2>"$err"
}

# 1. Default mode across all 3 presets (high-RAM mock so PLE_HOLD is deterministic)
for preset in rtx-pro-6000 dgx-spark dgx-spark-quality; do
  if FITQ_HOST_MEM_KIB=$((64 * 1024 * 1024)) TF_FLASHNEXT_PLE_HOLD="" run_start "$TMP/$preset.out" "$TMP/$preset.err" --preset "$preset" \
    && grep -q -- "--kv-cache fp8" "$TMP/$preset.out" \
    && ! grep -q -- "--prompt-cache-gib" "$TMP/$preset.out" \
    && ! grep -q -- "--no-thinking" "$TMP/$preset.out"; then
    if [[ "$preset" == "dgx-spark-quality" ]]; then
      if grep -q -- "--context 16384 --parallel 8" "$TMP/$preset.out"; then
        pass "1.$preset default flags (--context 16384 --parallel 8 --kv-cache fp8, thinking+cache ON)"
      else
        fail "1.$preset context/parallel"; cat "$TMP/$preset.out"
      fi
    else
      if grep -q -- "--context 132096 --parallel 4" "$TMP/$preset.out"; then
        pass "1.$preset default flags (--context 132096 --parallel 4 --kv-cache fp8, thinking+cache ON)"
      else
        fail "1.$preset context/parallel"; cat "$TMP/$preset.out"
      fi
    fi
  else
    fail "1.$preset default mode"; cat "$TMP/$preset.out" "$TMP/$preset.err"
  fi
done

# 2. --bench mode appends --no-thinking --prompt-cache-gib 0
for preset in rtx-pro-6000 dgx-spark dgx-spark-quality; do
  if FITQ_HOST_MEM_KIB=$((64 * 1024 * 1024)) TF_FLASHNEXT_PLE_HOLD="" run_start "$TMP/$preset.bench.out" "$TMP/$preset.bench.err" --preset "$preset" --bench \
    && grep -q -- "--no-thinking --prompt-cache-gib 0" "$TMP/$preset.bench.out" \
    && grep -q -- "--kv-cache fp8" "$TMP/$preset.bench.out"; then
    pass "2.$preset --bench appends --no-thinking --prompt-cache-gib 0"
  else
    fail "2.$preset --bench mode"; cat "$TMP/$preset.bench.out" "$TMP/$preset.bench.err"
  fi
done

# 3. Override -- --kv-cache bf16 does not duplicate --kv-cache fp8
if FITQ_HOST_MEM_KIB=$((64 * 1024 * 1024)) TF_FLASHNEXT_PLE_HOLD="" run_start "$TMP/kv.out" "$TMP/kv.err" --preset rtx-pro-6000 -- --kv-cache bf16 \
  && grep -q -- "--kv-cache bf16" "$TMP/kv.out" \
  && ! grep -q -- "--kv-cache fp8" "$TMP/kv.out"; then
  pass "3 -- --kv-cache bf16 suppresses default --kv-cache fp8"
else
  fail "3 -- --kv-cache bf16 override"; cat "$TMP/kv.out" "$TMP/kv.err"
fi

# 4. Low-RAM mock (< 48 GiB) sets TF_FLASHNEXT_PLE_HOLD=mapped + prints [start] log note
if FITQ_HOST_MEM_KIB=$((32 * 1024 * 1024)) env -u TF_FLASHNEXT_PLE_HOLD "$START" --ignore-card-check --dry-run --preset rtx-pro-6000 >"$TMP/low.out" 2>"$TMP/low.err" \
  && grep -q "TF_FLASHNEXT_PLE_HOLD=mapped" "$TMP/low.out" \
  && grep -q "TF_FLASHNEXT_PLE_HOLD=mapped" "$TMP/low.err" \
  && grep -q "TF_FLASHNEXT_PLE_HOLD=anon" "$TMP/low.err"; then
  pass "4 low-RAM mock (32 GiB) sets TF_FLASHNEXT_PLE_HOLD=mapped and logs note"
else
  fail "4 low-RAM mock"; cat "$TMP/low.out" "$TMP/low.err"
fi

# 5. High-RAM mock (>= 48 GiB) does not set TF_FLASHNEXT_PLE_HOLD=mapped
if FITQ_HOST_MEM_KIB=$((64 * 1024 * 1024)) env -u TF_FLASHNEXT_PLE_HOLD "$START" --ignore-card-check --dry-run --preset rtx-pro-6000 >"$TMP/high.out" 2>"$TMP/high.err" \
  && ! grep -q "TF_FLASHNEXT_PLE_HOLD=mapped" "$TMP/high.out"; then
  pass "5 high-RAM mock (64 GiB) does not set TF_FLASHNEXT_PLE_HOLD=mapped"
else
  fail "5 high-RAM mock"; cat "$TMP/high.out" "$TMP/high.err"
fi

# 6. Caller override TF_FLASHNEXT_PLE_HOLD=anon is respected on low-RAM host
if FITQ_HOST_MEM_KIB=$((32 * 1024 * 1024)) TF_FLASHNEXT_PLE_HOLD=anon run_start "$TMP/anon.out" "$TMP/anon.err" --preset rtx-pro-6000 \
  && ! grep -q "TF_FLASHNEXT_PLE_HOLD=mapped" "$TMP/anon.out" \
  && ! grep -q "TF_FLASHNEXT_PLE_HOLD=mapped" "$TMP/anon.err"; then
  pass "6 caller TF_FLASHNEXT_PLE_HOLD=anon respected on low-RAM host"
else
  fail "6 caller TF_FLASHNEXT_PLE_HOLD=anon override"; cat "$TMP/anon.out" "$TMP/anon.err"
fi

if [[ "$FAILS" -eq 0 ]]; then
  echo "All start.sh dry-run checks passed."
else
  echo "$FAILS start.sh dry-run check(s) failed."
  exit 1
fi
