#!/usr/bin/env bash
# Dry-run checks for scripts/install.sh. No GPU, no CUDA and no build needed; it reads the pack header
# from Hugging Face once per case, so it needs network access to huggingface.co.
#   bash tests/install_dry_run_test.sh
# Cases:
#   1. --engine-dir is a git worktree (.git is a file): accepted, the pinned commit is checked out there.
#   2. --engine-dir is a plain folder without git: refused.
#   3. A build into a non-default --engine-dir: the start hint names --engine-bin, not --allow-unpinned-engine.
#   4. --engine-bin without --allow-unpinned-engine: refused, and no "WARNING: using ..." line.
#   5. --engine-bin with --allow-unpinned-engine: the WARNING line, and the start hint carries both flags.
set -uo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
INSTALL="$ROOT_DIR/scripts/install.sh"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/fitq-install-test.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

FAILS=0
pass() { echo "PASS $1"; }
fail() { echo "FAIL $1"; FAILS=$((FAILS + 1)); }

run_install() { # out-file, args...
  local out="$1"; shift
  "$INSTALL" --dry-run --preset rtx-pro-6000 --ignore-card-check --skip-weights --skip-aktor-verify \
    --no-grammar "$@" >"$out" 2>&1
}

git_q() { git -c user.name=test -c user.email=test -c init.defaultBranch=main "$@"; }

# A local repo with one commit and a worktree of it.
git_q init -q "$TMP/src"
git_q -C "$TMP/src" commit -q --allow-empty -m init
git_q -C "$TMP/src" worktree add -q "$TMP/worktree" 2>/dev/null
[[ -f "$TMP/worktree/.git" ]] || { echo "setup: worktree has no .git file"; exit 1; }

# 1. worktree engine dir
if run_install "$TMP/1.txt" --engine-dir "$TMP/worktree" \
  && grep -q "Checking out the pinned commit" "$TMP/1.txt" \
  && ! grep -q "is not a git checkout" "$TMP/1.txt"; then
  pass "1 worktree engine dir accepted"
else
  fail "1 worktree engine dir accepted"; sed 's/^/    /' "$TMP/1.txt" | tail -5
fi

# 2. plain folder without git
mkdir -p "$TMP/plain"
if ! run_install "$TMP/2.txt" --engine-dir "$TMP/plain" && grep -q "is not a git checkout" "$TMP/2.txt"; then
  pass "2 plain folder refused"
else
  fail "2 plain folder refused"; sed 's/^/    /' "$TMP/2.txt" | tail -5
fi

# 3. build into a non-default engine dir: the stamp is enough for start.sh
if grep -q "Launch: ./tools/start.sh --preset rtx-pro-6000 --engine-bin $TMP/worktree/out/native/bin/tensorfold-native" "$TMP/1.txt" \
  && ! grep -q -- "--allow-unpinned-engine" "$TMP/1.txt"; then
  pass "3 start hint after a build has no --allow-unpinned-engine"
else
  fail "3 start hint after a build has no --allow-unpinned-engine"; grep "Launch:" "$TMP/1.txt" | sed 's/^/    /'
fi

# 4 and 5. a given binary
printf '#!/bin/sh\n' >"$TMP/tensorfold-native"
chmod +x "$TMP/tensorfold-native"
run_install "$TMP/4.txt" --engine-bin "$TMP/tensorfold-native"
if grep -q -- "--engine-bin $TMP/tensorfold-native: this script cannot tell" "$TMP/4.txt" \
  && ! grep -q "WARNING: using" "$TMP/4.txt"; then
  pass "4 --engine-bin without the flag: refused, no WARNING line"
else
  fail "4 --engine-bin without the flag: refused, no WARNING line"; sed 's/^/    /' "$TMP/4.txt" | tail -5
fi
if run_install "$TMP/5.txt" --engine-bin "$TMP/tensorfold-native" --allow-unpinned-engine \
  && grep -q "WARNING: using $TMP/tensorfold-native as given (--allow-unpinned-engine)" "$TMP/5.txt" \
  && grep -q -- "--engine-bin $TMP/tensorfold-native --allow-unpinned-engine" "$TMP/5.txt"; then
  pass "5 --engine-bin with the flag: WARNING line, both flags in the start hint"
else
  fail "5 --engine-bin with the flag: WARNING line, both flags in the start hint"; sed 's/^/    /' "$TMP/5.txt" | tail -5
fi

# 6. Released pack status: 6.00, 5.00, 4.00, 3.50, 3.00 bpw and drafter available; dgx-spark-quality works.
HELPER="$ROOT_DIR/tools/fitq_presets.py"
if python3 "$HELPER" pack Qwen4-35B-A3B-FITQ-6.00bpw | grep -q "PACK_STATUS=available" \
  && python3 "$HELPER" pack Qwen4-35B-A3B-FITQ-5.00bpw | grep -q "PACK_STATUS=available" \
  && python3 "$HELPER" pack Qwen4-35B-A3B-FITQ-4.00bpw | grep -q "PACK_STATUS=available" \
  && python3 "$HELPER" pack Qwen4-35B-A3B-FITQ-3.50bpw | grep -q "PACK_STATUS=available" \
  && python3 "$HELPER" pack Qwen4-35B-A3B-FITQ-3.00bpw | grep -q "PACK_STATUS=available" \
  && python3 "$HELPER" pack Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw | grep -q "PACK_STATUS=available" \
  && "$INSTALL" --dry-run --preset dgx-spark-quality --ignore-card-check --skip-weights --skip-aktor-verify --no-grammar --engine-dir "$TMP/worktree" >"$TMP/6.txt" 2>&1 \
  && grep -q "Pack:       aktor-lab/Qwen4-35B-A3B-FITQ-6.00bpw (available)" "$TMP/6.txt"; then
  pass "6 released packs (6.00/5.00/4.00/3.50/3.00/drafter) available, dgx-spark-quality dry-run OK"
else
  fail "6 released packs status and dgx-spark-quality dry-run"; sed 's/^/    /' "$TMP/6.txt" 2>/dev/null | tail -5
fi

if [[ "$FAILS" -eq 0 ]]; then
  echo "All install.sh dry-run checks passed."
else
  echo "$FAILS install.sh dry-run check(s) failed."
  exit 1
fi
