#!/bin/bash
# Item 180 step a: isolated morrowmake/fitq@c3dcb3ed checkout + patch apply check (Lasse/Maxrio9 & Niklas Lenz/Nipale-ai)
set -uo pipefail
R=$HOME/runs/20261204-item180-fitq-c3dcb3ed
C=c3dcb3edd24f40d15eb27a9f534e006f8ad32f49
P=42d293043cdadb4f9cf901acc81253c8e68dbe0d
cd "$R"
[[ -d control ]] || git clone -q ctl.bundle control
git -C control log -1 --oneline
if [[ ! -d fitq ]]; then
  git clone -q --reference-if-able "$HOME/runs/20261204-fitq-42d29304-gate42/fitq" --dissociate https://github.com/Morrowmake/fitq fitq || exit 2
fi
cd fitq
git fetch -q origin || true
git checkout -q "$C" || exit 3
git log -1 --format='HEAD %H %s'
echo "== log $P..$C"; git log --oneline "$P..$C"
echo "== diffstat"; git diff --stat "$P" "$C"
PATCH=$R/control/quant/fitq/patches/0001-qwen4-sm121-42d29304.patch
sha256sum "$PATCH"
echo "== apply --check"; git apply --check -v "$PATCH" 2>&1; echo "apply_check_rc=$?"
echo "== 3way check"; git apply --check --3way "$PATCH" 2>&1; echo "apply3_rc=$?"
echo "== overlap of patched files with upstream delta"
git diff --name-only "$P" "$C" | grep -Fx -f <(grep '^+++ b/' "$PATCH" | sed 's#^+++ b/##') || echo none
git diff "$P" "$C" -- fitq/budget/auto_sensitivity.py > "$R/upstream_auto_sensitivity.diff"; wc -l "$R/upstream_auto_sensitivity.diff"
