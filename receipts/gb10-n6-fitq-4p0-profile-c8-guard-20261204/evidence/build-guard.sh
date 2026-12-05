#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
[[ $(hostname -s) == DGX Spark #2 ]]
exec 9>/tmp/gpu.lock
flock -w 3600 9
base=$HOME/runs/item71-20261204
sha=e8d655b3858df49e6c7b95984b8ced2f38b207be
if [[ ! -d candidate-src/.git ]]; then
    git clone --quiet "$base/base.bundle" candidate-src
fi
cd candidate-src
git checkout --quiet --detach "$sha"
if ! git apply --reverse --check ../skip-plain-ingest.patch 2>/dev/null; then
    git apply --check ../skip-plain-ingest.patch
    git apply ../skip-plain-ingest.patch
fi
git diff --check
zig=$base/zig-aarch64-linux-0.17.0/zig
"$zig" fmt --check zig/src/families/flashnext/{dflash_load.zig,cuda_lanes_dflash.zig} zig/src/platform/environment.zig
# The pinned dflash.zig has an existing blank line before its test block.
"$zig" fmt --stdin < zig/src/families/flashnext/dflash.zig > /dev/null
taskset -c 12-19 "$zig" build native -Dsm=121a -Dfatbins="$base/baseline/fatbin" --prefix "$PWD/../candidate-build" -j6 --summary all
sha256sum ../candidate-build/native/bin/tensorfold-native > ../candidate-binary.sha256
