#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
[[ $(hostname -s) == DGX Spark #2 ]]
root=$PWD
staged=$HOME/runs/item71-20261204
base=e8d655b3858df49e6c7b95984b8ced2f38b207be
nv=/usr/local/cuda/bin
exec 9>/tmp/gpu.lock
flock -w 1800 9
[[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]
if [[ ! -d baseline-src/.git ]]; then
    git clone --quiet "$staged/base.bundle" baseline-src
fi
git -C baseline-src checkout --quiet --detach "$base"
cd baseline-src
taskset -c 12-19 "$nv/nvcc" -fatbin -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ \
    -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__ --expt-relaxed-constexpr -std=c++20 \
    -O3 -gencode=arch=compute_121a,code=sm_121a -Xptxas=-v -I zig/kernels/cuda \
    zig/kernels/cuda/fitq_mix.cu -o "$root/evidence/base-rebuilt.fatbin" > "$root/evidence/base.ptxas" 2>&1
"$nv/cuobjdump" --dump-resource-usage "$root/evidence/base-rebuilt.fatbin" > "$root/evidence/base-rebuilt.resources"
sha256sum "$root/evidence/base-rebuilt.fatbin" "$staged/baseline/fatbin/fitq_mix.fatbin" > "$root/evidence/base-fatbins.sha256"
