#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
[[ $(hostname -s) == DGX Spark #2 ]]
root=$PWD
staged=$HOME/runs/item71-20261204
base=e8d655b3858df49e6c7b95984b8ced2f38b207be
nv=/usr/local/cuda/bin
zig=$staged/zig-aarch64-linux-0.17.0/zig
mkdir -p evidence fatbin
exec 9>/tmp/gpu.lock
flock -w 120 9
[[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]
if [[ ! -d src/.git ]]; then
    git clone --quiet "$staged/base.bundle" src
fi
git -C src checkout --quiet --detach --force "$base"
git -C src apply --check "$root/stage1.patch"
git -C src apply "$root/stage1.patch"
git -C src diff --check
for image in "$staged"/baseline/fatbin/*.fatbin; do
    [[ ${image##*/} == fitq_mix.fatbin ]] || ln -f "$image" "fatbin/${image##*/}"
done
cd src
args=(-fatbin -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__
    -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__
    --expt-relaxed-constexpr -std=c++20 -O3 -gencode=arch=compute_121a,code=sm_121a -Xptxas=-v)
"$nv/cuobjdump" --dump-resource-usage "$staged/baseline/fatbin/fitq_mix.fatbin" > "$root/evidence/base.resources"
taskset -c 12-19 "$nv/nvcc" "${args[@]}" -I zig/kernels/cuda zig/kernels/cuda/fitq_mix.cu -o "$root/fatbin/fitq_mix.fatbin" > "$root/evidence/stage1.ptxas" 2>&1
"$nv/cuobjdump" --dump-resource-usage "$root/fatbin/fitq_mix.fatbin" > "$root/evidence/stage1.resources"

if ! grep -A 2 -E "Function properties for tf_fitq_moe_(gu|dn)10_l3$" "$root/evidence/stage1.ptxas" \
    | python3 -c 'import re,sys; rows=re.findall(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads",sys.stdin.read()); sys.exit(not (len(rows)==2 and all(max(map(int,row)) <= 64 for row in rows)))'; then
    echo "Stage 1 failed the exploratory spill ceiling. No server build or GPU run."
    exit 3
fi
taskset -c 12-19 "$zig" build native -Dsm=121a -Dfatbins="$root/fatbin" --prefix "$root/candidate" -j6 --summary all > "$root/evidence/build.log" 2>&1
sha256sum "$staged/baseline/native/bin/tensorfold-native" "$staged/baseline/fatbin/fitq_mix.fatbin" "$root/candidate/native/bin/tensorfold-native" "$root/fatbin/fitq_mix.fatbin" > "$root/evidence/binaries.sha256"
