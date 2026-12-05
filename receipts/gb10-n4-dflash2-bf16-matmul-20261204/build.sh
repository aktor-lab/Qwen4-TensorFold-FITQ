#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
[[ $(hostname -s) == DGX Spark #4 ]]
root=$PWD
export CUDA_VISIBLE_DEVICES=
export NVIDIA_VISIBLE_DEVICES=void
exec 9>/tmp/gpu.lock
flock -w 120 9
[[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]
nv=/usr/local/cuda/bin
zig=$root/zig-0.17.0/zig
mkdir -p evidence
cd src
git apply "$root/candidate.patch"
args=(-fatbin -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__
  -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__
  --expt-relaxed-constexpr -std=c++20 -O3 -gencode=arch=compute_121a,code=sm_121a -Xptxas=-v)
mv "$root/fatbin/glm_mm.fatbin" "$root/evidence/item99-glm-mm.fatbin"
"$nv/cuobjdump" --dump-resource-usage "$root/evidence/item99-glm-mm.fatbin" > "$root/evidence/item99.resources"
taskset -c 12-19 "$nv/nvcc" "${args[@]}" -I zig/kernels/cuda zig/kernels/cuda/glm_mm.cu \
  -o "$root/fatbin/glm_mm.fatbin" > "$root/evidence/glm-mm.ptxas" 2>&1
"$nv/cuobjdump" --dump-resource-usage "$root/fatbin/glm_mm.fatbin" > "$root/evidence/glm-mm.resources"
python3 "$root/audit.py" > "$root/evidence/tier0.json"
python3 "$root/audit.py" | tee "$root/evidence/tier0.json"
taskset -c 12-19 "$zig" build test-qwen4-cuda-exact-host test-qwen4-gdn-host -j6 --summary all > "$root/evidence/host-tests.log" 2>&1
taskset -c 12-19 "$zig" build native -Dsm=121a -Dfatbins="$root/fatbin" --prefix "$root/build" -j6 --summary all > "$root/evidence/build.log" 2>&1
sha256sum "$root/build/native/bin/tensorfold-native" "$root/fatbin/glm_mm.fatbin" > "$root/evidence/binaries.sha256"
