#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
[[ $(hostname -s) == spark-c5ed ]]
for image in fatbin-b/*.fatbin; do
  mkdir -p fatbin-final
  [[ ${image##*/} == flashnext_attn.fatbin ]] || ln -f "$image" "fatbin-final/${image##*/}"
done
root=$PWD
cd final
flags=(-D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__
       -D__CUDA_NO_HALF2_OPERATORS__ --expt-relaxed-constexpr -std=c++20 -O3 --fmad=false --ftz=false
       --prec-div=true --prec-sqrt=true -Xptxas=-v -I zig/kernels/cuda -fatbin)
for target in 121a 120a; do
  output="$root/flashnext-attn-sm$target.fatbin"
  [[ $target != 121a ]] || output="$root/fatbin-final/flashnext_attn.fatbin"
  taskset -c 12-19 /usr/local/cuda/bin/nvcc "${flags[@]}" -gencode="arch=compute_$target,code=sm_$target" \
    zig/kernels/cuda/flashnext_attn.cu -o "$output" > "$root/flashnext-attn-sm$target.ptxas.log" 2>&1
  taskset -c 12-19 /usr/local/cuda/bin/cuobjdump --dump-resource-usage "$output" > "$root/flashnext-attn-sm$target.resources"
done
