mkdir -p fatbin-b
for image in fatbin/*.fatbin; do
  [[ ${image##*/} == qwen4_moe_batch.fatbin ]] || ln -f "$image" "fatbin-b/${image##*/}"
done
root=$PWD
cd candidate
flags=(-D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__
       -D__CUDA_NO_HALF2_OPERATORS__ --expt-relaxed-constexpr -std=c++20 -O3 --fmad=false -Xptxas=-v
       -I zig/kernels/cuda -fatbin)
for target in 121a 120a; do
  for name in qwen4_moe_batch flashnext_batch; do
    shape=()
    [[ $name == qwen4_moe_batch ]] && shape=(-DFN_GDN_VALUE_HEADS=32)
    output="$root/$name-sm$target.fatbin"
    [[ $target != 121a || $name != qwen4_moe_batch ]] || output="$root/fatbin-b/$name.fatbin"
    /usr/local/cuda/bin/nvcc "${flags[@]}" "${shape[@]}" -gencode="arch=compute_$target,code=sm_$target" \
      zig/kernels/cuda/flashnext_batch.cu -o "$output" > "$root/$name-sm$target.ptxas.log" 2>&1
    /usr/local/cuda/bin/cuobjdump --dump-resource-usage "$output" > "$root/$name-sm$target.resources"
  done
done
