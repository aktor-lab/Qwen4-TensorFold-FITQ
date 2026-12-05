#!/usr/bin/env bash
set -o pipefail
cd /scratch/work/tensorfold-sm120/src
export PATH=/scratch/work/tensorfold-sm120/toolchain/zig-x86_64-linux-0.17.0:/usr/local/cuda/bin:$PATH
O="-Doptimize=safe -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=120 -Dcommit=e8d655b3858df49e6c7b95984b8ced2f38b207be"
echo "start $(date -Is)"
nice -n 5 zig build native $O && echo NATIVE_OK
nice -n 5 zig build install-cuda-test $O && echo CUDATEST_OK
nice -n 5 zig build fitq-admit $O && echo ADMIT_OK
echo "end $(date -Is)"
