#!/usr/bin/env bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
B=/scratch/work/tensorfold-sm120/bin
$B/tf-cuda-test info; echo "rc_info=$?"
for t in fitq-contract qwen4 route-rows experts-rows act-rows block absorb-batch; do
  s=$(date +%s.%N); echo "=== $t"; $B/tf-cuda-test $t; rc=$?; echo "rc_$t=$rc wall=$(awk -v a=$s -v b=$(date +%s.%N) "BEGIN{printf \"%.1f\", b-a}")s"
done
