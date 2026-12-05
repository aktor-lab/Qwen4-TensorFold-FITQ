#!/usr/bin/env bash
# usage: serve.sh DRAFTER CONTEXT PARALLEL [extra...]   DRAFTER: off|<dir>
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
dr=$1; ctx=$2; par=$3; shift 3
exec /scratch/work/tensorfold-sm120/bin/tensorfold-native serve /scratch/models/tf-fitq/Qwen4-35B-A3B-fitq-4p0-r4096 \
  --host 127.0.0.1 --port 18982 --name qwen4-fitq-4p0 --backend cuda --no-update-check \
  --drafter "$dr" --context "$ctx" --parallel "$par" --no-thinking --prompt-cache-gib 0 "$@"
