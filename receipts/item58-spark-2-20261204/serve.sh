#!/usr/bin/env bash
# usage: serve.sh DRAFTER CONTEXT PARALLEL [extra...]   DRAFTER: off|<dir>
dr=$1; ctx=$2; par=$3; shift 3
exec /home/lasse/qwen4-tf-build/out-fix/native/bin/tensorfold-native serve /home/lasse/runs/20261204-qwen4-35b-a3b-24gb-spark/out-r4096 \
  --host 127.0.0.1 --port 18943 --name qwen4-fitq-4p0 --backend cuda --no-update-check \
  --drafter "$dr" --context "$ctx" --parallel "$par" --no-thinking --prompt-cache-gib 0 "$@"
