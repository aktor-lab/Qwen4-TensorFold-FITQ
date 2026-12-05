#!/usr/bin/env bash
# usage: serve.sh DRAFTER CONTEXT PARALLEL [extra...]   DRAFTER: off|<dir>
dr=$1; ctx=$2; par=$3; shift 3
exec <work>/bin/tensorfold-native serve <work>/runs/item66-20261204/serve-model \
  --host 127.0.0.1 --port 18966 --name qwen4-fitq-6p0 --backend cuda --no-update-check \
  --drafter "$dr" --context "$ctx" --parallel "$par" --no-thinking --prompt-cache-gib 0 "$@"
