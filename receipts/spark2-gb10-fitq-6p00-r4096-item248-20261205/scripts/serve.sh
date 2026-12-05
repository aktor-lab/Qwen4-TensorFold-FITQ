#!/usr/bin/env bash
dr=$1; ctx=$2; par=$3; shift 3
exec /home/lasse/qwen4-tf-build/out-fix/native/bin/tensorfold-native serve /home/lasse/runs/item248-20261205/out --host 127.0.0.1 --port 18943 --name qwen4-fitq-6p00 --backend cuda --no-update-check   --drafter "$dr" --context "$ctx" --parallel "$par" --no-thinking --prompt-cache-gib 0 "$@"
