#!/usr/bin/env bash
dr=$1; shift
exec /home/lasse/runs/20261204-item131-fitq-5p00-serve/bin/tensorfold-native serve /home/lasse/runs/20261204-item131-fitq-5p00-serve/pack --host 127.0.0.1 --port 18943 --name qwen4-fitq-5p00 --backend cuda --no-update-check   --drafter "$dr" --context 16384 --parallel 8 --no-thinking --prompt-cache-gib 0 "$@"
