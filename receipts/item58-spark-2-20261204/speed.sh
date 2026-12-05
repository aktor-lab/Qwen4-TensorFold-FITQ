#!/usr/bin/env bash
# usage: speed.sh LABEL DRAFTER CONTEXTS CONCS [WORKLOADS]
cd /home/lasse/runs/item58-20261204
exec python3 -u speed_receipt.py --base-url http://127.0.0.1:18943/v1 --model qwen4-fitq-4p0 --engine tensorfold-fitq-a755+e8d655b3 \
  --quant fitq-4.00bpw-24gb-spark-r4096 --card spark-2-gb10 --drafter "$2" --contexts "$3" --concurrency "$4" --workloads "${5:-code,prose,structured}" \
  --reps 3 --max-tokens 400 --temperature 0 --calibrate-prompts --clocks stock --out "speed_$1.json"
