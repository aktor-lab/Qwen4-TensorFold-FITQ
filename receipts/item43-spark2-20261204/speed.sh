#!/usr/bin/env bash
# usage: speed.sh LABEL DRAFTER CONTEXTS CONCS [WORKLOADS]
cd /home/lasse/qwen4-fitq/runs/item43-20261204
exec python3 -u speed_receipt.py --base-url http://127.0.0.1:18943/v1 --model qwen4-fitq-4p0 --engine tensorfold-fitq-a755+e8d655b3 \
  --quant fitq-4.00bpw-r4096 --card spark2-gb10 --drafter "$2" --contexts "$3" --concurrency "$4" --workloads "${5:-code,prose,structured}" \
  --reps 3 --max-tokens 400 --temperature 0 --calibrate-prompts --clocks stock --out speed_$1.json
