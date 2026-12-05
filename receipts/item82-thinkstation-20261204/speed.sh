#!/usr/bin/env bash
# usage: speed.sh LABEL DRAFTER CONTEXTS CONCS [WORKLOADS]
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
cd /scratch/work/tensorfold-sm120/run
exec python3 -u speed_receipt.py --base-url http://127.0.0.1:18982/v1 --model qwen4-fitq-4p0 --engine tensorfold-fitq-e8d655b3-sm120 \
  --quant fitq-4.00bpw-r4096 --card rtxpro6000-thinkstation --drafter "$2" --contexts "$3" --concurrency "$4" --workloads "${5:-code,prose,structured}" \
  --reps 3 --max-tokens 400 --temperature 0 --calibrate-prompts --clocks stock --out "speed_$1.json"
