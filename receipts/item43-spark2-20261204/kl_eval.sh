#!/usr/bin/env bash
# usage: kl_eval.sh QUANT_DIR OUT_JSON [extra fitq eval args]
export PATH="/usr/local/cuda/bin:$PATH" CUDA_HOME=/usr/local/cuda
export PYTHONPATH="/home/lasse/qwen4-fitq:/home/lasse/qwen4-fitq/fitq"
export FITQ_CODE_PATHS="qwen4=quant.fitq.qwen4_family:Qwen4Arch" FITQ_FAMILY_MODULES="quant.fitq.qwen4_family" FITQ_EXTRA_MODEL_DIRS="/home/lasse/qwen4-fitq/quant/fitq/models"
q=$1; out=$2; shift 2
cd /home/lasse/qwen4-fitq
exec python3 -u -m fitq eval --orig /home/lasse/qwen4-fitq/models/Qwen4-35B-A3B --quant "$q" \
  --model-settings /home/lasse/qwen4-fitq/quant/fitq/models/qwen4_moe.json --out "$out" "$@"
