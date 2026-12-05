#!/usr/bin/env bash
# usage: kl_eval.sh QUANT_DIR OUT_JSON [extra fitq eval args]
export PATH="/usr/local/cuda/bin:$PATH" CUDA_HOME=/usr/local/cuda
export PYTHONPATH="<work>/qwen4-fitq:<work>/qwen4-fitq/fitq"
export FITQ_CODE_PATHS="qwen4=quant.fitq.qwen4_family:Qwen4Arch" FITQ_FAMILY_MODULES="quant.fitq.qwen4_family" FITQ_EXTRA_MODEL_DIRS="<work>/qwen4-fitq/quant/fitq/models"
q=$1; out=$2; shift 2
cd <work>/qwen4-fitq
exec python3 -u -m fitq eval --orig <models>/Qwen4-35B-A3B --quant "$q" \
  --model-settings <work>/qwen4-fitq/quant/fitq/models/qwen4_moe.json --out "$out" "$@"
