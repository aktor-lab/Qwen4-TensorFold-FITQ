#!/usr/bin/env bash
export LC_ALL=C CUDA_HOME=/usr/local/cuda PYTHONUNBUFFERED=1 PATH=/usr/local/cuda/bin:<work>/venv-fitq/bin:$PATH
export FITQ_ROOT=<work>/runs/20261204-fitq-42d29304-gate42/fitq FITQ_CACHE_DIR=<work>/runs/20261204-fitq-42d29304-gate42/fitq_cache FITQ_CODE_PATHS=qwen4=quant.fitq.qwen4_family:Qwen4Arch FITQ_FAMILY_MODULES=quant.fitq.qwen4_family FITQ_EXTRA_MODEL_DIRS=<work>/runs/20261204-fitq-42d29304-gate42/control/quant/fitq/models
export PYTHONPATH=<work>/transformers-qwen4/site:<work>/runs/20261204-fitq-42d29304-gate42/control:<work>/runs/20261204-fitq-42d29304-gate42/fitq
cd <work>/runs/20261204-fitq-42d29304-gate42/fitq
exec python -u -m fitq eval --orig <models>/Qwen--Qwen4-35B-A3B --quant <work>/runs/20261204-qwen4-35b-a3b-5p00-42d29304/out/model.fitq --model-settings <work>/runs/20261204-fitq-42d29304-gate42/control/quant/fitq/models/qwen4_moe.json --out <work>/runs/20261204-item131-fitq-5p00-serve/kl_5p00_default6.json
