#!/usr/bin/env bash
export LC_ALL=C CUDA_HOME=/usr/local/cuda PYTHONUNBUFFERED=1 PATH=/usr/local/cuda/bin:/home/lasse/venv-fitq/bin:$PATH
export FITQ_ROOT=/home/lasse/runs/20261204-fitq-42d29304-gate42/fitq FITQ_CACHE_DIR=/home/lasse/runs/20261204-fitq-42d29304-gate42/fitq_cache FITQ_CODE_PATHS=qwen4=quant.fitq.qwen4_family:Qwen4Arch FITQ_FAMILY_MODULES=quant.fitq.qwen4_family FITQ_EXTRA_MODEL_DIRS=/home/lasse/runs/20261204-fitq-42d29304-gate42/control/quant/fitq/models
export PYTHONPATH=/home/lasse/transformers-qwen4/site:/home/lasse/runs/20261204-fitq-42d29304-gate42/control:/home/lasse/runs/20261204-fitq-42d29304-gate42/fitq
cd /home/lasse/runs/20261204-fitq-42d29304-gate42/fitq
exec /home/lasse/venv-fitq/bin/python -u -m fitq eval --orig /home/lasse/models/Qwen--Qwen4-35B-A3B --quant /home/lasse/runs/20261204-qwen4-35b-a3b-5p00-42d29304/out/model.fitq --model-settings /home/lasse/runs/20261204-fitq-42d29304-gate42/control/quant/fitq/models/qwen4_moe.json --out /home/lasse/runs/20261204-item131-fitq-5p00-serve/kl_5p00_default6.json
