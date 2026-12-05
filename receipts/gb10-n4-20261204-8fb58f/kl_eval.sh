#!/usr/bin/env bash
# Item #95: BF16 vs FITQ 6.00 bpw 96gb KL eval, same methodology as Item #43 (fitq eval defaults: bundled 6-domain held-out set, 32 x 2048, A8, bf16, qwen4_moe.json settings)
set -euo pipefail
export CUDA_HOME=/usr/local/cuda
export PATH="/usr/local/cuda/bin:$PATH"
export PYTHONPATH="$HOME/transformers-qwen4/site:$HOME/fla-test-0412/site:$HOME/qwen4:$HOME/fitq"
export FITQ_ROOT="$HOME/fitq"
export FITQ_FLA_SITE="$HOME/fla-test-0412/site"
PY="$HOME/venv-fitq/bin/python"
exec "$PY" -u "$HOME/qwen4/quant/fitq/run_fitq.py" eval \
  --model "$HOME/models/Qwen--Qwen4-35B-A3B" \
  --out "$HOME/runs/item95-20261204/kl_6p0_96gb_default6.json" \
  --fitq-root "$HOME/fitq" --python "$PY" --fla-site "$HOME/fla-test-0412/site" \
  --orig "$HOME/models/Qwen--Qwen4-35B-A3B" \
  --quant "$HOME/runs/20261204-qwen4-35b-a3b-96gb/out/model.fitq"
