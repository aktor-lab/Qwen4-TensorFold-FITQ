#!/usr/bin/env bash
# Internal run: BF16 vs FITQ 6.00 bpw 96gb KL eval, same methodology as internal run (fitq eval defaults: bundled 6-domain held-out set, 32 x 2048, A8, bf16, qwen4_moe.json settings)
set -euo pipefail
export CUDA_HOME=/usr/local/cuda
export PATH="/usr/local/cuda/bin:$PATH"
export PYTHONPATH="$HOME/transformers-qwen4/site:$HOME/fla-test-0412/site:$HOME/qwen4:$HOME/fitq"
export FITQ_ROOT="$HOME/fitq"
export FITQ_FLA_SITE="$HOME/fla-test-0412/site"
PY="$HOME/venv-fitq/bin/python"
# quantizer settings kept private
