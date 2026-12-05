# Item #128 env (Lasse / Maxrio9 and Niklas Lenz / Nipale-ai): FITQ 42d29304 + sm121 patch, isolated control snapshot.
export CUDA_HOME=/usr/local/cuda PATH="/usr/local/cuda/bin:$PATH"
export PYTHONPATH="$HOME/transformers-qwen4/site"
export FITQ_ROOT="$HOME/fitq-42d29304" FITQ_FLA_SITE="$HOME/fla-test-0412/site" PYTHONUNBUFFERED=1
D=/home/lasse/runs/item128-20261204; C=$D/control; PY="$HOME/venv-fitq/bin/python"
M="$HOME/models/Qwen--Qwen4-35B-A3B"; OUT=$D/out
