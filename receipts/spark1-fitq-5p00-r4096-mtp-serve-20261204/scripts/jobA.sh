#!/usr/bin/env bash
# Item #131 job A: sha check + tf-fitq-admit --card-cap 32 + fitq eval KL/top-1 vs local BF16 (memguarded).
set -u
R=/home/lasse/runs/20261204-item131-fitq-5p00-serve
P=/home/lasse/runs/20261204-qwen4-35b-a3b-5p00-42d29304/out
G=/home/lasse/runs/20261204-fitq-42d29304-gate42
cd "$R"; chmod +x guarded.sh
echo "== sha256"; (cd "$P" && sha256sum -c model.fitq.sha256) 2>&1 | tee sha256_check.log
echo "== admit"; bin/tf-fitq-admit "$P/model.fitq" --card-cap 32 > admit_cap32.log 2>&1; echo "admit_rc=$?" | tee -a admit_cap32.log; tail -5 admit_cap32.log
cat > kl_eval.sh <<EOS
#!/usr/bin/env bash
export LC_ALL=C CUDA_HOME=/usr/local/cuda PYTHONUNBUFFERED=1 PATH=/usr/local/cuda/bin:/home/lasse/venv-fitq/bin:\$PATH
export FITQ_ROOT=$G/fitq FITQ_CACHE_DIR=$G/fitq_cache FITQ_CODE_PATHS=qwen4=quant.fitq.qwen4_family:Qwen4Arch FITQ_FAMILY_MODULES=quant.fitq.qwen4_family FITQ_EXTRA_MODEL_DIRS=$G/control/quant/fitq/models
export PYTHONPATH=/home/lasse/transformers-qwen4/site:$G/control:$G/fitq
cd $G/fitq
exec /home/lasse/venv-fitq/bin/python -u -m fitq eval --orig /home/lasse/models/Qwen--Qwen4-35B-A3B --quant $P/model.fitq --model-settings $G/control/quant/fitq/models/qwen4_moe.json --out $R/kl_5p00_default6.json
EOS
chmod +x kl_eval.sh
echo "== kl"; ./guarded.sh kl_5p00 -- ./kl_eval.sh
grep -E "Forward KL|Top-1|Perplexity|HC flips" kl_5p00.log
