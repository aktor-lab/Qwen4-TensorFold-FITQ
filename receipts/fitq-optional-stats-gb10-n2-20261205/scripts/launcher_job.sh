#!/usr/bin/env bash
# Internal run launcher gate (Lasse / Maxrio9 and Niklas Lenz / Nipale-ai, equal co-authors): pure Hugging Face download of
# aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw (no fitq_stats.json) + FITQ-6 DFlash2 drafter, served with the README one-liner
# (private recipe repo PR #2, d657bbfb). Step 0: the old binary (dd2cfe0a) must refuse the folder. Step 1: reference
# token IDs from the old binary on the full local pack (with fitq_stats.json), same one-liner flags. Step 2: new binary on
# the HF folder, token_check.py against the reference, then tools/verify.sh (aktor-verify 0.1.5).
set -u
export DIR=${DIR:?} LC_ALL=C PYTHONUNBUFFERED=1
D=$DIR; HF=$D/hf; OLD=$D/old/out/native/bin/tensorfold-native; NEW=$D/new/out/native/bin/tensorfold-native
LOCAL=$HOME/qwen4-fitq/out/Qwen4-35B-A3B-fitq-4p0-r4096; REC=$D/recipes; mkdir -p $D/runs $D/launcher
up() { for i in $(seq 1 400); do sleep 3; kill -0 "$(cat $D/runs/$1.pgid 2>/dev/null)" 2>/dev/null || { echo "DIED $1"; tail -8 $D/runs/$1.log; return 1; }
  curl -sf 127.0.0.1:8000/v1/models >/dev/null && { echo "UP $1 after $((i*3))s"; return 0; }; done; echo "TIMEOUT $1"; return 1; }
stop() { p=$(cat $D/runs/$1.pgid); kill -TERM -$p 2>/dev/null; for i in $(seq 1 90); do kill -0 $p 2>/dev/null || break; sleep 1; done
  kill -0 $p 2>/dev/null && { kill -KILL -$p; echo "KILLED $1"; }; sleep 3; cat $D/runs/$1.summary.json; }
cd "$HF"; ls -la Qwen4-35B-A3B-FITQ-4.00bpw | tee $D/launcher/hf_folder_listing.txt
[ -n "${SKIP0:-}" ] || {
echo "== 0: old binary on the HF folder (expect refusal)"
(cd "$HF" && TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=8 timeout 600 $OLD serve Qwen4-35B-A3B-FITQ-4.00bpw --backend cuda --drafter Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw --context 132096 --parallel 1 --host 127.0.0.1 --port 8000) > $D/launcher/old-on-hf.log 2>&1; echo "old_rc=$?" | tee -a $D/launcher/old-on-hf.log
grep -iE "source_files|fitq_stats|refus|error" $D/launcher/old-on-hf.log | head -5; }
echo "== 1: reference, old binary on the full local pack"
(GUARD_CWD=$HF nohup $D/guarded.sh ref-old-local -- env TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=8 $OLD serve $LOCAL --name Qwen4-35B-A3B-FITQ-4.00bpw --backend cuda --drafter Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw --context 132096 --parallel 1 --host 127.0.0.1 --port 8000 >/dev/null 2>&1 &)
sleep 3; up ref-old-local && python3 $REC/tools/token_check.py --label ref-old-local --out $D/launcher/token_ref_old_local.json | tail -1; stop ref-old-local
echo "== 2: README one-liner, new binary, HF folder"
(GUARD_CWD=$HF nohup $D/guarded.sh gate-new-hf -- env TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=8 $NEW serve Qwen4-35B-A3B-FITQ-4.00bpw --backend cuda --drafter Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw --context 132096 --parallel 1 --host 127.0.0.1 --port 8000 >/dev/null 2>&1 &)
sleep 3; up gate-new-hf || exit 1
python3 $REC/tools/token_check.py --label gate-new-hf --reference $D/launcher/token_ref_old_local.json --out $D/launcher/token_gate_new_hf.json; echo "token_check_rc=$?"
(cd $D/launcher && $REC/tools/verify.sh --preset dgx-spark --model $HF/Qwen4-35B-A3B-FITQ-4.00bpw --venv $REC/.venv) > $D/launcher/verify.log 2>&1; echo "verify_rc=$?" | tee -a $D/launcher/verify.log
tail -25 $D/launcher/verify.log
stop gate-new-hf
grep -iE "fitq|source" $D/runs/gate-new-hf.log | head -8
echo DONE
