#!/usr/bin/env bash
# Internal run sm_120 leg on RTX PRO 4500 box (RTX PRO 4500 Blackwell 32 GB), Lasse / Maxrio9 and Niklas Lenz / Nipale-ai,
# equal co-authors. Same toolchain for both binaries (built here). Every GPU process runs under
# desktop-gpu --timeout (host guardrail) inside guarded.sh (memguard 2.5 GiB / 4 s / 1.0 GiB).
#  A. parity + ABBA: pack = the pure HF download plus the private fitq_stats.json (symlinks, no copy of model.fitq)
#  B. pure HF folder (no fitq_stats.json): old must refuse; new serves the README one-liner, token_check vs A's
#     reference server (old binary, pack with stats, same flags), then tools/verify.sh (aktor-verify 0.1.5).
set -u
export DIR=${DIR:?} LC_ALL=C PYTHONUNBUFFERED=1
D=$DIR; HF=$D/hf-4p00; P=$HF/Qwen4-35B-A3B-FITQ-4.00bpw; DR=$HF/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw
OLD=$D/old/out/native/bin/tensorfold-native; NEW=$D/new/out/native/bin/tensorfold-native; REC=$D/recipes
export GPU_WRAP="desktop-gpu --timeout 2400 --"
# Host adaptation (31 GB RAM, 16 GB /dev/shm): the default shm hold falls back to a 20.8 GB anonymous copy of the n-gram
# table and leaves ~2 GiB MemAvailable (memguard kills). mapped = page cache, same bytes, same for both binaries.
export TF_FLASHNEXT_PLE_HOLD=mapped
WS=$D/withstats/Qwen4-35B-A3B-FITQ-4.00bpw; mkdir -p $WS $D/launcher
for f in $P/*; do ln -sf $f $WS/; done; ln -sf $D/private/fitq_stats.json $WS/fitq_stats.json; ls -l $WS > $D/withstats.listing.txt
sha256sum $P/model.fitq $DR/drafter.fitq $WS/fitq_stats.json | tee $D/pack-hashes.sha256; stat -L -c "%s %n" $P/model.fitq $DR/drafter.fitq $WS/fitq_stats.json >> $D/pack-hashes.sha256
cd $D
echo "== A: parity + ABBA"
PACK=$WS DRAFTER=$DR OLD_BIN=$OLD NEW_BIN=$NEW PORT=18940 ./parity_job.sh
up() { for i in $(seq 1 400); do sleep 3; kill -0 "$(cat $D/runs/$1.pgid 2>/dev/null)" 2>/dev/null || { echo "DIED $1"; tail -8 $D/runs/$1.log; return 1; }
  curl -sf 127.0.0.1:8000/v1/models >/dev/null && { echo "UP $1 after $((i*3))s"; return 0; }; done; echo "TIMEOUT $1"; return 1; }
stop() { p=$(cat $D/runs/$1.pgid); kill -TERM -$p 2>/dev/null; for i in $(seq 1 90); do kill -0 $p 2>/dev/null || break; sleep 1; done
  kill -0 $p 2>/dev/null && { kill -KILL -$p; echo "KILLED $1"; }; sleep 3; cat $D/runs/$1.summary.json; }
ONE="--backend cuda --drafter Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw --context 132096 --parallel 1 --host 127.0.0.1 --port 8000"
echo "== B0: old binary on the pure HF folder (expect refusal)"
(cd $HF && TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=8 desktop-gpu --timeout 600 -- $OLD serve Qwen4-35B-A3B-FITQ-4.00bpw $ONE) > $D/launcher/old-on-hf.log 2>&1; echo "old_rc=$?" | tee -a $D/launcher/old-on-hf.log
grep -m2 -iE "refused|SourceFile" $D/launcher/old-on-hf.log
echo "== B1: reference, old binary on the pack with fitq_stats.json, one-liner flags"
(GUARD_CWD=$HF nohup ./guarded.sh ref-old-withstats -- desktop-gpu --timeout 1200 -- env TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=8 $OLD serve $WS --name Qwen4-35B-A3B-FITQ-4.00bpw $ONE >/dev/null 2>&1 &)
sleep 3; up ref-old-withstats && python3 $REC/tools/token_check.py --label ref-old-withstats --out $D/launcher/token_ref_old_withstats.json | tail -1; stop ref-old-withstats
echo "== B2: README one-liner, new binary, pure HF folder"
(GUARD_CWD=$HF nohup ./guarded.sh gate-new-hf -- desktop-gpu --timeout 1800 -- env TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=8 $NEW serve Qwen4-35B-A3B-FITQ-4.00bpw $ONE >/dev/null 2>&1 &)
sleep 3; up gate-new-hf || exit 1
python3 $REC/tools/token_check.py --label gate-new-hf --reference $D/launcher/token_ref_old_withstats.json --out $D/launcher/token_gate_new_hf.json; echo "token_check_rc=$?"
(cd $D/launcher && $REC/tools/verify.sh --preset rtx-pro-6000 --model $P --venv $REC/.venv) > $D/launcher/verify.log 2>&1; echo "verify_rc=$?" | tee -a $D/launcher/verify.log
tail -22 $D/launcher/verify.log
stop gate-new-hf
grep -iE "fitq:|serving" $D/runs/gate-new-hf.log | head -6
echo DONE
