#!/usr/bin/env bash
# Item #248 (Lasse / Maxrio9 and Niklas Lenz / Nipale-ai, equal co-authors): FITQ 6.00 bpw r4096 (96gb tier, spark4 Item #66 pack,
# sha256 7f11e5a3) on spark-2 GB10: sha + rot_in audit, fitq verify, tf-fitq-admit --card-cap 96, TensorFold e8d655b38 greedy parity
# (plain + DFlash2), 8K/400tok c=1,8 decode receipts plain + DFlash2, 128K c=1 decode plain + DFlash2. No prefill sweep.
# Every heavy process runs under memguard.sh 2.5 GiB / 4 s / 1.0 GiB via guarded.sh.
set -u
R=/home/lasse/runs/item248-20261205; P=$R/out; C=$R/control
TF=/home/lasse/qwen4-tf-build/out-fix/native/bin/tensorfold-native
ADMIT=/home/lasse/qwen4-tf-build/out/bin/tf-fitq-admit
DF=/home/lasse/qwen4-fitq/models/RadixArk--Qwen4-35B-A3B-Dflash2
M=/home/lasse/models/Qwen--Qwen4-35B-A3B
export CUDA_HOME=/usr/local/cuda PATH="/usr/local/cuda/bin:$PATH" PYTHONUNBUFFERED=1 LC_ALL=C
cd "$R"; chmod +x guarded.sh
rc=0
echo "== sha256"; (cd "$P" && sha256sum -c model.fitq.sha256) 2>&1 | tee sha256_check.log; [[ ${PIPESTATUS[0]} -eq 0 ]] || exit 2
echo "== verify"
PYTHONPATH="/home/lasse/fitq-42d29304:/home/lasse/transformers-qwen4/site" CUDA_VISIBLE_DEVICES="" ./guarded.sh verify -- /home/lasse/venv-fitq/bin/python -m fitq verify "$P/model.fitq" || rc=1
tail -n 14 verify.log
echo "== meta audit"
FITQ_SRC=/home/lasse/fitq-42d29304 /home/lasse/venv-fitq/bin/python "$C/fleet/item58/fitq_meta_audit.py" "$P/model.fitq" > meta_audit.json || rc=1
python3 - <<'PY' || exit 3
import json; m=json.load(open("meta_audit.json"))
print("max_rot_in",m["max_rot_in"],"n_over_4096",m["n_over_4096"],"mtp",m.get("mtp_tensors"),"vision",m.get("vision_tensors"))
assert m["max_rot_in"]<=4096 and m["n_over_4096"]==0, "rot_in guard FAIL"
PY
echo "== overlay tokenizer"
cp -n "$M/tokenizer-compat/tokenizer.json" "$M/tokenizer-compat/chat_template.jinja" "$P/"
(cd "$P" && sha256sum tokenizer.json chat_template.jinja) | tee serve_folder_overlay.sha256
{ sha256sum "$TF" "$ADMIT"; (cd "$DF" && sha256sum -c SHA256SUMS); } > binaries.sha256 2>&1; cat binaries.sha256
echo "== admit"; ./guarded.sh admit -- "$ADMIT" "$P" --card-cap 96 || rc=1; cat admit.log
"$ADMIT" "$P" --card-cap 32 > admit_cap32.log 2>&1; echo "cap32_rc=$?" >> admit_cap32.log; tail -3 admit_cap32.log

cat > serve.sh <<EOS
#!/usr/bin/env bash
dr=\$1; ctx=\$2; par=\$3; shift 3
exec $TF serve $P --host 127.0.0.1 --port 18943 --name qwen4-fitq-6p00 --backend cuda --no-update-check \
  --drafter "\$dr" --context "\$ctx" --parallel "\$par" --no-thinking --prompt-cache-gib 0 "\$@"
EOS
chmod +x serve.sh
start() { rm -f $1.pgid; nohup ./guarded.sh "$1" -- ./serve.sh "$2" "$3" "$4" >/dev/null 2>&1 & sleep 3
  for i in $(seq 1 200); do sleep 3; kill -0 "$(cat $1.pgid 2>/dev/null)" 2>/dev/null || { echo "DIED $1"; tail -20 $1.log; return 1; }
    curl -sf 127.0.0.1:18943/v1/models >/dev/null && { echo "UP $1 after $((i*3))s"; grep -E "CUDA sm_|serving" $1.log | head -4; return 0; }; done; echo "TIMEOUT $1"; return 1; }
stop() { p=$(cat $1.pgid); kill -TERM -$p 2>/dev/null; for i in $(seq 1 90); do kill -0 $p 2>/dev/null || break; sleep 1; done
  kill -0 $p 2>/dev/null && { kill -KILL -$p; echo "KILLED $1"; }; sleep 3; cat $1.summary.json 2>/dev/null; }
speed() { # DRAFTER CTX CONC WORKLOADS REPS OUT
  python3 -u bin/speed_receipt.py --base-url http://127.0.0.1:18943/v1 --model qwen4-fitq-6p00 --engine tensorfold-fitq-a755+e8d655b3 \
    --quant fitq-6.00bpw-r4096 --card spark-2-gb10 --drafter "$1" --contexts "$2" --concurrency "$3" --workloads "$4" \
    --reps "$5" --max-tokens 400 --temperature 0 --calibrate-prompts --clocks stock --out "$6.json" 2>&1 | tee "$6.log" | grep -E '"concurrency"|Saved|rror'; }

echo "== serve plain 16K x8"
if start srv_plain off 16384 8; then
  python3 -u parity.py --label plain --out parity_plain.json || rc=1
  speed none 8192 1,8 code,prose,structured 2 speed_plain_8k_t400 || rc=1
else rc=1; fi; stop srv_plain
echo "== serve dflash2 16K x8"
if start srv_dflash2 "$DF" 16384 8; then
  python3 -u parity.py --label dflash2 --reference parity_plain.json --out parity_dflash2.json || rc=1
  speed dflash2 8192 1,8 code,prose,structured 2 speed_dflash2_8k_t400 || rc=1
else rc=1; fi; stop srv_dflash2
python3 roundstats.py srv_dflash2.log > dflash2_roundstats.txt 2>&1; cat dflash2_roundstats.txt
echo "== serve plain 136K x1"
if start srv_plain_128k off 139264 1; then
  speed none 131072 1 code 1 speed_plain_128k_t400 || rc=1
else rc=1; fi; stop srv_plain_128k
echo "== serve dflash2 136K x1"
if start srv_dflash2_128k "$DF" 139264 1; then
  speed dflash2 131072 1 code 1 speed_dflash2_128k_t400 || rc=1
else rc=1; fi; stop srv_dflash2_128k
grep -hE "CUDA sm_121|serving|dflash2: drafter" srv_*.log | head -20 > server_startup.txt
echo "job_rc=$rc"; exit $rc
