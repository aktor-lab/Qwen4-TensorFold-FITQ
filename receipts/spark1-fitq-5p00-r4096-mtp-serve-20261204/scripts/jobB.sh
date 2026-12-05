#!/usr/bin/env bash
# Item #131 job B: TensorFold e8d655b38 greedy parity (plain + DFlash2) and 8K c=1/c=8 decode receipts (iterate profile; no prefill sweep).
set -u
R=/home/lasse/runs/20261204-item131-fitq-5p00-serve
P=/home/lasse/runs/20261204-qwen4-35b-a3b-5p00-42d29304/out
cd "$R"; chmod +x guarded.sh
sed -i 's/qwen4-fitq-4p0/qwen4-fitq-5p00/' bin/parity.py
# serve folder = verified pack (symlinks) + upstream tokenizer-compat tokenizer.json/chat_template.jinja (as Item #43)
cat > serve.sh <<EOS
#!/usr/bin/env bash
dr=\$1; shift
exec $R/bin/tensorfold-native serve $R/pack --host 127.0.0.1 --port 18943 --name qwen4-fitq-5p00 --backend cuda --no-update-check \
  --drafter "\$dr" --context 16384 --parallel 8 --no-thinking --prompt-cache-gib 0 "\$@"
EOS
chmod +x serve.sh
start() { nohup ./guarded.sh "$1" -- ./serve.sh "$2" >/dev/null 2>&1 & sleep 3
  for i in $(seq 1 200); do sleep 3; kill -0 "$(cat $1.pgid)" 2>/dev/null || { echo "DIED $1"; tail -20 $1.log; return 1; }
    curl -sf 127.0.0.1:18943/v1/models >/dev/null && { echo "UP $1 after $((i*3))s"; grep -E "CUDA sm_|serving|card-resident|resident" $1.log | head -5; return 0; }; done; echo "TIMEOUT $1"; return 1; }
stop() { p=$(cat $1.pgid); kill -TERM -$p 2>/dev/null; for i in $(seq 1 90); do kill -0 $p 2>/dev/null || break; sleep 1; done
  kill -0 $p 2>/dev/null && { kill -KILL -$p; echo "KILLED $1"; }; sleep 3; cat $1.summary.json 2>/dev/null; }
speed() { python3 -u bin/speed_receipt.py --base-url http://127.0.0.1:18943/v1 --model qwen4-fitq-5p00 --engine tensorfold-fitq-a755+e8d655b3 \
  --quant fitq-5.00bpw-r4096-mtp --card spark-1-gb10 --drafter "$1" --contexts 8192 --concurrency 1,8 --workloads code,prose,structured \
  --reps 2 --max-tokens 200 --temperature 0 --calibrate-prompts --clocks stock --out speed_$1_8k.json 2>&1 | tee speed_$1_8k.log | grep -E '"concurrency"|Saved|rror'; }
rc=0
echo "== plain"; if start srv_plain off; then
  python3 -u bin/parity.py --label plain --max-tokens 128 --out parity_plain.json | tail -1
  speed none
fi; stop srv_plain
echo "== dflash2"; if start srv_dflash2 "$R/models/RadixArk--Qwen4-35B-A3B-Dflash2"; then
  python3 -u bin/parity.py --label dflash2 --max-tokens 128 --reference parity_plain.json --out parity_dflash2.json | tail -1
  speed dflash2
else rc=1; fi; stop srv_dflash2
grep -h "Speculative\|tok/rnd\|accept" srv_dflash2.log | tail -5
exit $rc
