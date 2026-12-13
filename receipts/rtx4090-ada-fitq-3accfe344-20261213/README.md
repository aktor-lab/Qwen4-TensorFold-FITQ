# RTX 4090: two single-stream AVP-1 runs (2026-12-13)

Both targets served text with the pinned DFlash2 drafter on one Linux RTX 4090. Both passed the recipe's structured-output gate (`{"city":"Paris"}`), all eight AVP sanity checks, the target weight hash and `aktor-verify --check` (exit 0). These are self-reported standard AVP-1 receipts from a **manual Ada build and launch**, not a new supported preset. Neither manifest sets an Ada performance range.

| FITQ | Code decode (tok/s) | Prose decode (tok/s) | Cold 8,192-token prefill (tok/s) | TTFT (s) | Peak device use (GiB) | Evidence |
|---|---:|---:|---:|---:|---:|---|
| 3.50 | 396.27 | 280.96 | 18,058.8 | 0.454 | 20.90 | [JSON](3p50-9a3ca9e4/receipt.json) · [card](3p50-9a3ca9e4/receipt.png) |
| 4.00 | 408.18 | 296.99 | 11,241.2 | 0.729 | 20.17 | [JSON](4p00-fbaf237e/receipt.json) · [card](4p00-fbaf237e/receipt.png) |

4.00 decoded faster on both short workloads but had slower prefill. The chunk sizes differed: 3.50 used automatic 4,096 rows (1,536 during concurrent decode); 4.00 used 512/512. This does not isolate the effect of quantization or chunking. Decode is greedy, 256 output tokens, median of three after one discarded run per workload. Both measured prefill repetitions processed 8,192 tokens, **not** the configured 32,768-token window. Memory is device-wide, not just the process. One run per configuration; no BF16/token parity, vision, concurrency or maximum-context qualification.

## What did not work

On sm_89, automatic `scripts/install.sh --dry-run` classified the card as unknown/unsupported (exit 3); `tools/start.sh --dry-run` exited 3 and automatic `tools/verify.sh --dry-run` exited 1. We did not bypass detection or run a Blackwell binary. We built the pinned engine and grammar library, launched both targets directly, then used the matching unchanged manifest. For 4.00 only, an explicit `rtx-32gb` verifier preset selected the manifest; its serving settings were **not** used. For 3.50 there was no matching preset, so we ran the stock structured check and invoked the verifier directly. No engine, recipe, manifest or verifier source changes.

## Reproduce

Hardware: sm_89, 24,564 MiB, 450 W configured/default limit, applications clocks not active; i9-13900K, 62.5 GiB RAM, Pop!_OS 24.04 x86_64, driver 580.159.03. Use a free GPU and loopback port 8000. Use Bash, Zig 0.17.0, nvcc 13.2.86, `hf`, and Python with venv support. Run from an empty directory. Both manifests record the historical `recipe_commit` `da82ab3e`; the actual recipe checkout is below.

```bash
set -eu
ROOT=$PWD
R=$ROOT/recipe
V=$ROOT/venv
X=$ROOT/xgrammar
T=$ROOT/TensorFold
W=$ROOT/weights
D=$W/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw
git clone https://github.com/aktor-lab/Qwen4-TensorFold-FITQ "$R"
git -C "$R" checkout --detach f7a066d5ba6bf398207c72b2c88a0de143f73134
git clone --branch qwen4-fitq https://github.com/aktor-lab/TensorFold "$T"
git -C "$T" checkout --detach 3accfe344afd72063d806594301e9d293e14a0a8
git clone https://github.com/mlc-ai/xgrammar "$X"
git -C "$X" checkout --detach 97787376faee5ed8466cfad57c99855e4ce2f6aa
git -C "$X" submodule update --init --recursive
flags=(-j2 -Doptimize=safe -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=89 -p out/native)
(cd "$T" && zig build native "${flags[@]}" && zig build grammar "${flags[@]}" -Dxgrammar="$X")

for entry in \
  'Qwen4-35B-A3B-FITQ-3.50bpw bc379a50b52600c2363f90b456acf0bcced905d5' \
  'Qwen4-35B-A3B-FITQ-4.00bpw f7e5182ba370ba6b237108970e8ced55d3ef7318' \
  'Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw 98f6b1502e848fa31fbfda15c1e6c0beb19cba36'; do
  read -r name rev <<< "$entry"
  hf download "aktor-lab/$name" --revision "$rev" --local-dir "$W/$name"
done
(cd "$W" && sha256sum -c <<'HASHES'
b82032efdfbb195ee48647ccc03bdf4b3c00f684dea5819f9f9fe09b99805aba  Qwen4-35B-A3B-FITQ-3.50bpw/model.fitq
1197886db8cc168643509cd2ab92762ff9b76936d09a872a943ed1a69244b796  Qwen4-35B-A3B-FITQ-4.00bpw/model.fitq
47406efe770a3b00ac54301d9919763f670ae1b4f572ed1419ec26e3cd39e9b2  Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw/drafter.fitq
HASHES
)
wheel=aktor_verify-0.1.6-py3-none-any.whl
curl -fL -o "$wheel" "https://github.com/aktor-lab/aktor-verify/releases/download/v0.1.6/$wheel"
echo "00d94e8486e941b87646420fd498b87aed4160a5ea0c1579d638c24ed5464f20  $wheel" | sha256sum -c -
python3 -m venv "$V"
"$V/bin/pip" install "./$wheel"
```

Keep all companion files. At these pack revisions all required embedded source-file entries were present; only optional `fitq_stats.json` was absent for 3.50. Run binary SHA-256: `81cfd9401f02aa5946630bfedce74cac29b9865a1acf39cee251491255a1af77`; `libtfgrammar.so`: `74f30a0e5cdc7a6907487205327cd01a8a196df71e8324c9bdb8d70f5eb3b4ef`. These identify this build, not necessarily another build path.

Run each arm separately, stopping the previous server before the next. Set `b=3.50` or `b=4.00` and retain the setup variables above in both terminals.

```bash
M=$W/Qwen4-35B-A3B-FITQ-${b}bpw
export TF_DFLASH2_SUFFIX=1 TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=9 TENSORFOLD_MEMORY_RESERVE_GIB=1
unset TF_FLASHNEXT_CHUNK TF_FLASHNEXT_CHUNK_SOLO
if [[ $b == 4.00 ]]; then export TF_FLASHNEXT_CHUNK=512 TF_FLASHNEXT_CHUNK_SOLO=512; fi
"$T/out/native/bin/tensorfold-native" serve "$M" --backend cuda --name "${M##*/}" \
  --host 127.0.0.1 --port 8000 --context 32768 --parallel 1 --kv-cache fp8 \
  --no-thinking --prompt-cache-gib 0 --drafter "$D"
```

In the second terminal, after `/v1/models` identifies the target:

```bash
M=$W/Qwen4-35B-A3B-FITQ-${b}bpw
mkdir "run-$b" && cd "run-$b"
URL=http://127.0.0.1:8000/v1
if [[ $b == 4.00 ]]; then
  "$R/tools/verify.sh" --preset rtx-32gb --model "$M" --venv "$V"
else
  source <(sed -n '/^structured_check() {$/,/^}$/p' "$R/tools/verify.sh")
  structured_check
  "$V/bin/aktor-verify" --url "$URL" --recipe "$R/aktor/qwen4-fitq-3.50bpw.aktor.json" \
    --engine-version 3accfe34 --weights "$M/model.fitq" --yes
fi
"$V/bin/aktor-verify" --check aktor-receipt-*/receipt.json
```

To check the published files, run `sha256sum -c SHA256SUMS` from this receipt directory ([checksums](SHA256SUMS)).
