#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec 9>/tmp/gpu.lock
flock -n 9
mkdir -p evidence
sha256sum baseline/native/bin/tensorfold-native build-b/native/bin/tensorfold-native   build-b/bin/tf-cuda-test baseline/fatbin/qwen4_moe_batch.fatbin candidate-fatbin/qwen4_moe_batch.fatbin   > evidence/binaries.sha256
python3 resources.py > candidate-resources.json
./guarded.sh fitq-contract -- ./build-b/bin/tf-cuda-test fitq-contract
grep -E 'SUMMARY.*62 kernels: 62 pass.*19 controls: 19 red.*0 missed' fitq-contract.log
./run-gates.sh tier1
./run-gates.sh parity128
./run-gates.sh abba
