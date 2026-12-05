#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
for suite in route-rows fitq-contract qwen4; do
  ./guarded.sh "$suite" -- ./tf-cuda-test "$suite"
done
