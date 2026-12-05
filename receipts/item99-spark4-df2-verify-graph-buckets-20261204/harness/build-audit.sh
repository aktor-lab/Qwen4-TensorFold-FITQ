#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
[[ $(hostname -s) == spark-c5ed ]]
exec taskset -c 12-19 bash -euo pipefail ./build-audit-inner.sh
