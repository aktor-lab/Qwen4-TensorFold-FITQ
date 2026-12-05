#!/usr/bin/env bash
# srvctl.sh start NAME DRAFTER CONTEXT PARALLEL [extra...] | stop NAME
D=/scratch/work/tensorfold-sm120/run; cd "$D"
case $1 in
start) n=$2; shift 2; nohup ./guarded.sh "$n" -- ./serve.sh "$@" >/dev/null 2>&1 & sleep 3
  for i in $(seq 1 200); do sleep 3; kill -0 "$(cat "$n.pgid")" 2>/dev/null || { echo DIED; tail -20 "$n.log"; exit 1; }; curl -sf 127.0.0.1:18982/v1/models >/dev/null && { grep -E "CUDA sm_12|serving" "$n.log"; exit 0; }; done; echo TIMEOUT; exit 1;;
stop) p=$(cat "$2.pgid"); kill -TERM -"$p" 2>/dev/null; for i in $(seq 1 60); do kill -0 "$p" 2>/dev/null || break; sleep 1; done; kill -0 "$p" 2>/dev/null && echo STILL_ALIVE || echo stopped; sleep 2; cat "$2.summary.json" 2>/dev/null;;
esac
