#!/usr/bin/env bash
# srvctl.sh start NAME DRAFTER CONTEXT PARALLEL | stop NAME   (owned process group, TERM then wait)
D=/home/lasse/qwen4-fitq/runs/item43-20261204; cd $D
case $1 in
start) nohup ./guarded.sh $2 -- ./serve_fix.sh $3 $4 $5 >/dev/null 2>&1 & sleep 3
  for i in $(seq 1 120); do sleep 3; kill -0 $(cat $2.pgid) 2>/dev/null || { echo DIED; tail -5 $2.log; exit 1; }; curl -sf 127.0.0.1:18943/v1/models >/dev/null && { grep -E "CUDA sm_121|serving" $2.log; exit 0; }; done; echo TIMEOUT; exit 1;;
stop) p=$(cat $2.pgid); kill -TERM -$p 2>/dev/null; for i in $(seq 1 60); do kill -0 $p 2>/dev/null || break; sleep 1; done; kill -0 $p 2>/dev/null && echo STILL_ALIVE || echo stopped; sleep 2; cat $2.summary.json 2>/dev/null;;
esac
