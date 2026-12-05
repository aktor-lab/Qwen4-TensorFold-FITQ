#!/usr/bin/env bash
# srvctl.sh start NAME DRAFTER CONTEXT PARALLEL | stop NAME
D=/home/lasse/runs/item58-20261204; cd "$D"
case $1 in
start)
  nohup ./guarded.sh "$2" -- ./serve.sh "$3" "$4" "$5" >/dev/null 2>&1 &
  sleep 3
  for i in $(seq 1 120); do
    sleep 3
    kill -0 "$(cat "$2.pgid")" 2>/dev/null || { echo DIED; tail -n 20 "$2.log"; exit 1; }
    if curl -sf 127.0.0.1:18943/v1/models >/dev/null; then
      grep -E "CUDA sm_121|serving|model|KV|draft" "$2.log" | tail -n 15
      exit 0
    fi
  done
  echo TIMEOUT; tail -n 20 "$2.log"; exit 1
  ;;
stop)
  p=$(cat "$2.pgid")
  kill -TERM -"$p" 2>/dev/null || true
  for i in $(seq 1 60); do
    kill -0 "$p" 2>/dev/null || break
    sleep 1
  done
  kill -0 "$p" 2>/dev/null && echo STILL_ALIVE || echo stopped
  sleep 2
  cat "$2.summary.json" 2>/dev/null || true
  ;;
esac
