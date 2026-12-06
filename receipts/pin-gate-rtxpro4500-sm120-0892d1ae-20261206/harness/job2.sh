#!/usr/bin/env bash
# Internal run pin gate, sm_120 leg, part 2 (Lasse / Maxrio9 and Niklas Lenz / Nipale-ai). Part 1 (job.sh) finished 4.00.
# Its 5.00 download fetched a fixed file list that missed the pack's Python sidecars (encoding_qwen4.py etc.), so the
# loader refused the folder (SourceFileMissing) - a harness error, not a pack result. Part 2: 5.00 again with every file
# of the public HF repo, gate, delete; then 6.00 from DGX Spark #5 (rsync --partial), gate or record the load error, delete.
# Disk rule: never below 60 GB free on ./qwen4-basalt; one extra pack at a time. Deletes only its own copies.
set -uo pipefail
H=$(cd "$(dirname "$0")" && pwd); B=$(dirname "$H"); P=$B/packs
log() { echo "$(date -Is) $*" | tee -a "$B/status.log"; }
free_gb() { df --output=avail -B1G ./qwen4-basalt | tail -1 | tr -d ' '; }
need_free() { local f; f=$(free_gb); if (( f - $1 < 60 )); then log "DISK_STOP need $1 GB, free $f GB"; return 1; fi; }
gate_pack() { # PACK phases...
  local pk=$1; shift
  [[ -d $B/run-$pk ]] && mv "$B/run-$pk" "$B/attempt0/run-$pk" && mv "$B/run-$pk.log" "$B/attempt0/run-$pk.log" 2>/dev/null
  if ! PACK=$pk "$H/run.sh" load >> "$B/run-$pk.log" 2>&1; then
    log "LOAD_FAIL $pk context=16384 parallel=8 drafter=on: $(grep -m1 -iE 'error|out of memory|OOM' "$B"/run-$pk/load-b-server.loadfail 2>/dev/null)"
    PACK=$pk "$H/run.sh" loadmin >> "$B/run-$pk.log" 2>&1; log "LOADMIN $pk $(grep -E '^LOADMIN_' "$B/run-$pk.log" | tr '\n' ' ')"
    return 1
  fi
  log "LOAD_OK $pk $(grep -m1 -o 'model [0-9.]* GiB; [^(]*' "$B/run-$pk/load-b-server.log")"
  PACK=$pk "$H/run.sh" panel >> "$B/run-$pk.log" 2>&1 || { log "PANEL_ERR $pk"; return 1; }
  if ! python3 -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["PASS"] else 1)' "$B/run-$pk/counts.json"; then log "SPLIT $pk"; return 1; fi
  log "PANEL_PASS $pk $(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["B1+B2+A2_vs_A1"])' "$B/run-$pk/counts.json")"
  for ph in "$@"; do PACK=$pk "$H/run.sh" $ph >> "$B/run-$pk.log" 2>&1 || { log "${ph^^}_ERR $pk"; return 1; }; log "${ph^^}_DONE $pk"; done
}
dl5() {
  local d=$P/Qwen4-35B-A3B-FITQ-5.00bpw u=https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-5.00bpw/resolve/main
  mkdir -p "$d"
  curl -fsSL https://huggingface.co/api/models/aktor-lab/Qwen4-35B-A3B-FITQ-5.00bpw > "$P/5p00-api.json" || return 1
  for f in $(python3 -c 'import json,sys; print(" ".join(s["rfilename"] for s in json.load(open(sys.argv[1]))["siblings"]))' "$P/5p00-api.json"); do
    nice -n19 ionice -c3 curl -fsSL --retry 5 -C - -o "$d/$f" "$u/$f" || return 1
  done
  (cd "$d" && echo "33846eb957e7fec42d1242d90aa21d52ad71048823ff7cb5db580c3732b052b9  model.fitq" | nice -n19 ionice -c3 sha256sum -c -) > "$P/5p00.sha256.txt" 2>&1
  ls -la "$d" > "$P/5p00-files.txt"
}
cp6() {
  local d=$P/Qwen4-35B-A3B-FITQ-6.00bpw s=<work>/runs/6p0/out
  mkdir -p "$d"
  for try in 1 2 3; do
    nice -n19 ionice -c3 rsync -a --partial --rsync-path="nice -n19 ionice -c3 rsync" --exclude fitq_stats.json \
      -e "ssh -o ServerAliveInterval=30" \
      "<user>@<host>:$s/" "$d/" && break
  done
  cp <work>/hf-4p00/Qwen4-35B-A3B-FITQ-4.00bpw/{tokenizer.json,chat_template.jinja} "$d/"
  (cd "$d" && echo "7f11e5a3af95a1c2c2de1c0e350dd1f471f0d9ed28ef0325f27245d9a6e80c01  model.fitq" | nice -n19 ionice -c3 sha256sum -c -) > "$P/6p00.sha256.txt" 2>&1
  ls -la "$d" > "$P/6p00-files.txt"
}
log "JOB2_START free=$(free_gb)GB"
mkdir -p "$P" "$B/attempt0"
rm -f "$P/5p00.sha256.txt"
if need_free 45; then
  dl5 > "$P/dl5b.log" 2>&1; log "DL5B rc=$? $(cat "$P/5p00.sha256.txt" 2>/dev/null) free=$(free_gb)GB"
  if grep -q ': OK' "$P/5p00.sha256.txt" 2>/dev/null; then gate_pack 5p00 ref stalls; else log "SKIP 5p00 (download/sha failed)"; fi
fi
rm -rf "$P/Qwen4-35B-A3B-FITQ-5.00bpw"; log "DELETED 5p00 copy free=$(free_gb)GB"
if need_free 49; then
  cp6 > "$P/cp6.log" 2>&1; log "CP6 rc=$? $(cat "$P/6p00.sha256.txt" 2>/dev/null) free=$(free_gb)GB"
  if grep -q ': OK' "$P/6p00.sha256.txt" 2>/dev/null; then gate_pack 6p00 ref stalls; else log "SKIP 6p00 (copy/sha failed)"; fi
fi
rm -rf "$P/Qwen4-35B-A3B-FITQ-6.00bpw"; log "DELETED 6p00 copy free=$(free_gb)GB"
log "JOB_DONE"
