#!/usr/bin/env bash
# Internal run pin gate, sm_120 leg on RTX PRO 4500 box (Lasse / Maxrio9 and Niklas Lenz / Nipale-ai, equal co-authors).
# Order: 4.00 load/panel/ref (5.00 public HF download runs alongside, nice/ionice) -> 4.00 cost/prefill (no copy running)
# -> 5.00 load/panel/ref -> delete 5.00 -> copy 6.00 from DGX Spark #5 -> 6.00 load (+panel/ref if it loads) -> delete 6.00.
# Disk rule for this item: never below 60 GB free on ./qwen4-basalt; only one extra pack at a time.
# A split in a pack's panel stops that pack (status line SPLIT <pack>).
set -uo pipefail
H=$(cd "$(dirname "$0")" && pwd); B=$(dirname "$H"); P=$B/packs
log() { echo "$(date -Is) $*" | tee -a "$B/status.log"; }
free_gb() { df --output=avail -B1G ./qwen4-basalt | tail -1 | tr -d ' '; }
need_free() { local f; f=$(free_gb); if (( f - $1 < 60 )); then log "DISK_STOP need $1 GB, free $f GB"; return 1; fi; }
gate_pack() { # PACK phases...
  local pk=$1; shift
  if ! PACK=$pk "$H/run.sh" load >> "$B/run-$pk.log" 2>&1; then
    log "LOAD_FAIL $pk context=16384 parallel=8 drafter=on: $(grep -m1 -iE 'error|out of memory|OOM' "$B"/run-$pk/load-b-server.loadfail 2>/dev/null)"
    PACK=$pk "$H/run.sh" loadmin >> "$B/run-$pk.log" 2>&1; log "LOADMIN $pk $(grep -E '^LOADMIN_' "$B/run-$pk.log" | tr '\n' ' ')"
    return 1
  fi
  log "LOAD_OK $pk"
  PACK=$pk "$H/run.sh" panel >> "$B/run-$pk.log" 2>&1 || { log "PANEL_ERR $pk"; return 1; }
  if ! python3 -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["PASS"] else 1)' "$B/run-$pk/counts.json"; then log "SPLIT $pk"; return 1; fi
  log "PANEL_PASS $pk $(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["B1+B2+A2_vs_A1"])' "$B/run-$pk/counts.json")"
  for ph in "$@"; do PACK=$pk "$H/run.sh" $ph >> "$B/run-$pk.log" 2>&1 || { log "${ph^^}_ERR $pk"; return 1; }; log "${ph^^}_DONE $pk"; done
}
dl5() {
  local d=$P/Qwen4-35B-A3B-FITQ-5.00bpw u=https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-5.00bpw/resolve/main
  mkdir -p "$d"
  for f in config.json generation_config.json chat_template.jinja tokenizer.json tokenizer_config.json tiktoken.model preprocessor_config.json video_preprocessor_config.json processor_config.json LICENSE README.md model.fitq; do
    nice -n19 ionice -c3 curl -fsSL --retry 5 -C - -o "$d/$f" "$u/$f" || return 1
  done
  (cd "$d" && echo "33846eb957e7fec42d1242d90aa21d52ad71048823ff7cb5db580c3732b052b9  model.fitq" | nice -n19 ionice -c3 sha256sum -c -) > "$P/5p00.sha256.txt" 2>&1
}
cp6() {
  local d=$P/Qwen4-35B-A3B-FITQ-6.00bpw s=<work>/runs/6p0/out
  mkdir -p "$d"
  nice -n19 ionice -c3 rsync -a --rsync-path="nice -n19 ionice -c3 rsync" --exclude fitq_stats.json -e "ssh \
    "<user>@<host>:$s/" "$d/" || return 1
  cp <work>/hf-4p00/Qwen4-35B-A3B-FITQ-4.00bpw/{tokenizer.json,chat_template.jinja} "$d/"
  (cd "$d" && echo "7f11e5a3af95a1c2c2de1c0e350dd1f471f0d9ed28ef0325f27245d9a6e80c01  model.fitq" | nice -n19 ionice -c3 sha256sum -c -) > "$P/6p00.sha256.txt" 2>&1
}
log "JOB_START free=$(free_gb)GB"
mkdir -p "$P"
dlpid=
# a first job instance (stopped after the RTX PRO 6000 box binaries hit SIGILL on this Zen 3 host) left its 5.00 download running;
# wait for it, then resume/verify if needed
dl5w() { while pgrep -f "curl.*FITQ-5.00bpw" > /dev/null; do sleep 20; done; sleep 30
  grep -q ': OK' "$P/5p00.sha256.txt" 2>/dev/null || dl5; }
if need_free 0; then dl5w >> "$P/dl5.log" 2>&1 & dlpid=$!; fi
ok4=1; gate_pack 4p00 ref || ok4=0
if [[ -n $dlpid ]]; then wait $dlpid; log "DL5 rc=$? $(cat "$P/5p00.sha256.txt" 2>/dev/null) free=$(free_gb)GB"; fi
if (( ok4 )); then
  for ph in cost prefill warm; do PACK=4p00 "$H/run.sh" $ph >> "$B/run-4p00.log" 2>&1 && log "${ph^^}_DONE 4p00" || log "${ph^^}_ERR 4p00"; done
fi
if grep -q ': OK' "$P/5p00.sha256.txt" 2>/dev/null; then gate_pack 5p00 ref; else log "SKIP 5p00 (download/sha failed)"; fi
rm -rf "$P/Qwen4-35B-A3B-FITQ-5.00bpw"; log "DELETED 5p00 copy free=$(free_gb)GB"
if need_free 49; then
  cp6 > "$P/cp6.log" 2>&1; log "CP6 rc=$? $(cat "$P/6p00.sha256.txt" 2>/dev/null) free=$(free_gb)GB"
  if grep -q ': OK' "$P/6p00.sha256.txt" 2>/dev/null; then gate_pack 6p00 ref; else log "SKIP 6p00 (copy/sha failed)"; fi
fi
rm -rf "$P/Qwen4-35B-A3B-FITQ-6.00bpw"; log "DELETED 6p00 copy free=$(free_gb)GB"
log "JOB_DONE"
