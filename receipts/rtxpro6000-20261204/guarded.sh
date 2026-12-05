#!/usr/bin/env bash
# Internal run guarded runner (Lasse / Maxrio9 and Niklas Lenz / Nipale-ai): setsid process group + memguard (2.5 GiB soft / 4s / 1.0 GiB hard) + min MemAvailable / peak RSS sampler.
export LC_ALL=C
set -u
D=/scratch/work/tensorfold-sm120/run; cd "$D"
name=$1; shift; [[ "$1" == "--" ]] && shift
MG=$D/memguard.sh
t0=$(date +%s)
setsid "$@" > "$D/$name.log" 2>&1 < /dev/null &
pid=$!; echo "$pid" > "$D/$name.pgid"
$MG start "pid:$pid" 2.5 "$D/$name.memguard.log" "$D/$name.memguard.pid" 4 1.0
min=$(awk "/MemAvailable/{print \$2}" /proc/meminfo); peak=0; vpk=0
while kill -0 "$pid" 2>/dev/null; do
  a=$(awk "/MemAvailable/{print \$2}" /proc/meminfo); (( a < min )) && min=$a
  r=$(ps -eo pgid=,rss= | awk -v g="$pid" "\$1==g{s+=\$2}END{print s+0}"); (( r > peak )) && peak=$r
  v=$(nvidia-smi --id=0 --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d " "); [[ "$v" =~ ^[0-9]+$ ]] && (( v > vpk )) && vpk=$v
  echo "$min $peak $vpk" > "$D/$name.mem"
  sleep 1
done
wait "$pid"; rc=$?
$MG stop "$D/$name.memguard.pid"
trig=$(grep -c "killed" "$D/$name.memguard.log" 2>/dev/null); trig=${trig:-0}
printf "{\"name\":\"%s\",\"rc\":%d,\"wall_s\":%d,\"min_memavailable_gib\":%.2f,\"peak_pgid_rss_gib\":%.2f,\"peak_vram_mib\":%d,\"memguard_triggers\":%d}\n" "$name" "$rc" $(( $(date +%s)-t0 )) "$(awk -v k=$min "BEGIN{print k/1048576}")" "$(awk -v k=$peak "BEGIN{print k/1048576}")" "$vpk" "$trig" | tee "$D/$name.summary.json"
