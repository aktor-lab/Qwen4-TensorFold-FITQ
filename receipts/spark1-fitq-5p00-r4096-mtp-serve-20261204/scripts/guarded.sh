#!/usr/bin/env bash
# Item #131 guarded runner (Lasse / Maxrio9 and Niklas Lenz / Nipale-ai): setsid group + memguard 2.5 GiB/4s/1.0 GiB + MemAvailable sampler.
# usage: guarded.sh NAME -- CMD...   (writes NAME.log NAME.pgid NAME.memguard.log NAME.summary.json in $R)
set -u
export LC_ALL=C
R=/home/lasse/runs/20261204-item131-fitq-5p00-serve; cd "$R"
name=$1; shift; [[ "$1" == "--" ]] && shift
MG=/home/lasse/.local/bin/memguard.sh
t0=$(date +%s)
setsid "$@" > "$R/$name.log" 2>&1 < /dev/null &
pid=$!; echo "$pid" > "$R/$name.pgid"
$MG start "pid:$pid" 2.5 "$R/$name.memguard.log" "$R/$name.memguard.pid" 4 1.0
min=$(awk '/MemAvailable/{print $2}' /proc/meminfo); peak=0
while kill -0 "$pid" 2>/dev/null; do
  a=$(awk '/MemAvailable/{print $2}' /proc/meminfo); (( a < min )) && min=$a
  r=$(ps -eo pgid=,rss= | awk -v g="$pid" '$1==g{s+=$2}END{print s+0}'); (( r > peak )) && peak=$r
  echo "$min $peak" > "$R/$name.mem"; sleep 1
done
wait "$pid"; rc=$?
$MG stop "$R/$name.memguard.pid"
trig=$(grep -c "kill" "$R/$name.memguard.log" 2>/dev/null); trig=${trig:-0}
printf '{"name":"%s","rc":%d,"wall_s":%d,"min_memavailable_gib":%.2f,"peak_pgid_rss_gib":%.2f,"memguard_triggers":%d}\n' "$name" "$rc" $(( $(date +%s)-t0 )) "$(awk -v k=$min 'BEGIN{print k/1048576}')" "$(awk -v k=$peak 'BEGIN{print k/1048576}')" "$trig" | tee "$R/$name.summary.json"
