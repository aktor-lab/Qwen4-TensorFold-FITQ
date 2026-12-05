#!/usr/bin/env bash
# Internal run guarded runner (Lasse / Maxrio9 and Niklas Lenz / Nipale-ai, from internal run): setsid process group +
# memguard (2.5 GiB soft / 4 s / 1.0 GiB hard) + min MemAvailable / peak PGID RSS. usage: [GUARD_CWD=dir] guarded.sh NAME -- CMD... (CMD runs in GUARD_CWD, default DIR)
set -u; export LC_ALL=C
D=${DIR:?}; RUN_CWD=${GUARD_CWD:-$D}
name=$1; shift; [[ "$1" == "--" ]] && shift
MG=$D/memguard.sh; t0=$(date +%s)
(cd "$RUN_CWD" && exec setsid "$@") > "$D/runs/$name.log" 2>&1 < /dev/null &
pid=$!; echo "$pid" > "$D/runs/$name.pgid"
if ! $MG start "pid:$pid" 2.5 "$D/runs/$name.memguard.log" "$D/runs/$name.memguard.pid" 4 1.0; then kill -TERM -"$pid"; exit 1; fi
min=$(awk "/MemAvailable/{print \$2}" /proc/meminfo); peak=0
while kill -0 "$pid" 2>/dev/null; do
  a=$(awk "/MemAvailable/{print \$2}" /proc/meminfo); (( a < min )) && min=$a
  r=$(ps -eo pgid=,rss= | awk -v g="$pid" "\$1==g{s+=\$2}END{print s+0}"); (( r > peak )) && peak=$r
  sleep 2
done
wait "$pid"; rc=$?
$MG stop "$D/runs/$name.memguard.pid"
trig=$(grep -c "killed" "$D/runs/$name.memguard.log" 2>/dev/null); trig=${trig:-0}
printf "{\"name\":\"%s\",\"rc\":%d,\"wall_s\":%d,\"min_memavailable_gib\":%.2f,\"peak_pgid_rss_gib\":%.2f,\"memguard_triggers\":%d}\n" "$name" "$rc" $(( $(date +%s)-t0 )) "$(awk -v k=$min "BEGIN{print k/1048576}")" "$(awk -v k=$peak "BEGIN{print k/1048576}")" "$trig" > "$D/runs/$name.summary.json"
exit $rc
