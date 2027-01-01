# The noise measurement in the pause after update 25. usage: noise_check.sh ROOT SERVER. SERVER: its own training-mode server, 16 slots, used by nothing else. Reads the run, changes nothing in it.
set -u
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; export LEGO_ROOT="$1"; . $W/env.sh; rm -f $W/noise_stop
[ -e $W/switch_begun ] || { say "the switch has not begun: the run could resume by itself during this; nothing started"; exit 1; }
pgrep -f "^[^ ]*python[^ ]* .*(train_rl.py|so101.train_entity_sim)" > /dev/null && { say "a trainer is running; nothing started"; exit 1; }
case "$D" in /Library/MgardnerWeb/*) ;; *) [ "$(cat "$D/.lego-data-root" 2>/dev/null)" = "lego-robot-data on App Storage" ] || { say "$D is not marked as the data root"; exit 1; } ;; esac
[ -e "$E/$2/ready.npz" ] && [ ! -e "$E/$2/STOPPED" ] || { say "server $2 is not ready at $E"; exit 1; }
[ -z "$(ls "$E/$2" | grep '^episodes-')" ] || { say "server $2 has been used; it must be fresh"; exit 1; }
say "starts at $D with $2"; cd $W; $PY -W ignore noise_check.py "$E/$2" $W/noise_check.json 25; say "noise check ended, status $?"
# Containers cannot see $W.
R="$E/$2/report"; [ -e $W/noise_check.json ] && mkdir -p "$R" && cp $W/noise_check.json "$R/" && cp -R $W/noise_check_plans "$R/" && chmod -R a+rX "$R" && say "copied to $R: $(ls "$R/noise_check_plans" | wc -l | tr -d ' ') plans" || say "PROBLEM: the report was not copied to $R"
