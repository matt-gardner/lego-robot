#!/bin/bash
# usage: stop_all.sh [--dry]   Ends all my jobs at once, for quiet on the processor: first the waiting chains (start_command shells that name /tmp/audit/until.sh or wait for a job), or they would start the next job, then every until.sh, which ends its own group. Prints what is left; should be nothing.
jobs() { ps -eo pid,ppid,comm,args | awk -v me=$$ '$1 != me && $2 != me && $3 == "bash"' ; }
chains=$(jobs | grep -- '/bin/bash -c' | grep -E '(/tmp/audit/|bash )(until|rl_sheets2|strokes_sheets|rl_fix|rl_near)|while kill -0' | grep -v stop_all | awk '{print $1}')
ends=$(jobs | grep -v -- '/bin/bash -c' | grep -E 'bash (/tmp/audit/)?until.sh' | awk '{print $1}')
echo "chains: $(echo $chains) | jobs: $(echo $ends)"
[ "$1" = --dry ] && exit
groups=$(for p in $ends; do ps -o pid= --ppid $p; done | while read c; do g=$(ps -o pgid= -p $c 2>/dev/null | tr -d ' '); [ "$g" = "$c" ] && echo $g; done)  # until.sh gives each job a group of its own. Ending a chain kills its until.sh before that can end them, so they are ended here.
kill -TERM $chains 2>/dev/null; for g in $groups; do kill -TERM -- -$g 2>/dev/null; done; kill -TERM $ends 2>/dev/null; sleep 3; for g in $groups; do kill -KILL -- -$g 2>/dev/null; done; sleep 1
ps -eo pid,ni,stat,args | grep -E '[s]pawn_main|[r]l_sheets2|[s]trokes_sheets|[u]ntil.sh|[d]agger_sheets|[d]agger_audit' | grep -v stop_all | cut -c1-120
echo "left: $(ps -eo args | grep -cE '^[^ ]*python.*[s]pawn_main') workers $(date -u +%T)"
