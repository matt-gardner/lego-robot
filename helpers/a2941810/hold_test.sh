# Tries hold.sh with a stand-in for the resume. Every case in its own folder.
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; T="/private/tmp/hold test"; rm -rf "$T"
case_() { # NAME WORSE LIMIT, then commands from stdin run beside it
  C="$T/$1"; O="$C/old"; N="$C/new place"; mkdir -p "$O/data/collection-logs/episode-tests" "$N/data/collection-logs/episode-tests" "$O/outputs/grasp-rl-1" "$N/outputs/grasp-rl-1"
  printf '%s\n' 'echo "RESUME [$1] [$2] [$3] token [$TOKEN]"; [ "$2" = refuse ] || touch "$1/outputs/grasp-rl-1/local_process.json"' > "$C/resume.sh"
  echo "== $1"; H=$C RESUME="$C/resume.sh" bash $W/hold.sh "$O" "$N" rl-5 $2 $3 go > "$C/log" 2>&1 & p=$!
  eval "$(cat)"; sleep 2; kill $p 2>/dev/null && echo "(still waiting)"; wait $p 2>/dev/null; sed "s#$T/##g" "$C/log"
}
case_ "nothing heard" 0 2 <<< 'sleep 3'
case_ "worse, nothing heard" 1 1 <<< 'sleep 3'
case_ "switch begun, nothing heard" 0 3 <<< 'touch "$C/switch_begun"; echo a > "$O/data/collection-logs/episode-tests/rl-5-train-token.txt"; sleep 1; echo t1 > "$N/data/collection-logs/episode-tests/rl-6-train-token.txt"; sleep 4; ls "$O/data/collection-logs/episode-tests"; cat "$N/data/collection-logs/episode-tests/rl-6-train-token-seen.txt"'
case_ "switch, then word for the new place" 0 2 <<< 'touch "$C/switch_begun"; sleep 3; printf "%s\t%s\t%s\t%s\n" "$N" rl-6-train rl-6-eval t1 > "$C/x"; mv "$C/x" "$C/go"'
case_ "refused once, then the old place" 1 1 <<< 'printf "%s\trefuse\tb\t\n" "$N" > "$C/go"; sleep 3; printf "%s\trl-5-train\trl-5-eval" "$O" > "$C/go"; sleep 2'
case_ "empty word" 1 1 <<< ': > "$C/go"; sleep 1'
rm -rf "$T"
