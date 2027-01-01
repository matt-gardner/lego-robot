# Waits, with the trainer stopped, for the word to resume. usage: hold.sh OLD NEW OLD_SERVERS_PREFIX WORSE(0|1) SECONDS NAME. Files in $H (default $W):
#   NAME              the word: "ROOT TRAIN_SERVER EVAL_SERVER TOKEN" separated by tabs
#   switch_begun      the data are being moved: from then on nothing starts without the word, and the old place is left alone
# Without either it resumes at OLD after SECONDS, unless WORSE.
set -u
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; . $W/env.sh; H=${H:-$W}; RESUME=${RESUME:-$W/resume_rl.sh}
old=$1 new=$2 pre=$3 worse=$4 limit=$5 name=$6; begun=$(date +%s); told=
start() { say "starts: $*"; TOKEN=${token:-} bash "$RESUME" "$@"; [ -e "$1/outputs/grasp-rl-1/local_process.json" ] && exit 0; say "PROBLEM: not started, waits again"; }
while :; do
  [ -e "$H/switch_begun" ] && [ -z "$told" ] && told=1 && say "switch begun: nothing starts without the word"
  # Give back every token the servers' side writes, so that it can see this side's files too.
  for place in "$old" "$new"; do
    [ -n "$told" ] && [ "$place" = "$old" ] && continue
    for t in "$place"/data/collection-logs/episode-tests/rl-*-token.txt; do
      [ -e "$t" ] && ! cmp -s "$t" "${t%.txt}-seen.txt" && cp "$t" "${t%.txt}-seen.txt" && say "token given back: $t"
    done
  done
  if [ -e "$H/$name" ]; then
    root= train= ev= token=; IFS=$'\t' read -r root train ev token < "$H/$name"; mv "$H/$name" "$H/$name.used"
    if [ -z "$root" ] || [ -z "$train" ] || [ -z "$ev" ]; then say "PROBLEM: the word needs a root and both servers"; else start "$root" "$train" "$ev"; fi
  elif [ -z "$told" ] && [ $worse = 0 ] && [ $(($(date +%s) - begun)) -ge $limit ]; then
    say "nothing heard in $limit s"; token= start "$old" $pre-train $pre-eval; begun=$(date +%s)
  fi
  sleep 1
done
