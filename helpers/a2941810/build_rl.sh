#!/bin/bash
# The corrections of the newest own attempts as one set for the SFT part of rl_sft.py: round-SET, newest name rl1 (rl_sft.py looks for that name). CPU, ~5 minutes.
# usage: build_rl.sh SET "ROUNDS" "FOLDER[=RESULTS] ..."     ROUNDS e.g. "7 8 9"; FOLDER: further ones, below the planner's; RESULTS: where their use.txt and frames.json lie, if not in the folder itself. Of folders with RESULTS the ask-only piles (sha256 % 5 == 0) are left out.
set -euo pipefail; cd "$(dirname "$0")"; . ./env.sh; export OMP_NUM_THREADS=1; P="$LEGO_PLANNER"; S=$1; mkdir -p "rl-$S"; F=(); U=(); N=(); shopt -s nullglob
"$PY" partners_out.py > leave-out-partners.txt
awk 'NF==2{print $1}' "$P"/other-commands/low-pushes-remade-*/exchange.txt > leave-out-exchanged.txt  # Old low passages; the remade ones come in with their set (Dec 31).
awk 1 "$P"/other-commands/*/pushes-views/leave-out-touches-early.txt leave-out-exchanged.txt "$P"/results/content-audit/drop/pushes-rise-over-40mm.txt "$P"/results/content-audit/drop/pushes-end-over-8mm.txt "$P"/results/content-audit/drop/pushes-dragged-back.txt leave-out-partners.txt leave-out-twins.txt | awk '{print $1}' | sed 's/.*\///' | sort -u > "rl-$S/unwanted.txt"
add() { [ -s "$P/$2" ] || { say "MISSING $2"; return 0; }; local n; n="rl-$S/$(echo "$1" | tr / _).txt"; grep -v -F -f "rl-$S/unwanted.txt" "$P/$2" > "$n" || true
  [ -n "${3:-}" ] && { "$PY" -c "import sys,hashlib,re;f=sys.argv[1];r=[x for x in open(f).read().split() if int(hashlib.sha256(re.match(r'pile_\d+',x)[0].encode()).hexdigest(),16)%5];open(f,'w').write(''.join(x+'\n' for x in r))" "$n"; }
  local cap=; case "$1" in *rl-sft-1-batch*) cap=${CAP:-8};; other-commands/rl-[0-9]*/before-lift) cap=${CAP_GRASPS:-4};; esac
  case "$cap" in ?*) "$PY" -c "import sys,random,re;from collections import defaultdict;f=sys.argv[1];r=open(f).read().split();random.Random(1).shuffle(r);c=defaultdict(list);[c[re.match(r'pile_\d+',x)[0]].append(x) for x in r];open(f,'w').write(''.join(x+'\n' for v in c.values() for x in v[:$cap]))" "$n";; esac  # Many corrections of few piles: at most 8 a pile, grasps 4.
  [ -s "$n" ] && { F+=("$1"); U+=("$n"); say "$1 $(grep -c . "$n")"; }; return 0; }
for d in $2; do O=other-commands/dagger-$d; add $O/before-lift results/dagger-$d/use.txt; add $O/places-after-pick $O/places-after-pick/use.txt; add $O/pushes-views $O/pushes-views/use.txt; add $O/before-lift-early results/dagger-$d-early/use.txt; N+=("$P/results/dagger-$d/frames.json"); [ -e "$P/results/dagger-$d-early/frames.json" ] && N+=("$P/results/dagger-$d-early/frames.json"); done
cp heap-a/use.txt "$P/results/heap-hands-703/use-a.txt" 2>/dev/null || true
for f in ${3:-}; do case "$f" in *=*) [ -s "$P/${f#*=}/draw-less.txt" ] && cat "$P/${f#*=}/draw-less.txt" >> "rl-$S/unwanted.txt" && echo >> "rl-$S/unwanted.txt";; esac; done  # This training draws all alike, so what should be drawn less is left out.
sed -i '' '/^$/d' "rl-$S/unwanted.txt"
for f in ${3:-}; do if [ "${f#*=}" != "$f" ]; then R="${f#*=}"; add "${f%%=*}" "$R/${USE:-use.txt}" ask; [ -e "$P/$R/frames.json" ] && N+=("$P/$R/frames.json"); else add $f $f/use.txt; fi; done
add corrections/grasp-heap-hands-20261227 results/heap-hands-703/use-a.txt ask; N+=("$P/results/heap-hands-703/frames.json")
"$PY" -W ignore extend_set5.py "round-$S" round-4-B-without-faulty "${F[@]}" --only "${U[@]}" --name rl1; "$PY" -W ignore merge_seen_winner.py "round-$S" "${N[@]}"; "$PY" -W ignore extend_table.py "round-$S" round-4-B-without-faulty; say "SET READY $S"
