# Copies finished attempts to where containers can read them. A line of attempts.jsonl arrives only after its files. Repeats until the job has ended.
set -u
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; S="/Volumes/App Storage/lego-robot-data/data/collection-logs/episode-tests/rl-6-attempts/report"; T=/Users/matt/data/dockyard/lego-planner-takeover/attempts
mkdir -p $T/motion $T/decisions
while :; do
  ended=0; grep -q "ALL DONE\|attempts ended" $W/attempts.log && ended=1
  cp "$S/attempts.jsonl" $T/.attempts.part  # The list as it is now; all its files exist.
  for k in motion decisions; do rsync -rt "$S/$k/" $T/$k/ && find $T/$k -type f ! -perm -004 -exec chmod a+r {} + || echo "PROBLEM: $k"; done
  cp "$S/starts.json" $T/; chmod a+rX $T $T/motion $T/decisions; chmod a+r $T/.attempts.part $T/starts.json; mv $T/.attempts.part $T/attempts.jsonl
  echo "$(date +%T) $(wc -l < $T/attempts.jsonl) attempts there"
  [ $ended = 1 ] && break; sleep 20
done
/usr/bin/python3 - "$S" "$T" <<'E'
import json, os, sys
s, t = sys.argv[1:]; names = [json.loads(l)['attempt'] for l in open(t + '/attempts.jsonl')]; bad = []
assert open(s + '/attempts.jsonl').read() == open(t + '/attempts.jsonl').read() and len(set(names)) == len(names)
for k in ('motion', 'decisions'):
    a, b = ({f: os.path.getsize(f'{d}/{k}/{f}') for f in os.listdir(f'{d}/{k}') if f.endswith('.npz')} for d in (s, t)); bad += [k for _ in [0] if a != b or set(a) != {n + '.npz' for n in names}]
    print(k, len(b), 'files', round(sum(b.values()) / 1e6), 'MB', 'readable by all:', all(os.stat(f'{t}/{k}/{f}').st_mode & 4 for f in b))
print('COPY COMPLETE,' if not bad else f'PROBLEM: {bad} differ,', len(names), 'attempts')
E
