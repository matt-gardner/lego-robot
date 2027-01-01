# One look at the running round. usage: look.sh RUN
cd "$(dirname "$0")"; . ./env.sh; date -u
"$PY" - "$1" <<'E'
import json,os,sys
d=json.load(open(os.environ['LEGO_ROOT']+f'/outputs/{sys.argv[1]}/training/sft_training.json')); s=d['steps']
print(d['status'],'step',s[-1]['step'])
E
"$PY" run_state.py "$1" | grep -E "^average +(14383|14533|14683|14833)" | cut -c1-260
sysctl -n vm.swapusage; tail -1 "heat-$1.jsonl" | cut -c1-110; cat "closing-watch-$1.log" 2>/dev/null; grep "  new " "closing-$1.txt" 2>/dev/null | cut -c1-220; grep -A60 "=== the 106" after-play2.log | cut -c1-200
