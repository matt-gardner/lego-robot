#!/bin/bash
# The last minutes of the block: ends the learning test, asks how far its weights drifted on ordinary windows, then two real training steps of R4. usage: last_minutes.sh END-LEARNING(HHMM UTC) TRAIN-BEFORE(HHMM UTC) OUT-BY(HHMM UTC)
cd "$(dirname "$0")"; . ./env.sh; now() { echo $((10#$(date -u +%H%M))); }
until [ "$(now)" -ge $((10#$1)) ]; do sleep 2; done
touch lie_stop; for i in $(seq 1 120); do pgrep -f learn_lie.py > /dev/null || break; sleep 1; done; sleep 9
pgrep -f learn_lie.py > /dev/null && { say "the learning test does not end"; exit 1; }
[ -e THERMAL-STOP ] && { say "stopped by heat"; exit 1; }
$PY cool.py heat-last.jsonl & H=$!; trap 'kill $H 2>/dev/null' EXIT
LAST=$(ls -t kept-more/*.pt | head -1); BEST=${BEST:-kept-more/095829.pt}; say "best $BEST, last $LAST"
$PY mean_of.py mean-more.pt $(ls -t kept-more/*.pt | head -5)
rm -rf "$LEGO_ROOT/outputs/lie-best" "$LEGO_ROOT/outputs/lie-mean"; $PY -W ignore as_model.py "$BEST" lie-best; $PY -W ignore as_model.py mean-more.pt lie-mean
for M in best mean; do
  MOST='{"U turned": 160, "V turned": 120, "V same": 120}' $PY -W ignore lie_probe.py plans "lie-$M=lie-$M/training/averaged" mps 'U turned' 'V turned' 'V same' 2>/dev/null | tail -1 | cut -c1-300; $PY -W ignore lie_probe.py report "lie-$M" 2>/dev/null | cut -c1-300
done
$PY -W ignore drift.py winner=clean-corrections/training/averaged best=lie-best/training/averaged mean=lie-mean/training/averaged 2>&1 | grep -v objc
$PY -W ignore closing_check.py play winner=clean-corrections/training/averaged best=lie-best/training/averaged mean=lie-mean/training/averaged 2>&1 | grep -v objc | cut -c1-400
if [ "$(now)" -lt $((10#$2)) ]; then
  say "trial of the trainer"; ( while [ "$(now)" -lt $((10#$3)) ]; do sleep 1; [ "$(wc -l < "$LEGO_ROOT/outputs/trial-turn4/training/windows.jsonl" 2>/dev/null || echo 0)" -ge 3 ] && break; done; echo "trial over" > "$LEGO_ROOT/outputs/trial-turn4/training/STOP" ) &
  CODE_NAME=code-closing bash run_next.sh run trial-turn4 2>&1 | tail -25 | cut -c1-300
fi
say "LAST MINUTES DONE"; gpu_busy && say "GPU STILL BUSY"
