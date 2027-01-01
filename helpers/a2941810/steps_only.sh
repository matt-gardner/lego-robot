# Control: R2's run without its new corrections, 150 steps from clean-corrections; then the closing check with planned roll, next to R2's own step 150. Off the GPU by 23:56Z.
cd "$(dirname "$0")"; . ./env.sh; N=steps-only; T="$LEGO_ROOT/outputs/$N/training"; END=$(date -j -u -f "%Y-%m-%d %H:%M" "2026-12-27 23:51" +%s)
export CODE_NAME=code-closing; bash run_next.sh run $N > run-steps-only.log 2>&1 & R=$!
until [ -e "$T/kept/014533/averaged/model.pt" ] && [ -e "$T/kept/014533/averaged/metadata.json" ]; do kill -0 $R 2>/dev/null || break; [ $(date +%s) -ge $END ] && { say "OUT OF TIME"; break; }; sleep 2; done
sleep 8; say "stops the run"; echo "control: 150 steps are enough" > "$T/STOP"; wait $R; say "training over"; gpu_busy && exit 1
A=$N/training/kept/014533/averaged; [ -e "$LEGO_ROOT/outputs/$A/model.pt" ] || A=$N/training/averaged
for mode in play setup; do $PY -W ignore closing_check.py $mode winner=clean-corrections/training/averaged R2-150=dagger-2/training/kept/014533/averaged R2-450=dagger-2/training/averaged steps-150=$A 2>/dev/null | grep -v '^{\|Reducing\|Loading'; done
say "CONTROL MEASURED"; gpu_busy
