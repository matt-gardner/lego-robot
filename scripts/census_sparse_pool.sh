#!/bin/bash
# Target-supply census for a sparse pool, using the same procedure as outputs/sparse-census/pool, which gave
# 2260/6333 parts graspable on piles-rust-v13s-0616-sparse-reach.
# The tool is pick-survey supply_census.py (checkout /workspace/lp-pick2 @ 8c5a532) with the census robot file.
# The census runs only on ACCEPTED piles (the union of every batch's accepted.json), split into NLISTS lists that run
# concurrently (nice 10). Graspable% = sum(vertical.graspable + tilted.graspable) / sum(len(pile.json plan)).
# The aggregation rule was checked against the dev pool (226 piles, 2260/6333).
# usage: PY=<census venv python> census_sparse_pool.sh RUN_DIR OUT_DIR    env: NLISTS (2)
# PY is REQUIRED. It must load r2 (stud-role) catalogs: the old census env /workspace/venv-jaw (legophys 0.6.15,
# 9380dd71) fails with "unknown field `role`". Use the release engine plus scipy, e.g. /workspace/vexact-census.
# Refuses to reuse an existing OUT_DIR, and never writes into RUN_DIR.
set -euo pipefail
RUN=${1:?RUN_DIR}; OUT=${2:?OUT_DIR}
PY=${PY:?set PY to a census python that loads r2 catalogs}; NLISTS=${NLISTS:-2}; pids=()
CENSUS=/workspace/lp-pick2/rust/legophys/grasp/pile_pick/supply_census.py
export ROBOT_FILE=${ROBOT_FILE:-/mnt/dockyard/lego-robot-data/outputs/dense-pick/scan/robot-6d84c235.json}   # coordinator: training robot 6d84c235 (was b0212e82)
test -f "$CENSUS" && test -f "$ROBOT_FILE"
test ! -e "$OUT" || { echo "$OUT exists; refusing to overwrite"; exit 1; }
mkdir -p "$OUT"
export PILE_ROOT="$RUN"
python3 - "$RUN" "$OUT/all.txt" <<'EOF'
import json, sys, pathlib
run = pathlib.Path(sys.argv[1]); rows = []
for b in sorted(run.glob("batch_*"), key=lambda p: int(p.name.split("_")[1].split("-")[0])):
    if not (b / "spawn-heights.json").exists():   # batch still running or not fully gated: skip
        print("skip incomplete", b.name); continue
    for p in json.loads((b / "accepted.json").read_text())["accepted"]:
        rows.append(f"{b.name}/{p['pile'] if isinstance(p, dict) else p}")
pathlib.Path(sys.argv[2]).write_text("\n".join(rows) + "\n")
print(len(rows), "accepted piles")
EOF
split -n l/$NLISTS -d "$OUT/all.txt" "$OUT/list_"
{ echo "census python $PY"; $PY -c "import legophys,legophys._native as n,hashlib;print('legophys',legophys.__version__,hashlib.sha256(open(n.__file__,'rb').read()).hexdigest())" 2>/dev/null
  echo "pick-survey $(git -C /workspace/lp-pick2 rev-parse --short HEAD)"; echo "robot $(sha256sum $ROBOT_FILE | cut -c1-16)"; } > "$OUT/CENSUS.txt"
for L in "$OUT"/list_*; do
  n=${L##*_}
  nice -n 10 $PY "$CENSUS" "$L" "$OUT/supply_$n.jsonl" > "$OUT/supply_$n.log" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait $p || { echo "census list failed (see $OUT/supply_*.log)"; exit 1; }; done
cat "$OUT"/supply_*.jsonl > "$OUT/supply_all.jsonl"
python3 - "$RUN" "$OUT/supply_all.jsonl" <<'EOF' | tee -a "$OUT/CENSUS.txt"
import json, sys
run = sys.argv[1].rstrip("/") + "/"
rows = [json.loads(l) for l in open(sys.argv[2])]
g = sum(r["vertical"]["graspable"] + r["tilted"]["graspable"] for r in rows)
parts = sum(len(json.load(open(run + r["pile"] + "/pile.json"))["plan"]) for r in rows)
print(f"piles {len(rows)} graspable {g}/{parts} = {100*g/max(parts,1):.1f}%")
EOF
