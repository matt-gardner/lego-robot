#!/bin/bash
# Per-batch report helper (reads only; never writes into the run tree).
# usage: batch_report.sh RUN_DIR BATCH_NAME OUT_DIR     env: PY (python with numpy), LABELS, TRIAGE
#   1. summarize_pile_run.py over the whole RUN (to OUT_DIR/summary, overwriting only that copy)
#   2. solo_scan.py over every pile of BATCH_NAME (to OUT_DIR/solo-<batch>.jsonl; refuses to overwrite)
#   3. prints the batch's SUMMARY row, the rejected piles by gate, and the 3 longest solos
set -euo pipefail
cd "$(dirname "$0")/.."
RUN=${1:?RUN_DIR}; B=${2:?BATCH_NAME}; OUT=${3:?OUT_DIR}
PY=${PY:-/workspace/v0618/bin/python}
LABELS=${LABELS:-/workspace/tests/labels/fasttest-labels.txt}
TRIAGE=${TRIAGE:-/mnt/dockyard/lego-robot-data/outputs/physics-fasttests-001/triage}
test -d "$RUN/$B"
mkdir -p "$OUT/summary"
ARGS=(--out "$OUT/summary" --overwrite)
test -f "$LABELS" && ARGS+=(--labels "$LABELS")
test -d "$TRIAGE" && ARGS+=(--triage "$TRIAGE")
$PY scripts/summarize_pile_run.py "$RUN" "${ARGS[@]}" 2>/dev/null | grep -v '^LEGOPHYS' > /dev/null
grep -E "^\| ($B|batch) " "$OUT/summary/SUMMARY.md" | head -3
$PY scripts/solo_scan.py "$OUT/solo-$B.jsonl" "$RUN/$B"/seed_*/pile_0001 2>/dev/null
python3 - "$RUN/$B" "$OUT/solo-$B.jsonl" <<'EOF'
import json, sys, pathlib
b = pathlib.Path(sys.argv[1])
acc = json.loads((b / "accepted.json").read_text())
for k, v in acc.items():
    if k.startswith("rejected") and v:
        print(k, sorted(x["pile"].split("/")[0] if isinstance(x, dict) else str(x).split("/")[0] for x in v))
pre = b / "accepted-pre-stability.json"
if pre.exists() and not acc.get("rejected_post_accept"):
    before = {x["pile"] if isinstance(x, dict) else x for x in json.loads(pre.read_text())["accepted"]}
    after = {x["pile"] if isinstance(x, dict) else x for x in acc["accepted"]}
    print("rejected_post_accept", sorted(p.split("/")[0] for p in before - after))
rows = sorted((json.loads(l) for l in open(sys.argv[2])), key=lambda r: -r["solo_s"])
be = sorted(b.glob("seed_*/BUDGET_EXCEEDED.json"))
n_seeds = len(list(b.glob("seed_*/"))) or 1
print(f"budget_exceeded {len(be)}/{n_seeds} ({100 * len(be) / n_seeds:.1f}%)",
      [json.loads(f.read_text())["seed"] for f in be] if be else "")
for r in rows[:3]:
    print("solo", r["pile"].split("/")[-2], r["solo_s"], "s", r["kind"], "bumps", r["bumps"], r["part"])
EOF
