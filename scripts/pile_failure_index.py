"""Index table of pile failure diagnostics, joined with the data worker's 1 kHz failure classes.

For each run directory under DIAG_ROOT (written by pile_failure_diagnostics.py), joins
<run>/<seed>_<pile>/metrics.json with CLASSES_DIR/v<N>.json rows (class, net/path at
1 kHz, dominant_hz) and writes <run>/index.md plus <run>/index.json. "visible" means the
recorded (30 Hz) window envelope of the top mover is >= VISIBLE_MM, i.e. the close-up
video actually shows the failing motion. Presentation only.

usage: pile_failure_index.py DIAG_ROOT [--classes DIR] [--visible-mm 1.5]
"""
import argparse
import json
import re
from pathlib import Path

DATA = Path("/Library/MgardnerWeb/private/data/lego-robot-data")


def run_version(run_name: str):
    m = re.match(r"piles-rust-(v\d+[a-z]*)(?:-|$)", run_name)  # v11b (a rerun) must not alias v11
    return m.group(1) if m else None


def join_rows(metrics: list, classes: dict, visible_mm: float) -> list:
    """metrics: list of (pile_key 'seed_X/failed_Y', metrics.json dict). classes: pile_key -> class row."""
    rows = []
    for key, m in metrics:
        top = m["top_movers"][0]
        c = classes.get(key, {})
        rows.append(dict(
            pile=key, part=f"#{top['index']} {top['part_id']}",
            recorded_moved_mm=round(top["envelope_mm"], 3), recorded_peak_mm_s=round(top["peak_speed_mm_s"], 1),
            onset_s=top["onset_s"], parts_moving=m["parts_moving_over_floor"], parts=m["parts"],
            gate_path_mm=round(1e3 * (m["gate"].get("worst_path_m") or 0), 2),
            klass=c.get("class"), net_1khz_mm=None if c.get("net_mm") is None else round(c["net_mm"], 3),
            part_1khz=None if c.get("part") is None else f"#{c.get('body_index')} {c['part']}",
            dominant_hz=c.get("dominant_hz"), visible=top["envelope_mm"] >= visible_mm))
    rows.sort(key=lambda r: (not r["visible"], -r["recorded_moved_mm"]))
    return rows


def markdown(run: str, rows: list, visible_mm: float) -> str:
    n_vis = sum(r["visible"] for r in rows)
    out = [f"# Failure diagnostics index: {run}", "",
           f"{len(rows)} failed piles; {n_vis} visibly moving (recorded >= {visible_mm} mm). "
           "Recorded columns: the gate's settlement window in the generation recording (30 Hz, lower bounds). "
           "Class/net/Hz/1 kHz part: the data worker's classes from a separate 1 s continuation AFTER the saved end "
           "state, so a different interval and possibly a different part. Presentation only, not training data.", "",
           "| pile | visible | class (1 kHz) | net mm (1 kHz) | Hz | 1 kHz part | top mover (window) | recorded mm | peak mm/s | onset s | moving parts | gate path mm |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        onset = "still moving" if r["onset_s"] is None else f"{r['onset_s']:.2f}"
        out.append(f"| [{r['pile']}]({r['pile'].replace('/', '_')}/note.md) | {'yes' if r['visible'] else ''} | "
                   f"{r['klass'] or '?'} | {'' if r['net_1khz_mm'] is None else r['net_1khz_mm']} | "
                   f"{'' if r['dominant_hz'] is None else r['dominant_hz']} | {r.get('part_1khz') or ''} | "
                   f"{r['part']} | {r['recorded_moved_mm']} | "
                   f"{r['recorded_peak_mm_s']} | {onset} | {r['parts_moving']}/{r['parts']} | {r['gate_path_mm']} |")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("diag_root", type=Path)
    ap.add_argument("--classes", type=Path, default=DATA / "outputs/pile-failure-classes-001")
    ap.add_argument("--visible-mm", type=float, default=1.5)
    a = ap.parse_args()
    for run_dir in sorted(p for p in a.diag_root.iterdir() if p.is_dir()):
        metrics = []
        for f in sorted(run_dir.glob("*/metrics.json")):
            m = json.loads(f.read_text())
            pile_dir = Path(m["pile_dir"])
            metrics.append((f"{pile_dir.parent.name}/{pile_dir.name}", m))
        cls_path = a.classes / f"{run_version(run_dir.name)}.json"
        classes = {r["pile"]: r for r in json.loads(cls_path.read_text())["rows"]} if cls_path.exists() else {}
        rows = join_rows(metrics, classes, a.visible_mm)
        (run_dir / "index.json").write_text(json.dumps(dict(run=run_dir.name, presentation_only=True, rows=rows), indent=1))
        (run_dir / "index.md").write_text(markdown(run_dir.name, rows, a.visible_mm))
        print(run_dir.name, len(rows), "rows,", sum(r["visible"] for r in rows), "visible,",
              sum(r["klass"] is not None for r in rows), "classed")


if __name__ == "__main__":
    main()
