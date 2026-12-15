"""Extract a fixed recorded hold trajectory fixture for grasp_slip tests (read-only source)."""
import hashlib
import json
import sys
from pathlib import Path

src, out = Path(sys.argv[1]), Path(sys.argv[2])
raw = src.read_bytes()
rows = [json.loads(line) for line in raw.decode().splitlines()]
target = rows[0]["diagnostics"]["target_body_id"]
samples = []
for r in rows:
    for state in (r["pre"], r["post"]) if r is rows[0] else (r["post"],):
        samples.append({"time_s": state["time_s"], "link4": state["arm_poses_xyz_wxyz"][4],
                        "target": state["body_poses_xyz_wxyz"][target-1]})
out.write_text(json.dumps({"source": str(src), "source_sha256": hashlib.sha256(raw).hexdigest(),
    "target_body_id": target, "phase": sorted({r["phase"] for r in rows}),
    "last_native_relative_position_m": rows[-1]["diagnostics"]["tick_evidence"][-1]["relative_position_m"],
    "samples": samples}, indent=1))
