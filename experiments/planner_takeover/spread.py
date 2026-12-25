"""Where hands stop, from stops.py, as a spread for near_starts.py. usage: spread.py STOPS.json OUT.json

The turn is measured against one recorded grasp, but a brick may be gripped from two or four sides, so it only counts up to a
quarter turn: at most 45 degrees. Stops farther than 40 mm sideways or 25 mm above are not near the piece.
"""
import json
import math
from pathlib import Path
import sys

rows = []
for row in json.loads(Path(sys.argv[1]).read_text()):
    out, across, above = row['off_mm']
    if math.hypot(out, across) > 40 or above > 25:
        continue
    turn = row['turn_deg'] % 90
    rows.append(dict(off_mm=[out, across, max(0., above)], turn_deg=min(turn, 90 - turn), jaw_deg=max(-3., min(8., row['jaw_deg'] - row['jaw_recorded_deg']))))
Path(sys.argv[2]).write_text(json.dumps(rows))
print(len(rows), 'stops')
