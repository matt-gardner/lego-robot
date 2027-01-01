"""The list of the standard test with Matt's own order of 16:24Z five times, other noise each, first in the row and counted apart; or, with a server's starts.json, what the server says to them.
usage: standard_list.py OUT [STARTS-OF-SERVER]"""
from collections import Counter
import json
import os
from pathlib import Path
import sys

P = Path(os.environ['LEGO_PLANNER']) / 'other-commands'
if len(sys.argv) > 2:
    said = json.loads(Path(sys.argv[2]).read_text())
    print('standard starts', Counter(said.get(r['name'], 'unknown')[:200] for r in json.loads(Path(sys.argv[1]).read_text())))
else:
    own, = json.loads((P / 'matt-a053/STARTS.json').read_text())
    rows = json.loads((P / 'standard-30/STARTS.json').read_text())
    matt = [dict(own, name=f'std-matt-{k}', seed=565000 + k, limit_s=30., recordings='other-commands/rl-starts-1/data') for k in range(5)]
    if (more := P / 'matt-0305/STARTS.json').exists():  # His two orders of 19:51Z and 20:00Z, robot moved; four times each (coordinator).
        matt += [dict(own, name=f"std-matt-0305-{own['target']}-{k}", seed=566000 + 100 * n + k, limit_s=30., recordings='other-commands/rl-starts-1/data') for n, own in enumerate(json.loads(more.read_text())) for k in range(4)]
    Path(sys.argv[1]).write_text(json.dumps(matt + rows))
