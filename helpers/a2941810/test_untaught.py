"""Are exactly the listed moments left out? No renderer: receive() runs with the picture, the labels and the pool replaced.
usage: test_untaught.py LIST"""
import json, os, sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from so101.control_model import rolling_native_loader as loader
from so101.control_model.rolling_resident import Snapshot

data, spans = Path(os.environ['LEGO_ROOT']) / 'data', {}
for line in Path(sys.argv[1]).read_text().splitlines():
    n, a, b = line.split()
    spans.setdefault(n, []).append((float(a), float(b)))
total = np.zeros(4, int)
for d in ('sft-audited-20261226', 'corrections/round-rl46/sft'):
    s = Snapshot(data / d)
    names = {k: s.view.report['segments'][k]['trajectory'] for k in s.segments}
    other = next(k for k in s.segments if names[k] not in spans)
    for key in [k for k in s.segments if names[k] in spans] + [other]:
        md, rows = s.segments[key]
        rows, own = [dict(r) for r in rows], spans.get(names[key], [])
        time = np.array(s.view.trajectory(names[key])['time_s'])  # The file's own clock, tick by tick.
        left_out = np.zeros(len(rows), bool)
        for f in range(loader.HISTORY - 1, len(rows) - 50):
            class Data:
                """Only what receive() asks of the dataset."""
                samples, episodes, wrist_rgb_provider = [(0, f)], [('x', md, rows)], None
                untaught_moments = spans

                def __getitem__(self, i):
                    self.wrist_rgb_provider.reads = 1
                    return dict(action_is_pad=torch.zeros(50, dtype=torch.bool))
            rgb = np.zeros(1, np.uint8)
            last = dict(recording_sha256=md['recording_sha256'], sample_index=f, tick=rows[f]['tick'], images=[dict(sha256=loader.hashlib.sha256(rgb.tobytes()).hexdigest())])
            bridge = loader.DatasetBridge(Data(), SimpleNamespace(result=lambda *a, **k: dict(last=last, rgb=rgb, accounting=0, telemetry=0)))
            bridge.jobs[0] = (0, 0, '', 0, {})
            got = bridge.receive(0, 1)['sample']['action_is_pad'].numpy()
            at = np.array([r['tick'] * .002 for r in rows[f:f + 50]])  # The controls' own clock, not the one receive() reads.
            assert np.abs(at - [time[r['source_frame']] for r in rows[f:f + 50]]).max() < .0021
            want = np.zeros(50, bool)
            for a, b in own:
                want |= (at >= a - .005) & (at <= b + .005)
            assert (got == want).all(), (names[key], f, own, at[got], at[want])
            left_out[f:f + 50] |= got
            total += [1, got.any(), got.all(), got.sum()]
        print(names[key], own, 'steps left out', int(left_out.sum()), 'of', len(rows))
print(dict(zip(('windows', 'touched', 'wholly untaught', 'steps'), total.tolist())))
