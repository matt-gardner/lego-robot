"""Are only pauses cut out of the taught steps, and do the labels stay with their step? No renderer: receive() runs with the picture and the pool replaced.
usage: test_cut.py SET [COUNT]      SET: a set below data/corrections, or ordinary. Prints how often nothing happens in the first 0.5 s, before and after, by command and phase."""
from collections import Counter, defaultdict
import json, os, sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from so101.control_model import rolling_native_loader as loader
from so101.control_model.pauses import AHEAD
from so101.control_model.rolling_resident import Snapshot
from so101.control_model.view_rows import loaded
from so101.trajectory_data import decode_actions, encode_actions

ROOT = Path(os.environ['LEGO_ROOT'])
s = Snapshot(ROOT / 'data' / ('sft-audited-20261226' if sys.argv[1] == 'ordinary' else f'corrections/{sys.argv[1]}/sft'))
norm = json.loads((ROOT / 'outputs/night-3/weights-3280-mean/metadata.json').read_text())['normalization']
keys, table, frames, valid = sorted(s.data), defaultdict(Counter), defaultdict(list), []
for i in np.random.default_rng(2).permutation(len(keys))[:int(sys.argv[2]) if len(sys.argv) > 2 else 2000]:
    pile, task, segment, f, _ = s.data[keys[i]]
    md, rows = s.segments[segment]
    rows = loaded(rows)
    last_applied = np.asarray(rows[f]['previous_applied'], np.float32)

    class Data:
        samples, episodes, wrist_rgb_provider, cut_pauses = [(0, f)], [('x', md, rows)], None, True
        normalization = lambda self: norm

        def __getitem__(self, _):
            self.wrist_rgb_provider.reads = 1
            number = torch.arange(50.)[:, None]
            return dict(action_is_pad=torch.zeros(50, dtype=torch.bool), actions=torch.from_numpy(encode_actions(np.asarray([r['action'] for r in rows[f:f + 50]], np.float32), last_applied, norm)),
                        future_box=number[..., None].repeat(1, 2, 4), future_visibility=torch.ones(50, 2), future_box_known=torch.ones(50, 2), future_center_valid=torch.ones(50, 2))
    rgb = np.zeros(1, np.uint8)
    last = dict(recording_sha256=md['recording_sha256'], sample_index=f, tick=rows[f]['tick'], images=[dict(sha256=loader.hashlib.sha256(rgb.tobytes()).hexdigest())])
    bridge = loader.DatasetBridge(Data(), SimpleNamespace(result=lambda *a, **k: dict(last=last, rgb=rgb, accounting=0, telemetry=0)))
    bridge.jobs[0] = (0, 0, '', 0, {})
    got = bridge.receive(0, 1)['sample']
    later = np.asarray([r['action'] for r in rows[f:f + 50 + AHEAD]], np.float32)
    plan, pad, known = decode_actions(got['actions'].numpy(), last_applied, norm), got['action_is_pad'].numpy(), got['future_box_known'][:, 0].numpy() > 0
    assert not pad[0] and got['actions'].shape == (50, 6) and np.isfinite(plan).all()
    at = 0  # Every taught step is a recorded one, in order; what lies between two of them stands still.
    box, count = got['future_box'][:, 0, 0].numpy().astype(int), int((~pad).sum())
    for k in range(count):
        while np.abs(later[at] - plan[k]).max() > .02:
            at += 1
            assert at < len(later), 'a taught step is not in the recording, or out of order'
        if known[k]:
            assert np.abs(later[box[k]] - plan[k]).max() < .02, 'label of another step'
            between = later[box[k - 1]:box[k]] if k and known[k - 1] else later[:1]
            assert np.abs(between - between[0]).max() <= .5001, 'more than a pause was cut'
        at += 1
    assert not (known & pad).any()
    quiet = lambda a: np.abs(a[1:16] - a[0]).max() <= 1. if len(a) > 1 else True
    phase = str(rows[f].get('phase', ''))
    for who in ((task, 'all'), (task, phase)):
        table[who].update(windows=1, before=int(quiet(later[:50])), after=int(quiet(plan[:count])), changed=int(count < 50 or box[-1] != 49 or not known.all()))
    valid.append(count)
for who, c in sorted(table.items(), key=lambda x: (x[0][0], x[0][1] != 'all', -x[1]['windows'])):
    if c['windows'] >= 20:
        print(f"{who[0][:28]:28} {who[1]:10} {c['windows']:5} | nothing in the first 0.5 s: before {c['before'] / c['windows']:.0%} after {c['after'] / c['windows']:.0%} | changed {c['changed'] / c['windows']:.0%}")
print('CUT TEST OK', len(valid), 'windows; taught steps, mean', round(float(np.mean(valid)), 1), 'under 25 in', sum(v < 25 for v in valid))
