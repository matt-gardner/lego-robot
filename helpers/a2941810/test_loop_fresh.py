"""Test of loop_publish.py and loop_fresh.py on finished answers marked "test", beside a training (one renderer, some 4 GB, a minute). Nothing it makes is taught; its sets are deleted at the end.
A small set stands for the large one; then the same answers arrive as new ones and join its batches."""
import json
import os
from pathlib import Path
import shutil
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

W = Path(__file__).parent
sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']


def main():
    from collections import Counter
    from so101.control_model.dense_wrist_provider import DenseProvider
    from so101.control_model.seen_command import Errors
    from so101.control_model.simulation_dataset import EntityTrajectoryDataset
    from so101.corrections import CorrectionBatches
    import loop_fresh
    import subprocess
    root, out = Path(os.environ['LEGO_ROOT']) / 'data/corrections', Path('/tmp/loop-test')
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir()
    lines = [line for own in ('', '-held') for line in loop_fresh.lines_of(loop_fresh.L / f'answered{own}.jsonl')]
    print(len(lines), 'answers', dict(Counter((line['command'], line.get('source')) for line in lines)))
    (out / 'lines.json').write_text(json.dumps(lines))
    base, made = f'loop-live-test-{int(time.time())}', []
    began = time.time()
    done = subprocess.run([sys.executable, '-W', 'ignore', 'loop_publish.py', base, str(out / 'lines.json')], capture_output=True, text=True)
    print(done.stdout[-1500:], done.stderr[-1500:], round(time.time() - began, 1), 's')
    made.append(base)
    normalization = json.loads((root / base / 'sft/revisions' / json.loads((root / base / 'sft/CURRENT.json').read_text())['revision'] / 'collection.json').read_text())['normalization']
    provider = DenseProvider(graph_reuse=True, simulated_command=True, partial_future_geometry=True, signed_geometry=True, renderer={'samples': 256})
    provider.seen = Errors()

    def make(where):
        found = EntityTrajectoryDataset(where, 50, 4, 4, normalization=json.loads((Path(os.environ['LEGO_ROOT']) / 'outputs' / os.environ['WEIGHTS'] / 'metadata.json').read_text())['normalization'], excluded_sources=(), wrist_rgb_provider=provider, current_rgb_only=True, seen_command=Errors())
        found.target_mask, found.blind_grasps, found.untaught_moments, found.cut_pauses, found.open_table = True, {}, {}, True, .5
        found.told_places, found.told_place_share = json.loads((W / 'place-goals.json').read_text()), .5
        return found
    corrections = CorrectionBatches(root / base / 'sft', make, workers=1, renderer={'samples': 256})

    class Draw:
        wrong, draw = 32, corrections.windows.draw

        def __call__(self, count):
            print('older windows asked for', count, 'own-wrong ones', self.wrong)
            return (self.draw(min(count, 4)) * count)[:count]
    corrections.windows.draw = Draw()
    sft = SimpleNamespace(corrections=corrections, make=make, mix=SimpleNamespace(tally=Counter()))
    fresh = loop_fresh.Fresh(sft, out, print, sources=('test', 'play', 'mass'), start=False)
    try:
        plain = corrections.batch(6)
        fresh.refresh()
        made += fresh.names
        for step in (0, 1, 8, 16, 24, 32, 40, 200):
            fresh.step, began = step, time.time()
            batch = corrections.batch(12)
            print('step', step, len(batch['noise_of']), 'windows', batch['noise_of'].tolist(), round(time.time() - began, 1), 's', dict(sft.mix.tally), 'images', tuple(batch['images'].shape), float(batch['images'].max()), 'same entries', batch.keys() == plain.keys(), 'tasks', list(batch['task']), 'dtypes same', all(batch[k].dtype == plain[k].dtype for k in batch if isinstance(batch[k], torch.Tensor)), 'finite', all(torch.isfinite(v).all().item() for v in batch.values() if isinstance(v, torch.Tensor) and v.is_floating_point()))
        again = loop_fresh.Fresh(SimpleNamespace(corrections=SimpleNamespace(batch=None, windows=corrections.windows, pool=corrections.pool, workers=1), make=make, mix=sft.mix), out, print, start=False) if fresh.save() is None else None
        print('after a restart: known', len(again.keys), 'of', len(fresh.keys), 'drawn the same', again.drawn == fresh.drawn)
        shown = (batch['images'][-min(6, len(batch['images'])):].numpy() * 255).astype(np.uint8)
        print('picture entries', shown.shape)
        np.save(out / 'shown.npy', shown)
    finally:
        corrections.close()
        for name in made:
            shutil.rmtree(root / name)
            shutil.rmtree(W / f'blind-{name}', ignore_errors=True)
            (W / f'{name}.json').unlink(missing_ok=True)


if __name__ == '__main__':
    main()
