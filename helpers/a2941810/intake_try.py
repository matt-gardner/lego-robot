"""Do recordings of a new kind go through the loop's own intake and its live pictures (fa28182d's piles with pieces laid aside, Dec 31)? The set is made in a folder of its own by loop_publish.py's own code and never named to the loop.
usage: intake_try.py NAME FOLDER-WITH-pile_*/traj_* OUT.png"""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

import loop_publish


def main():
    from PIL import Image, ImageDraw
    from so101.control_model.simulation_dataset import EntityTrajectoryDataset
    from so101.control_model.dense_wrist_provider import DenseProvider
    from so101.control_model.seen_command import Errors
    from so101.corrections import CorrectionBatches
    name, source, made = sys.argv[1], Path(sys.argv[2]), Path('/tmp') / sys.argv[1]
    (made / 'loop/answered').mkdir(parents=True)
    (made / 'loop/answered/trajectories').symlink_to(source)
    real, lines = loop_publish.P, []
    for f in sorted(source.glob('pile_*/traj_*')):
        frame = json.loads((f / 'trajectory.json').read_text())['correction']['decision']
        lines.append(dict(trajectory=f'{f.parent.name}/{f.name}', command='grasp', source='mass', frames=dict(seen=15, start=15, closes=46)))
        print(f.name, 'decision', frame)
    (made / 'lines.json').write_text(json.dumps(lines))
    never = loop_publish.barred()
    loop_publish.barred, loop_publish.P = lambda: never, made
    sys.argv[1:] = [name, str(made / 'lines.json')]
    loop_publish.main()
    loop_publish.P = real
    store = loop_publish.DATA / 'corrections' / name / 'sft'
    norm = json.loads((Path(os.environ['LEGO_ROOT']) / 'outputs/c-1/weights-492-mean/metadata.json').read_text())['normalization']

    provider = DenseProvider(graph_reuse=True, simulated_command=True, partial_future_geometry=True, signed_geometry=True, renderer={'samples': 256})
    provider.seen = Errors()

    def make(root, excluded=()):
        found = EntityTrajectoryDataset(root, 50, 4, 4, normalization=norm, excluded_sources=excluded, wrist_rgb_provider=provider, current_rgb_only=True, seen_command=Errors())
        found.target_mask, found.open_table = True, 1.
        return found
    batches = CorrectionBatches(store, make, workers=1, renderer={'samples': 256})
    own = {}
    for key, (_, _, segment, _, _) in batches.snapshot.data.items():
        own.setdefault(batches.snapshot.segments[segment][0]['recording_id'], []).append(key)
    first = [min(keys, key=lambda k: int(k.rsplit(':', 1)[1])) for keys in own.values()]
    sheet = Image.new('RGB', (340 * len(first), 280), 'white')
    for i, (packet, rid) in enumerate(zip(batches.packets(first), own)):
        sample = packet['sample']
        picture = np.asarray(sample['images']).reshape(-1, *np.asarray(sample['images']).shape[-3:])[-1]
        picture = np.moveaxis(picture, 0, -1) if picture.shape[0] == 3 else picture
        picture = (picture * (255 if picture.max() <= 1.01 else 1)).astype(np.uint8).copy()
        mask = np.asarray(sample['target_mask'])
        edge = mask & ~(np.roll(mask, 1, 0) & np.roll(mask, -1, 0) & np.roll(mask, 1, 1) & np.roll(mask, -1, 1))
        if picture.shape[:2] == mask.shape:
            picture[edge] = [255, 0, 255]
        sheet.paste(Image.fromarray(picture), (340 * i, 30))
        ImageDraw.Draw(sheet).text((340 * i + 4, 8), f'{rid[-40:]} mask {int(mask.sum())} px', fill='black')
        print(rid, 'windows', len(own[rid]), 'mask pixels', int(mask.sum()), 'first command of the taught plan', np.round(np.asarray(sample['action'])[0], 2).tolist() if 'action' in sample else '')
    sheet.save(OUT)
    batches.close()
    print('INTAKE OVER')


if __name__ == '__main__':
    OUT = sys.argv[3]
    main()
