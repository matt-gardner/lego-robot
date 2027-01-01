"""Masks of the told piece beside its picture: 24 windows of the corrections, across moments, as training would get them; a contact sheet, and what the mask costs. CPU only. usage: mask_sheet.py SET OUT.png"""
from collections import defaultdict
import json
import os
from pathlib import Path
import pickle
import sys
import time

CODE = '/Volumes/App Storage/lego-robot-data/outputs/scratch-a2941810/code-mask'
sys.path[:0] = [CODE + '/src']
import cv2
import numpy as np


def main():
    from so101.control_model.modeling_entity_smolvla import EntityModelConfig
    from so101.control_model.simulation_dataset import EntityTrajectoryDataset
    from so101.corrections import CorrectionBatches

    root = Path(os.environ['LEGO_ROOT'])
    base = root / 'outputs/entity-sft-corrections-2-same-model/training'
    config, norm = EntityModelConfig(**json.loads((base / 'entity_config.json').read_text())), json.loads((base / 'metadata.json').read_text())['normalization']

    def make(where):
        ds = EntityTrajectoryDataset(where, 50, config.history_steps, config.max_entities, normalization=norm, wrist_rgb_provider=object(), current_rgb_only=True, box_sights=config.box_sights)
        ds.target_mask = True
        return ds

    b = CorrectionBatches(root / 'data/corrections' / sys.argv[1] / 'sft', make, seed=5, at_decision=.6, groups=0, closing=.3, workers=1, renderer={'samples': 256})
    try:
        by = defaultdict(list)
        while sum(map(len, by.values())) < 24:  # The same number of each command and moment, as far as there are.
            key, = b.windows.draw(1)
            kind = b.windows.command[key], b.windows.where[key]
            if len(by[kind]) < 3:
                by[kind].append(key)
        keys = [(kind, key) for kind in sorted(by) for key in by[kind]]
        timing = {}
        for asked in (True, False, True, False):  # The same windows with and without, in turn; the first pass opens the piles.
            b.bridge.ds.target_mask = asked
            began = time.perf_counter()
            packets = b.packets([key for _, key in keys])
            timing.setdefault(asked, []).append(time.perf_counter() - began)
            if asked:
                kept = packets
            else:
                assert 'target_mask' not in packets[0]['sample']
        print('seconds for', len(keys), 'windows, with the mask', np.round(timing[True], 1).tolist(), 'without', np.round(timing[False], 1).tolist())
    finally:
        b.close()
    tiles = []
    for (kind, key), packet in zip(keys, kept, strict=True):
        s = packet['sample']
        image, mask = s['images'].numpy()[0].transpose(1, 2, 0).copy(), s['target_mask'].numpy()
        told, = [i for i, (role, used) in enumerate(zip(s['roles'], s['entity_mask'].tolist())) if used and role == 'object']  # The slots are shuffled.
        seen, box = float(s['entity_visibility'][told]), s['entity_box'].numpy()[told]
        assert mask.any() == (seen > .5), (kind, mask.sum(), seen)  # The label the model has had all along says the same.
        shown = image.copy()
        edge = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]
        cv2.drawContours(shown, edge, -1, (0, 255, 0), 1)
        tile = np.concatenate([image, shown], 1)
        cv2.putText(tile, f"{kind[0]}, {kind[1]}: {mask.sum()} px", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 0), 1, cv2.LINE_AA)
        tiles.append(tile)
    rows = [np.concatenate(tiles[i:i + 3], 1) for i in range(0, len(tiles), 3)]
    cv2.imwrite(sys.argv[2], np.concatenate(rows)[..., ::-1])
    Path(sys.argv[2]).with_suffix('.pkl').write_bytes(pickle.dumps([(kind, key, p['sample']) for (kind, key), p in zip(keys, kept)]))
    print('pixels', sorted(int(p['sample']['target_mask'].sum()) for p in kept))


if __name__ == '__main__':
    main()
