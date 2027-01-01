"""Windows with the told piece's mask, rendered as training would get them, to try the mask head on. CPU only. usage: mask_windows.py SET COUNT OUT.pkl"""
import json
import os
from pathlib import Path
import pickle
import sys
import time

CODE = '/Volumes/App Storage/lego-robot-data/outputs/scratch-a2941810/code-mask'
sys.path[:0] = [CODE + '/src']


def main():
    from so101.control_model.modeling_entity_smolvla import EntityModelConfig
    from so101.control_model.rolling_resident import Snapshot
    from so101.control_model.simulation_dataset import EntityTrajectoryDataset
    from so101.corrections import CorrectionBatches

    root = Path(os.environ['LEGO_ROOT'])
    base = root / 'outputs/entity-sft-corrections-2-same-model/training'
    config, norm = EntityModelConfig(**json.loads((base / 'entity_config.json').read_text())), json.loads((base / 'metadata.json').read_text())['normalization']

    def make(where):
        ds = EntityTrajectoryDataset(where, 50, config.history_steps, config.max_entities, normalization=norm, wrist_rgb_provider=object(), current_rgb_only=True, box_sights=config.box_sights)
        ds.target_mask = True
        return ds

    store = root / 'data/corrections' / sys.argv[1] / 'sft'
    b = CorrectionBatches(store, make, seed=11, at_decision=.5, groups=0, workers=3, renderer={'samples': 256}, use=Snapshot(store).view.report.get('use'))
    kept = []
    try:
        while len(kept) < int(sys.argv[2]):
            keys = b.windows.draw(16)
            for key, packet in zip(keys, b.packets(keys), strict=True):
                kept.append(((b.windows.command[key], b.windows.where[key]), key, packet['sample']))
            if len(kept) % 80 == 0:
                print(time.strftime('%T'), len(kept), flush=True)
    finally:
        b.close()
    out = Path(sys.argv[3])
    out.write_bytes(pickle.dumps(kept))
    print(time.strftime('%T'), len(kept), 'windows', out.stat().st_size // 10 ** 6, 'MB', 'without the piece in view', sum(not s['target_mask'].any() for _, _, s in kept))


if __name__ == '__main__':
    main()
