"""One batch of corrections as the trainer makes it, CPU only: opens, draws, renders. usage: CODE=... batch_check.py SET TURNED"""
from collections import Counter
import json
import os
from pathlib import Path
import sys
import time

sys.path[:0] = [os.environ['CODE'] + '/src']
from so101.control_model.modeling_entity_smolvla import EntityModelConfig
from so101.control_model.simulation_dataset import EntityTrajectoryDataset
from so101.corrections import CorrectionBatches


def main():
    root = Path(os.environ['LEGO_ROOT'])
    base = root / 'outputs/entity-sft-corrections-2-same-model/training'
    config, norm = EntityModelConfig(**json.loads((base / 'entity_config.json').read_text())), json.loads((base / 'metadata.json').read_text())['normalization']
    make = lambda where: EntityTrajectoryDataset(where, 50, config.history_steps, config.max_entities, normalization=norm, wrist_rgb_provider=object(), current_rgb_only=True, box_sights=config.box_sights)
    began = time.time()
    b = CorrectionBatches(root / 'data/corrections' / sys.argv[1] / 'sft', make, seed=61000, at_decision=.8, groups=2, closing=.5, turned=int(sys.argv[2]), newest=.5, workers=1, renderer={'samples': 256})
    print(f'opened in {time.time() - began:.0f} s')
    try:
        entries = b.snapshot.view.report['corrections']
        for _ in range(3):
            keys = b.windows.draw(16)
            packets = b.packets(keys)
            print(len(packets), 'rendered', Counter(str(entries[b.snapshot.segments[b.snapshot.data[k][2]][0]['recording_id']].get('closing_state')) for k in keys), tuple(packets[0]['sample']['images'].shape))
    finally:
        b.close()


if __name__ == '__main__':
    main()
