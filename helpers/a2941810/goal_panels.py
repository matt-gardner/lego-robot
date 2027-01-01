"""Panels like those a run scores, from pushes with opposite goals: some training states to learn by heart, and the two evaluation sets. usage: goal_panels.py"""
import json
import os
from pathlib import Path
import pickle
import sys
import time

sys.path[:0] = ['/Users/matt/lego-robot-play-images/src']


def main():
    from so101.control_model.modeling_entity_smolvla import EntityModelConfig
    from so101.control_model.simulation_dataset import EntityTrajectoryDataset
    from so101.corrections import open_main, publish_corrections
    from so101.same_state import SameState

    W, ROOT = Path(__file__).parent, Path(os.environ['LEGO_ROOT'])
    G = Path(os.environ['LEGO_PLANNER']) / 'other-commands'
    base = ROOT / 'outputs/entity-sft-corrections-2-same-model/training'
    config = EntityModelConfig(**json.loads((base / 'entity_config.json').read_text()))
    norm = json.loads((base / 'metadata.json').read_text())['normalization']
    make = lambda where: EntityTrajectoryDataset(where, 50, config.history_steps, config.max_entities, normalization=norm, wrist_rgb_provider=object(), current_rgb_only=True, box_sights=config.box_sights)
    for name, folder, training, most in (('goal-training', G / 'round-3-addition-G', True, 24), ('goal-far', G / 'opposite-goals/EVALUATION-ONLY-far', False, 60), ('goal-near', G / 'opposite-goals/EVALUATION-ONLY-near', False, 80)):
        out = W / f'panels/{name}.pkl'
        if out.exists():
            continue
        own = ROOT / 'data/corrections' / f'plans-{folder.name}'
        if not (own / 'sft/CURRENT.json').exists():
            for one in sorted(folder.glob('trajectories/pile_*/traj_*')):
                link = own / 'trajectories' / one.parent.name / one.name
                link.parent.mkdir(parents=True, exist_ok=True)
                if not link.exists():
                    link.symlink_to(one.resolve())
            _, skipped = publish_corrections(own, open_main(ROOT / 'data'), evaluation=not training)
            print(time.strftime('%T'), name, 'left out', skipped, flush=True)
        panel = SameState(own / 'sft', make, most=most, renderer={'samples': 256}, training=training)
        out.write_bytes(pickle.dumps(panel))
        print(time.strftime('%T'), name, len(set(panel.states)), 'states,', len(panel.samples), 'answers,', len(set(panel.piles)), 'piles', flush=True)


if __name__ == '__main__':
    main()
