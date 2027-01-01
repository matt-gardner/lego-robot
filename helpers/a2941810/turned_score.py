"""Does the planned hand turn with the piece? usage: turned_score.py render | score NAME=WEIGHTS...     One renderer, or one set of weights at a time; validation piles, nothing is trained."""
import json
import os
from pathlib import Path
import pickle
import sys
import time

CODE = Path('/Users/matt/lego-robot-turned')
sys.path[:0] = [str(CODE / 'src'), str(CODE / 'scripts')]
W, ROOT = Path(__file__).parent, Path(os.environ['LEGO_ROOT'])
OUT, say = W / 'turned', lambda *a: print(time.strftime('%T'), *a, flush=True)


def render():
    from so101.control_model.modeling_entity_smolvla import EntityModelConfig
    from so101.control_model.simulation_dataset import EntityTrajectoryDataset
    from so101.corrections import open_main, publish_corrections
    from so101.same_state import SameState

    view, skipped = publish_corrections(OUT / 'set', open_main(ROOT / 'data'), evaluation=True)
    say(len(view.report['corrections']), 'recordings,', len(skipped), 'left out', set(skipped.values()))
    K = ROOT / 'outputs/original-entity-sft-256-k/training'
    config, norm = EntityModelConfig(**json.loads((K / 'entity_config.json').read_text())), json.loads((K / 'metadata.json').read_text())['normalization']
    make = lambda where: EntityTrajectoryDataset(where, 50, config.history_steps, config.max_entities, normalization=norm, wrist_rgb_provider=object(), current_rgb_only=True, box_sights=config.box_sights)
    panel = SameState(OUT / 'set/sft', make, seed=961000, renderer={'samples': 256}, draws=4)
    part = OUT / '.panel.pkl'
    part.write_bytes(pickle.dumps(panel))
    part.replace(OUT / 'panel.pkl')
    say(len(panel.samples), 'samples of', len(set(panel.states)), 'scenes on', len(set(panel.piles)), 'piles')


def score(names):
    import numpy as np

    import so101.same_state as module
    from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint

    panel, kept, inner = pickle.loads((OUT / 'panel.pkl').read_bytes()), {}, module.compare_turns
    for name, where in names:
        module.compare_turns = lambda scenes, plans, wanted: kept.update(plans=plans, wanted=wanted) or inner(scenes, plans, wanted)
        policy, config, statistics = load_entity_checkpoint(ROOT / 'outputs' / where, 'mps')
        policy.float()
        result = panel.evaluate(policy, config, 'mps', 'blind', (1., 1., .1), statistics, batch=16)
        np.savez(OUT / f'{name}.npz', scenes=np.array(panel.states), piles=np.array(panel.piles), moments=np.array(panel.where), **kept)
        say(name, json.dumps(result))
        del policy
        import torch
        torch.mps.empty_cache()


if __name__ == '__main__':
    render() if sys.argv[1] == 'render' else score([a.split('=') for a in sys.argv[2:]])
