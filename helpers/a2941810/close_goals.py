"""Does the plan go as far as the planner's when only the goal differs? 05e6eddd's close goals: a held piece, the goal right below and 5-30 mm off on up to four sides from the same state (validation piles, never trained on; a probe).
usage: close_goals.py NAME=WEIGHTS-BELOW-OUTPUTS ...      GPU: renders ~240 windows once (kept in panels-seen/place-close-goals.pkl), then ~20 s per model.
separation: the plans' distance between two goals along the planner's, as a share: 1 = as far, 0 = no difference."""
import json
import os
from pathlib import Path
import pickle
import sys

W, ROOT = Path(__file__).parent, Path(os.environ['LEGO_ROOT'])
sys.path[:0] = [os.environ['CODES'] + '/code-seen/src']
import torch

from so101.control_model.dense_wrist_provider import DenseProvider
from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
from so101.control_model.seen_command import Errors
from so101.control_model.simulation_dataset import EntityTrajectoryDataset
from so101.same_state import SameState

store, file, panel = ROOT / 'data/corrections/plans-EVALUATION-ONLY-place-close-goals/sft', W / 'panels-seen/place-close-goals.pkl', None
if __name__ == '__main__':
    for label, weights in (a.split('=') for a in sys.argv[1:]):
        policy, config, statistics = load_entity_checkpoint(ROOT / 'outputs' / weights, 'mps')
        policy.eval()
        if panel is None and file.exists():
            panel = pickle.loads(file.read_bytes())
        elif panel is None:
            provider = DenseProvider(graph_reuse=True, simulated_command=True, partial_future_geometry=True, signed_geometry=True, renderer={'samples': 256})
            provider.seen = Errors()
            make = lambda root: EntityTrajectoryDataset(root, 50, config.history_steps, config.max_entities, normalization=statistics, wrist_rgb_provider=provider, current_rgb_only=True, seen_command=Errors())
            panel = SameState(store, make, seed=961000, most=240, renderer={'samples': 256})
            file.write_bytes(pickle.dumps(panel))
        with torch.no_grad():
            found = panel.evaluate(policy, config, 'mps', 'blind', (1., 1., .1), statistics, batch=32)
        print(f'{label:10}', len(panel.samples), 'answers |', {k: found[k] for k in ('states', 'piles', 'rows', 'states_compared', 'separation', 'error_mm', 'own_target_nearest', 'chance')}, flush=True)
        (W / f'close-goals-{label}.json').write_text(json.dumps(found))
        del policy
        torch.mps.empty_cache()
