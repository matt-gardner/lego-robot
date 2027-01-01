"""The by-heart panel within classes of the needed change, so that groups of another make-up can be compared. usage: byheart_classes.py NAME=WEIGHTS ..."""
import os, pickle, sys
import numpy as np
import byheart as b
import torch
from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
from so101.rollout_policy import BatchPolicy
rows = [r for f in sorted(b.W.glob('byheart-panel*.pkl')) for r in pickle.loads(f.read_bytes())]
need = [b.change(r['planner'], b.closes(r['planner'])) for r in rows]
CLASSES = {'all': lambda n: True, 'turn 10+': lambda n: np.linalg.norm(n[3:]) >= 10, 'turn under 10': lambda n: np.linalg.norm(n[3:]) < 10, 'beside 6+ mm': lambda n: np.linalg.norm(n[:2]) >= 6}
for word in sys.argv[1:]:
    name, weights = word.split('=')
    loaded = load_entity_checkpoint(b.ROOT / 'outputs' / weights, 'mps'); loaded[0].float().eval()
    kept, plain = [], b.summary
    b.summary = lambda rows_, plans: kept.append(plans)
    with torch.no_grad():
        b.panel(BatchPolicy(loaded, sizes=(16,)).decide, loaded[2])
    b.summary = plain
    for c, rule in CLASSES.items():
        some = [i for i, n in enumerate(need) if rule(n)]
        found = plain([rows[i] for i in some], [kept[0][i] for i in some])
        for g in os.environ.get('SHOW', 'taught apart new guard').split():
            if g in found:
                x = found[g]; print(name.ljust(8), c.ljust(14), g.ljust(7), 'n', x['of'] // 2, 'closes', x['closes_within_half_a_second'], 'early', x['too_early'], '| shift', list(x['shift_mm'].values()), '| turn', list(x['turn_deg'].values()), flush=True)
    del loaded; torch.mps.empty_cache()
