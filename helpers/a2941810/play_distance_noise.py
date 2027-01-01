"""Is the small difference with zero weights only noise of the GPU? The same model twice, and the trial's numbers against the source's."""
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

sys.argv = sys.argv[:1] + ['none']
import play_worker as w

text = (Path(__file__).parent / 'play_distance_test.py').read_text().split('if len(sys.argv) > 1:')[0]
exec(text)
a, b = plays(w.BEST), plays(w.BEST)
print('same model twice, differs by at most, rad:', {k: round(float(np.abs(a[k] - b[k]).max()), 5) for k in a})
from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint, save_entity_checkpoint
source = w.ROOT / 'outputs' / w.BEST
policy, config, norm = load_entity_checkpoint(source, 'cpu')
config = open_distance(policy, config, norm)
with tempfile.TemporaryDirectory(dir=w.W) as folder:
    save_entity_checkpoint(Path(folder) / 'x', policy, config, json.loads((source / 'metadata.json').read_text())['source_checkpoint'], norm)
    old, new = (torch.load(f / 'model.pt', map_location='cpu', weights_only=True) for f in (source, Path(folder) / 'x'))
    print('numbers that differ', [k for k in old if old[k].dtype != new[k].dtype or not torch.equal(old[k], new[k])][:5], '| only in the new', set(new) - set(old))
