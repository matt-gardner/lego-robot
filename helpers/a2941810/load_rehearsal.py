"""The loading part of a resume, on the CPU, at ROOT (LEGO_ROOT). Run it where the old place cannot be read."""
import json, os, sys, time
from pathlib import Path
import numpy as np, torch
R = Path(os.environ['LEGO_ROOT']); K, O = R/'outputs/original-entity-sft-256-k/training', R/'outputs/grasp-rl-1/training'; say = lambda *a: print(time.strftime('%T'), *a, flush=True)
OLD = Path(sys.argv[2])  # The place that must not be needed.
try: os.listdir(OLD); say('WARNING: the old place can be read, this proves little')
except PermissionError: say('the old place cannot be read')
from so101.control_model.modeling_entity_smolvla import base_model, load_entity_checkpoint, save_entity_checkpoint
name = json.loads((K/'metadata.json').read_text())['source_checkpoint']; say('base model', name, '->', base_model(name))
policy, config, norm = loaded = load_entity_checkpoint(K, 'cpu'); policy.float().eval(); say('weights and base model loaded')
state = torch.load(O/'state.pt', map_location='cpu', mmap=True, weights_only=False); policy.load_state_dict(state['model']); say('state of update', state['update'], 'loaded')
out = Path(sys.argv[1]); save_entity_checkpoint(out, policy, config, name, norm, exist_ok=True); say('saved again, names its base', json.loads((out/'metadata.json').read_text())['source_checkpoint'])
again = load_entity_checkpoint(out, 'cpu')[0]; a, b = policy.state_dict(), again.state_dict(); assert a.keys() == b.keys(); say('and loaded again, the same tensors:', all(torch.equal(a[k].to(b[k].dtype), b[k]) for k in a)); del again, a, b
from so101.control_model.rolling_resident import Snapshot
from so101.control_model.simulation_dataset import EntityTrajectoryDataset
from so101.trajectory_data import load_trajectory
from so101.policy_trial import recorded_success_tick
s = Snapshot(R/'data/sft'); d = EntityTrajectoryDataset(s.root, 50, config.history_steps, config.max_entities, normalization=norm, excluded_sources=tuple(s.view.split['validation']), wrist_rgb_provider=object(), current_rgb_only=True, box_sights=config.box_sights)
say('view', len(s.view.report['recordings']), 'recordings,', len(d.samples), 'windows; rows of one:', len(d.episodes[0][2][:]))
names = [r['trajectory'] for r in s.view.report['recordings'].values() if r['command'] == 'grasp'][::200]; ts = [load_trajectory(R/'data/trajectories'/n) for n in names]
say(len(ts), 'recordings with piles and part files:', sum(len(t.parts) for t in ts), 'pieces, reference', recorded_success_tick(ts[0]))
import zipfile
say('part sources at', os.environ['SO101_LDRAW_SOURCE'], len(zipfile.ZipFile(Path(os.environ['SO101_LDRAW_SOURCE'])/'complete.zip').namelist()), 'files in the archive')
from transformers import AutoTokenizer
say('tokenizer', type(AutoTokenizer.from_pretrained('HuggingFaceTB/SmolVLM2-500M-Video-Instruct')).__name__); say('ALL LOADED')
