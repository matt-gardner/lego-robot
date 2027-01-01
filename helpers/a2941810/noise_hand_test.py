"""The hand's spread in mm from the real robot, and main() of noise_check.py up to the first episode, with stand-ins for GPU, server and play."""
import json, os, sys, types
from pathlib import Path
import numpy as np, torch
R = Path('/Users/matt/lego-robot-rl-main'); sys.path[:0] = [str(R/'src'), str(R/'scripts'), str(Path(__file__).parent)]
import noise_check as n
import so101.rollout_policy as rp, so101.episode_client as ec
from so101.control_model import modeling_entity_smolvla as m
from so101.trajectory_data import load_trajectory, encode_joints, decode_actions, decode_joints
D = Path(os.environ['LEGO_ROOT']); T = D/'outputs/grasp-rl-1/training'; update = torch.load(T/'state.pt', map_location='cpu', mmap=True, weights_only=False)['update']
class Client:
    def __init__(self, folder): self.asked = []
    def hello(self): return dict(mode='training', slots=32)
    def add(self, name, trajectory, late): self.asked.append(name)
    def prepared(self): rows, self.asked = [dict(start=x, ready=True, late=dict(tick=0)) for x in self.asked], []; return rows
    def finish(self): print('server told to finish')
class Renders:
    def __init__(self, *a): pass
    def close(self): print('renders closed')
norm = json.loads((T/'weights-0/metadata.json').read_text())['normalization']
class Model:
    def float(self): return self
    def eval(self): return self
    def load_state_dict(self, s): print('weights given', len(s), 'tensors')
def play(episodes, known, clients, policy, looks, noise):
    from so101.policy_trial import start_tick
    rng = np.random.default_rng(1)
    assert all(e.keep_motion for e in episodes)
    for e in episodes[:-20]:  # As if ended early.
        t = load_trajectory(known[e.start].folder); q = np.array(t['applied_joint_targets_rad'][start_tick(t, phase='close', offset_s=-1.75) - 1], float); chunk = np.zeros((16, 6), np.float32); last = encode_joints(q, t.joint_limits).astype(np.float32)
        for k in range(6):
            offset = np.zeros(6, np.float32); offset[:5] = policy.table[n.derived(e.seed, k)][4]
            real = object.__new__(Planned); real.normalization = norm; whole = np.random.default_rng(k).normal(0, .1, (50, 6)).astype(np.float32) * 0 + offset
            sent = real.targets(whole, q, t.joint_limits); assert np.array_equal(sent, rp.BatchPolicy.targets(real, whole, q, t.joint_limits)) and sent.shape == (16, 6)
            e.decisions.append(dict(targets=sent, time_s=k / 2, applied=q, rows=16))
        e.outcome = dict(success=bool(rng.random() < .4))
    raise TimeoutError('ended early')
rp.play, rp.Renders, ec.EpisodeClient = play, Renders, Client
m.load_entity_checkpoint = lambda folder, device: (print('would load', folder), (Model(), None, norm))[1]
torch.mps.set_per_process_memory_fraction = lambda *a: None
Planned = type(n.planned_policy((None, None, norm), {}, 'cpu'))
n.planned_policy = lambda loaded, table, until: types.SimpleNamespace(table=table)
sys.argv = ['x', '/nowhere', '/tmp/noise_hand.json', str(update)]; n.main()
d = json.loads(Path('/tmp/noise_hand.json').read_text()); print(d['motion'], d['starts'][:2]); assert all(set(s) >= {'name', 'folder', 'trajectory', 'late'} and s['folder'].endswith(s['trajectory']) for s in d['starts'])
f = sorted(Path(d['plans']).glob('*.npz')); a = np.load(f[0]); print(len(f), 'plan files', f[0].name, {k: a[k].shape for k in a}, f[0].stat().st_size, 'bytes'); assert a['plan_rad'].shape == (6, 50, 6)
print({k: v for k, v in json.loads(Path('/tmp/noise_hand.json').read_text()).items() if k in ('offset', 'offset_deg', 'update', 'front')})
