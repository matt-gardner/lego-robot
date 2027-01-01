"""noise_check.py on the CPU with a stand-in server; with an argument also the real model of the last checkpoint, given a grey picture."""
import os, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np, torch
R = Path('/Users/matt/lego-robot-rl-main'); sys.path[:0] = [str(R/'src'), str(R/'scripts'), str(R/'tests'), str(Path(__file__).parent)]
import noise_check as n
from so101.control_model.rl_update import sample_path
from so101.rollout_policy import ROWS, Known, play
import test_rollout_policy as fake

# The denoising: rows with noise are what training draws, rows without are the plain flow, whatever shares the batch.
velocity = lambda x, t: torch.sin(3 * x) * (1 + t[:, None, None]); shape = (50, 32)
Z = n.NONE; plans = [(5, 5, .1, 0, Z), (6, 6, 0., 0, Z), (5, 7, .1, 0, Z), (8, 8, .1, 0, Z)]
noise = n.noises(plans, shape, 10); out = n.denoise(velocity, noise, [p[2] for p in plans], 10)
want = sample_path(velocity, shape, 10, .1, [5, 8], 'cpu').latents[-1]
assert torch.equal(out[0], want[0]) and torch.equal(out[3], want[1]), 'C is not what training draws'
x = torch.randn((11, *shape), generator=torch.Generator().manual_seed(6))[0][None]
for i in range(10): x = x - .1 * velocity(x, torch.full((1,), 1 - i / 10))
assert torch.allclose(out[1], x[0], atol=1e-5), 'A is not the plain flow'
assert torch.equal(noise[0, 0], noise[0, 2]) and not torch.equal(noise[1, 0], noise[1, 2]); print('denoising right')

# The whole run, with a success that the initial noise decides alone. A and C must be mixed, B never.
starts = [f's{i}' for i in range(16)]; episodes, table = n.plan(starts, 770025); assert len(episodes) == 512 and len({e.name for e in episodes}) == 512
class Server(fake.Server):
    decided = {}
    def act(self, slot, episode, targets, then=None):
        now = self.running[slot]; self.decided.setdefault(episode, float(targets[0, 0])); start = now[1]
        super().act(slot, episode, targets, then)
        if 'ended' in self.open[slot][1]: self.open[slot][1]['ended']['success'] = self.decided[episode] > .5
seen = defaultdict(list)
class Policy:
    def decide(self, samples, seeds, scale):
        for sample, seed in zip(samples, seeds): assert sample['seed'] == table[seed][3], 'the input seed is not the planned one'
        return np.array([np.full((50, 6), table[seed][0] / 2 ** 31) for seed in seeds]), None
    def targets(self, chunk, applied, limits): return chunk[:ROWS]
server = Server({s: 3 + i % 4 for i, s in enumerate(starts)}, 16)
play(episodes, {s: Known(Path(s), fake.LIMITS) for s in starts}, [(server, server.info)], Policy(), n.Looks(fake.Renders(), table), .1)
for e in episodes: seen[e.name[0], e.start].append([table[d['seed']] for d in e.decisions])
for s in starts:
    A, B, C, X = (seen[w, s] for w in 'ABCD'); P = starts.index(s) % 4
    for k in range(3):
        assert len({r[k][0] for r in A}) == 8 and {r[k][2] for r in A} == {0.} and len({r[k][3] for r in A}) == 1
        assert len({r[k][0] for r in B}) == 1 and len({r[k][1] for r in B}) == 8 and {r[k][2] for r in B} == {.1} and len({r[k][3] for r in B}) == 1
        assert len({r[k][0] for r in C}) == 8 and all(r[k][0] == r[k][1] == r[k][3] for r in C) and {r[k][2] for r in C} == {.1}
    for k in range(min(map(len, X))):
        assert {r[k][:4] for r in X} == {A[0][k][:4]}, 'D without its offset is not attempt 0 of A'
        inside = P <= k < P + 3; assert len({r[k][4] for r in X}) == (8 if inside else 1) and (inside or X[0][k][4] == Z) and all(r[k][4] == r[P][4] for r in X if inside)
    assert all(row[4] == Z for w in (A, B, C) for r in w for row in r)
    assert len({r[0][0] for r in B} | {r[1][0] for r in B}) == 2, 'B repeats its noise between decisions'
result = n.analyse(episodes, starts, dict(starts=[dict(before_s=2., offset_mm=0)] * 16)); n.show(result)
assert result['ways']['B']['mixed'] == 0 and result['ways']['B']['variance'] == 0 and result['ways']['A']['mixed'] > 12 and result['ways']['C']['episodes'] == 128
for e in episodes[270:]: e.outcome = None
n.analyse(episodes, starts, dict(starts=[dict(before_s=2., offset_mm=0)] * 16)); print('plan, play and evaluation right, also when ended early')

if len(sys.argv) > 1:
    from so101.control_model.live_policy import LivePolicy
    from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
    from so101.rollout_policy import NEEDED, BatchPolicy
    began = time.time(); loaded = load_entity_checkpoint(Path(sys.argv[1]), 'cpu'); loaded[0].float().eval(); print('model loaded', round(time.time() - began), 's', flush=True)
    # A sample made by the dataset's own code from a real recording, with a grey picture and made-up boxes: no GPU needed.
    import json, os, train_rl
    from so101.sft_view import SftView, current
    from so101.rl_starts import Curriculum, Front
    from so101.trajectory_data import load_trajectory
    D = Path(os.environ['LEGO_ROOT']); data = D/'data'; state = torch.load(D/'outputs/grasp-rl-1/training/state.pt', map_location='cpu', mmap=True, weights_only=False)
    loaded[0].load_state_dict(state['model']); front = state['curriculum']['fronts']['grasp']['before_s']; print('state of update', state['update'], 'front', front, flush=True); del state
    view = SftView(data/'sft/revisions'/current(data/'sft')); held = {view.report['segments'][k]['trajectory'] for k in view.report['validation_segments']}
    names = sorted(r['trajectory'] for r in view.report['recordings'].values() if r['trajectory'] not in held and r['command'] == 'grasp')
    folders = [t.folder for t in (load_trajectory(data/'trajectories'/x) for x in names) if len(t.parts) < train_rl.SMALL and (t.doc.get('engine') or {}).get('settings')]
    class Client:
        asked = []
        def add(self, name, trajectory, late): self.asked.append(name)
        def prepared(self): rows, self.asked = [dict(start=x, ready=True, late=dict(tick=0)) for x in self.asked], []; return rows
    cur = Curriculum([], dict(grasp=Front(front, 4.5)), 770025, easier=0, whole=0); stock = train_rl.Stock(Client(), cur, train_rl.Recordings(folders), 'grasp', 770025, dict(easier=0, whole=0, front=32)); stock.fill(); stock.wait(32); chosen = cur.choose(16)
    print(len(folders), 'recordings,', len(cur.starts), 'starts; chosen', [(s.before_s, s.offset_mm) for s in chosen], len({s.recording for s in chosen}), 'different recordings', round(time.time() - began), 's', flush=True)
    assert all(s.name in stock.known for s in chosen)
    class Grey:
        queue_uint8 = True
        def prepare(self, source, episode, rows, index, end):
            for row in rows[index:end + 1]:
                k = len(row['command_roles'])
                row.update(amodal_sights=np.tile([[.1, .1, .2, .0, .0, .99, 0., 0., 0.]], (k, 1)).tolist(), command_visibility=[1.] * k, command_depth_m=[.2] * k, command_depth_valid=[1.] * k, amodal_valid=[1.] * k)
        def __call__(self, source, row): return np.full((240, 320, 3), 128, np.uint8)
    samples = []
    for s in chosen[:4]:
        t = load_trajectory(stock.known[s.name].folder); lp = LivePolicy(loaded, t, device='cpu', provider=Grey()); at = slice(60, 64); ticks = t.observation_ticks[at]
        lp.observe(t['joint_positions_rad'][at], t['arm_poses_xyz_wxyz'][at], t['body_poses_xyz_wxyz'][at], t['applied_joint_targets_rad'][ticks - 1])
        samples.append({k: v.numpy() if hasattr(v, 'numpy') else v for k, v in lp.sample().items() if k in NEEDED})
    off = (.1, -.2, .3, 0., .05); table = {1: (11, 11, .1, 0, Z), 2: (12, 12, 0., 0, Z), 3: (13, 13, 0., 0, off), 4: (14, 14, .1, 0, Z)}
    mine = n.planned_policy(loaded, table, 'cpu'); mine.sizes = (4,); chunks, _ = mine.decide(samples, [1, 2, 3, 4], .1)
    usual = BatchPolicy(loaded, 'cpu', sizes=(4,)); trained = usual.decide(samples, [11, 12, 13, 14], .1)[0]; plain = usual.decide(samples, [11, 12, 13, 14])[0]
    assert np.allclose(chunks[2] - plain[2], [*off, 0.], atol=1e-5), 'D is not the plain flow plus its offset'
    far = lambda a, b: float(np.abs(a - b).max())
    limits = t.joint_limits; before = np.array(t['applied_joint_targets_rad'][ticks - 1][-1], float); g = np.random.default_rng(1).normal(size=(50, 6)).astype(np.float32)
    sent = mine.targets(g, before, limits); assert np.array_equal(sent, usual.targets(g, before, limits)) and sent.base.shape == (50, 6) and np.array_equal(sent.base[:16], sent); print('plans: the sent rows are unchanged')
    print('C against training', far(chunks[0], trained[0]), far(chunks[3], trained[3]), '| A against evaluation', far(chunks[1], plain[1]), '| for scale: noise against none', far(trained[0], plain[0]), '| all in', round(time.time() - began), 's')
    assert max(far(chunks[0], trained[0]), far(chunks[3], trained[3]), far(chunks[1], plain[1])) < 1e-3; print('REAL MODEL RIGHT')
