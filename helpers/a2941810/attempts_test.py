"""attempts.py with a real episode server on the CPU; only the model and the renderer are stand-ins. In the middle all memory is asked back once. Uses /tmp."""
import json, os, shutil, subprocess, sys, threading, time, types
from pathlib import Path
import numpy as np
T = Path('/tmp/attempts-test'); shutil.rmtree(T, ignore_errors=True); (T/'server').mkdir(parents=True); (T/'flags').mkdir()
sys.path.insert(0, str(Path(__file__).parent)); import attempts as a
a.H = T/'flags'; a.COUNT = 10; a.ROOMY = 5; a.TIGHT = 1; R = a.CODE
rows = [r for r in json.loads(Path('/tmp/attempts-a/starts.json').read_text()) if r['place'] < 10]; (T/'out').mkdir(); (T/'out/starts.json').write_text(json.dumps(rows))
from so101.exchange import send, receive
def serve():
    """The real server's protocol without physics: an episode ends after 3 to 8 decisions; every third start is refused at first."""
    S, slots, change, asked, lengths = T/'server', {}, 0, [0] * 8, {}
    send(S, 'ready', dict(slots=8, mode='training'))
    while not (T/'stop').exists():
        time.sleep(.005)
        if (S/f'change-{change:08d}.npz').exists():
            info = receive(S, f'change-{change:08d}')[0]; change += 1
            if 'add' in info:
                refuse = info['add'].endswith('a') and int(info['add'][1:4]) % 3 == 0
                send(S, 'start-' + info['add'], dict(start=info['add'], **(dict(refused='NotReproduced: test') if refuse else dict(ready=True))))
        for s in range(8):
            f = S/f'act-{s}-{asked[s]}.npz'
            if not f.exists(): continue
            info, arrays = receive(S, f.stem); reply, out, now = {}, {}, slots.get(s); nxt = info.get('next')
            if info.get('episode'):
                assert now and now['name'] == info['episode'], (now, info)
                rows = [] if info.get('abandon') else list(arrays['targets'][:15]); now['sent'] += rows; now['n'] += 1; now['frames'] += len(rows)
                if info.get('abandon') or now['n'] >= now['length']:
                    n = now['frames'] + 1; ticks = np.rint(np.arange(n) / 30 / .002).astype(int); req = np.zeros((ticks[-1] + 1, 6)); ap = np.zeros((ticks[-1] + 1, 6))
                    for i, row in enumerate(now['sent']): req[ticks[i]] = row; ap[max(ticks[i] - 1, 0)] = .01 * i
                    send(S/'motion', now['name'], dict(x=1), time_s=ticks * .002, requested_joint_targets_rad=req, applied_joint_targets_rad=ap)
                    reply['ended'] = dict(episode=now['name'], success=now['n'] % 2 == 0, failure='abandoned' if info.get('abandon') else None); out['final_time_s'] = np.array([ticks[-1] * .002]); now = slots[s] = None
            if nxt and not now: now = slots[s] = dict(name=nxt['episode'], n=0, length=3 + hash(nxt['episode']) % 6, frames=0, sent=[])
            if now:
                reply.update(episode=now['name'], start=now['name']); i = now['frames']; at = round(i / 30 / .002) * .002
                out.update(time_s=np.array([at]), joints=np.zeros((4, 6)), previous_applied=np.full((4, 6), .01 * i), arm_poses=np.zeros((1, 6, 7)), body_poses=np.zeros((1, 2, 7)))
            send(S, f'seen-{s}-{asked[s]}', reply, **out); asked[s] += 1
(T/'server/motion').mkdir(); threading.Thread(target=serve, daemon=True).start(); np.seterr(all='ignore')
import so101.control_model.modeling_entity_smolvla as m, so101.rollout_policy as rp
norm = json.loads((a.ROOT/'outputs/grasp-rl-1/training/weights-25/metadata.json').read_text())['normalization']
class Model:
    def float(self): return self
    def eval(self): return self
loads = []; m.load_entity_checkpoint = lambda folder, device: (loads.append(time.time()), (Model(), None, norm))[1]
class Renders:
    def __init__(self, *x, **k): self.queue, self.busy, self.processes, self.pending = [], 0., [], 0
    def ask(self, key, folder, look): self.queue.append((key, dict(images=np.zeros((1, 3, 240, 320), np.uint8), history_state=np.zeros((4, 6), np.float32), history_action=np.zeros((4, 6), np.float32), entity_box=np.zeros((2, 9), np.float32), entity_visibility=np.ones(2), entity_mask=np.ones(2, bool), roles=['object', 'object'], task='grasp')))
    def ready(self, wait=0.): time.sleep(wait); found, self.queue = self.queue[:3], self.queue[3:]; return found
    def close(self): print('renders closed', flush=True)
rp.Renders = Renders; sizes = []
def decide(self, samples, seeds, noise_scale=0.): sizes.append(len(samples)); time.sleep(.05); return np.zeros((len(samples), 50, 6), np.float32), None
rp.BatchPolicy.decide = decide
import torch; torch.mps.set_per_process_memory_fraction = lambda *x: None; torch.mps.empty_cache = lambda: None
def interrupt():
    while len(sizes) < 8: time.sleep(.05)
    (T/'flags/guest_off').touch(); print('--- memory asked back', flush=True); time.sleep(14); (T/'flags/guest_off').unlink(); print('--- may go on', flush=True)
threading.Thread(target=interrupt, daemon=True).start()
class Crash(Exception): pass
def crash(self, samples, seeds, noise_scale=0.):
    if len(loads) >= 2 and len(sizes) > 14 and not crashed: crashed.append(1); raise Crash('killed in the middle')
    return decide(self, samples, seeds, noise_scale)
crashed = []; rp.BatchPolicy.decide = crash
try: a.play_all(T/'out', T/'server'); raise SystemExit('should have crashed')
except Crash: print('--- crashed; a new process goes on with the same server', flush=True)
a.play_all(T/'out', T/'server'); (T/'stop').touch()
lines = [json.loads(l) for l in (T/'out/attempts.jsonl').read_text().splitlines()]; names = [l['attempt'] for l in lines]
assert sorted(int(n[1:4]) for n in names) == list(range(10)), names; assert len(loads) == 3 and max(sizes) <= 8
for l in lines:
    z = np.load(T/'out/decisions'/(l['attempt'] + '.npz')); mo = np.load(T/'out/motion'/(l['attempt'] + '.npz')); n = l['decisions']
    assert z['plan_rad'].shape == (n, 50, 6) and z['images'].shape == (n, 1, 3, 240, 320) and l['motion'] and 'abandoned' not in str(l['outcome'].get('failure'))
    i = [int(np.argmin(abs(mo['time_s'] - t))) for t in z['time_s']]; ticks = np.rint(mo['time_s'][i] / .002).astype(int)
    assert abs(mo['time_s'][i] - z['time_s']).max() < 1e-9 and np.array_equal(mo['applied_joint_targets_rad'][ticks - 1], z['applied_before_rad']), 'plan and motion do not belong together'
    k = min(16, n and int(z['rows_carried_out'][0])) - 1; j = i[0] + 5; assert np.allclose(mo['requested_joint_targets_rad'][int(round(mo['time_s'][j] / .002))], z['plan_rad'][0, 5], atol=1e-6), 'row 5 of the plan was not sent'
print('RIGHT:', len(lines), 'attempts;', sum(l['decisions'] for l in lines), 'decisions; bytes per decision file', (T/'out/decisions'/(names[0] + '.npz')).stat().st_size); print(json.dumps(lines[1])[:900])
