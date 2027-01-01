"""Starts where all 8 attempts failed, played again with saved motion, then as videos. usage: all_fail.py play|video. Runs beside RL, so it stays small."""
import json, os, sys, time
from pathlib import Path
import numpy as np
D = Path(os.environ['LEGO_ROOT']); E = D/'data/collection-logs/episode-tests'; X = E/'rl-show-1'; H = Path(__file__).parent; OUT = D/'review/all-fail-20261224'
rows = json.loads((E/'all-fail-samples.json').read_text()); say = lambda *a: print(time.strftime('%T'), *a, flush=True)

def play():
    import torch
    from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
    from so101.episode_client import EpisodeClient
    from so101.rollout_policy import BatchPolicy, Episode, Known, Renders, play as run
    from so101.trajectory_data import load_trajectory
    torch.mps.set_per_process_memory_fraction(10 * 2 ** 30 / torch.mps.recommended_max_memory())
    client = EpisodeClient(X); info = client.hello(); say(info)
    known = {}
    for row in rows:
        t = load_trajectory(D/'data/trajectories'/row['recording']); known[row['name']] = Known(t.folder, t.joint_limits); client.add(row['name'], row['recording'], row['late'])
    left, ready = set(known), []
    while left:
        for a in client.prepared(): left.discard(a['start']); say(a['start'], 'ready' if a.get('ready') else a['refused']); ready += [a['start']] if a.get('ready') else []
        time.sleep(.1)
    state = torch.load(H/'all_fail_state.pt', map_location='cpu', mmap=True, weights_only=False); loaded = load_entity_checkpoint(D/'outputs/original-entity-sft-256-k/training', 'mps')
    loaded[0].float().eval(); loaded[0].load_state_dict(state['model']); update = state['update']; del state; say('weights after update', update)
    renders = Renders(1, loaded[1], loaded[2]); episodes = [Episode(f'{n}-{s}', n, seed=s, keep_motion=True) for s in (0, 1) for n in ready]
    run(episodes, known, [(client, info)], BatchPolicy(loaded), renders, .1); renders.close()
    found = {e.name: dict(e.outcome, seed=e.seed, update=update) for e in episodes}; (H/'all_fail_outcomes.json').write_text(json.dumps(found, indent=1))
    for n, o in found.items(): say(n, 'error ' + o['error'] if 'error' in o else 'SUCCESS' if o['success'] else f"failed: {o['failure']}, {o['furthest']}", round(o.get('episode_s', 0), 1), 's')
    client.finish(); say('motions', sorted(p.name for p in (X/'motion').glob('*')))

def video():
    from so101.control_model.dual_view_video import render_video
    from so101.control_model.live_policy import LiveScene
    from so101.exchange import load
    from so101.trajectory_data import load_trajectory
    good, bad, grey = (90, 230, 90), (255, 110, 90), (170, 170, 170); found = json.loads((H/'all_fail_outcomes.json').read_text()); OUT.mkdir(exist_ok=True); OUT.chmod(0o755)
    for own in (False, True):
        for row in rows:
            name, o = row['name'], found.get(row['name'] + '-0'); path = OUT/(name + ('-recording' if own else '') + '.mp4')
            if path.exists() or not own and (o is None or 'error' in o): continue
            t = load_trajectory(D/'data/trajectories'/row['recording']); began = time.time()
            saved = t if own else load(X/'motion'/f'{name}-0.npz')[1]; at = o['late_start']['time_s'] if o and 'late_start' in o else None
            if at is None: say(name, 'no start time'); continue
            time_s = np.asarray(saved['time_s']); i = int(np.searchsorted(time_s, at - 1e-3)); live = LiveScene(t); live.add(saved['body_poses_xyz_wxyz'][i:], saved['arm_poses_xyz_wxyz'][i:])
            note = ('RECORDING, from the same moment', grey) if own else ('SUCCESS', good) if o['success'] else (f"FAILED: {o['failure']}, {o['furthest']}", bad)
            seen = render_video(live, path, every=2, samples=96, notes=[note], hold_s=1.5, time_s=time_s[i:] - at); path.chmod(0o644); say(path.name, len(time_s) - i, 'frames, table view sees', f'{seen:.0%},', round(time.time() - began), 's')

if __name__ == '__main__': dict(play=play, video=video)[sys.argv[1]]()
