"""WHY DOES GRPO NOT GAIN (262ce8a1, Jan 1 20:1xZ)? On the kept tries of cycles 4 and 5 (grpo-1-why/played-N.pt), with the weights before and after.
  probs: the log-probability of decisions of tries that worked and of tries that failed, mixed starts only. Six decisions a try, drawn with a fixed seed; some were learned from, some not.
  plans: the plan from fixed states (four moments of one try of every start), same noise, without added noise: where the hand is at 0.5 s and 1.7 s and when the jaws shut. With added noise .15 as well: the spread to compare with.
CHECK built in: the weights that played a cycle must give the stored probabilities back (about 5e-5 apart in the trainer's log).
usage: grpo_why.py ask WEIGHTS-BELOW-OUTPUTS     writes grpo-why-WEIGHTS.json     DEVICE=cpu SMALL=1: a short trial
       grpo_why.py list                          the replay list: 10 mixed starts of cycles 1-3, 8 tries each
At most 5 GB of graphics memory; never beside a running cycle or measurement."""
import json
import os
from pathlib import Path
import sys

import numpy as np

W = Path(__file__).parent
ROOT, P = Path(os.environ['LEGO_ROOT']), Path(os.environ['LEGO_PLANNER']) / 'other-commands'
RUN, KEPT, NOISE = ROOT / 'outputs/grpo-1', ROOT / 'outputs/grpo-1-why', .15


def ask(name):
    import torch

    import byheart as b
    from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
    from so101.control_model.rl_update import Path as Drawn, current_log_probs
    from so101.rollout_policy import BatchPolicy
    from so101.trajectory_data import decode_actions, decode_joints, load_trajectory
    from wrist_side import pose
    device, small = os.environ.get('DEVICE', 'mps'), os.environ.get('SMALL') == '1'
    if device == 'mps':
        torch.mps.set_per_process_memory_fraction(float(os.environ.get('GB_WHY', 9)) * 1e9 / torch.mps.recommended_max_memory())
    loaded = load_entity_checkpoint(ROOT / 'outputs' / name, device)
    model, s = loaded[0].float().eval(), loaded[2]
    model.model.box_to_base = .78  # As in rl_sft.py.
    policy, size, out = BatchPolicy(loaded, device, sizes=(8,)), 8, dict(weights=name, probs=[], plans=[])
    for cycle in (4, 5):
        if not (KEPT / f'played-{cycle}.pt').exists() or small and cycle == 5:
            continue
        z, rng = torch.load(KEPT / f'played-{cycle}.pt', map_location='cpu', weights_only=False, mmap=True), np.random.default_rng(cycle)
        jobs = [(g, e, int(i)) for g, kind in enumerate(z['kinds']) if kind == 'mixed' for e, episode in enumerate(z['groups'][g]) for i in sorted(rng.choice(len(episode.decisions), min(6, len(episode.decisions)), replace=False))]
        for low in range(0, size if small else len(jobs), size):
            own = jobs[low:low + size]
            full = own + [own[-1]] * (size - len(own))
            d = [z['groups'][g][e].decisions[i] for g, e, i in full]
            rows = torch.tensor([x['rows'] for x in d], device=device)
            with torch.no_grad():
                velocity = model.model._rl_velocity_function(policy.observation([x['sample'] for x in d]))
                now = current_log_probs(velocity, Drawn(torch.stack([x['latents'] for x in d], 1).to(device), NOISE), rows).cpu().numpy()
            stored = np.stack([x['probs'][:, :x['rows']].sum(1).numpy() for x in d], 1)
            for k, (g, e, i) in enumerate(own):
                out['probs'].append(dict(cycle=cycle, start=z['chosen'][g], attempt=z['groups'][g][e].name, success=bool(z['groups'][g][e].success), decision=i, apart=(now - stored)[:, k].round(5).tolist()))
        states = [(g, int(i)) for g in range(len(z['groups'])) for i in np.linspace(0, len(z['groups'][g][0].decisions) - 1, 6)[:5].astype(int)[[0, 1, 2, 4]]]
        limits = {}
        for low in range(0, size if small else len(states), size):
            own = states[low:low + size]
            full = own + [own[-1]] * (size - len(own))
            d = [z['groups'][g][0].decisions[i] for g, i in full]
            for noise, seeds in ((0., 2), (NOISE, 4)):
                for seed in range(seeds):
                    # With added noise the first noise is another one for every seed; without it the same seeds are compared between weights.
                    chunks = policy.decide([x['sample'] for x in d], [seed] * size, noise)[0]
                    for k, (g, i) in enumerate(own):
                        start = z['chosen'][g]
                        if start not in limits:
                            limits[start] = np.asarray(load_trajectory(P / 'rl-starts-1/data/trajectories' / z['rows'][start]['trajectory']).joint_limits)
                        last = (np.asarray(d[k]['sample']['history_action'])[-1] * np.asarray(s['action_std']) + np.asarray(s['action_mean'])).astype(np.float32)
                        plan = decode_joints(decode_actions(np.asarray(chunks[k], np.float32), last, s), limits[start])
                        out['plans'].append(dict(cycle=cycle, start=start, kind=z['kinds'][g], decision=i, seed=seed, noise=noise, closes=int(b.closes(plan)), hand=[np.round(1e3 * np.asarray(b.p.hand(plan[r]), float), 3).tolist() for r in (14, 49)], turn=[pose(plan[r]).round(6).tolist() for r in (14, 49)]))
        del z
    (W / f"grpo-why-{name.replace('/', '-')}{'-small' if small else ''}.json").write_text(json.dumps(out))
    apart = {c: np.array([r['apart'] for r in out['probs'] if r['cycle'] == c]) for c in {r['cycle'] for r in out['probs']}}
    print('ASKED', name, len(out['probs']), 'decisions', len(out['plans']), 'plans; mean change from the stored probabilities', {c: float(np.abs(a).mean()) for c, a in apart.items()})


def replay():
    """Fixed before any result: 10 of the mixed starts of cycles 1-3, drawn with seed 0, 8 tries each with new seeds."""
    rows = {r['name']: r for r in json.loads((W / 'rl-starts-grpo.json').read_text())}
    mixed = [(r['update'], n, won) for r in map(json.loads, (RUN / 'log.jsonl').read_text().splitlines()) if r['update'] <= 3 for n, _, won, of in r['start_s']['each'] if 0 < won < of]
    chosen = [mixed[i] for i in sorted(np.random.default_rng(0).permutation(len(mixed))[:10])]
    out = [dict(rows[n], name=f'why-{n}', number=k, seed=910000 + 100 * i + k) for i, (_, n, _) in enumerate(chosen) for k in range(8)]
    print(len(mixed), 'mixed starts to choose from;', len(out), 'tries')
    for c in chosen:
        print(c, rows[c[1]]['command'], rows[c[1]]['kind'])
    for folder in ('grpo-why-start', 'grpo-why-end'):
        (P / folder).mkdir(exist_ok=True)
        (P / folder / 'STARTS.json').write_text(json.dumps(out))


if __name__ == '__main__':
    ask(sys.argv[2]) if sys.argv[1] == 'ask' else replay()
