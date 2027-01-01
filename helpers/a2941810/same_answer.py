"""Are the turn answers taught by fast_mix the ones the real trainer would teach for the same windows? GPU: renders 16."""
import json, sys
import numpy as np
def main():
    import fast_mix2 as f, lie_probe as l
    from so101.control_model.dense_wrist_provider import DenseProvider
    from so101.control_model.seen_command import Errors
    from so101.control_model.simulation_dataset import EntityTrajectoryDataset
    from so101.corrections import CorrectionBatches
    st = json.loads((l.ROOT/'outputs'/l.WINNER/'metadata.json').read_text())['normalization']
    p = DenseProvider(graph_reuse=True, simulated_command=True, partial_future_geometry=True, signed_geometry=True, renderer={'samples': 256}); p.seen = Errors()
    b = CorrectionBatches(l.ROOT/'data/corrections/turns-round5/sft', lambda r: EntityTrajectoryDataset(r, 50, 4, 4, normalization=st, wrist_rgb_provider=p, current_rgb_only=True, seen_command=Errors()), seed=0, workers=1, renderer={'samples': 256})
    v = b.snapshot.view; e = v.report['corrections']; jobs = [(k, r) for k, (_, _, s, _, _) in sorted(b.snapshot.data.items()) for r in [b.snapshot.segments[s][0]['recording_id']] if e[r].get('newest') == 'turn-scenes' and int(k.rsplit(':', 1)[1]) == e[r]['decision_frame']][::70][:16]
    off = {s: [] for s in (-2, -1, 0, 1, 2)}; joint = []; keys = None
    for (k, r), q in zip(jobs, b.packets([k for k, _ in jobs])):
        t = v.trajectory(v.report['recordings'][r]['trajectory']); need, wanted, applied = l.needed(t, e[r]['decision_tick']); s = q['sample']
        mine = f.turn_sample(dict(sample={x: np.asarray(s[x]) for x in ('images','history_state','history_action','entity_mask','entity_box','entity_visibility')} | {'roles': s['roles']}, applied=applied, wanted=wanted, limits=t.joint_limits, number=0), st)
        last = np.asarray(s['history_action'])[-1] * np.asarray(st['action_std']) + np.asarray(st['action_mean'])
        A, B = (f.decode_actions(np.asarray(x, np.float32)[..., :6], last, st) for x in (s['actions'], mine['actions']))
        for d in off: off[d].append(np.abs(A[max(0, -d):50 - max(0, d), :5] - B[max(0, d):50 - max(0, -d), :5]).mean())
        joint.append(np.abs(A - B).max(0)); keys = {x for x in s} ^ {x for x in mine}
    print('mean difference in degrees when mine is moved by so many rows', {d: round(float(np.mean(x)), 3) for d, x in off.items()}); print('largest by joint', np.max(joint, 0).round(2).tolist(), '| keys only in one', sorted(keys)); b.close()
    worst = float(np.max(joint)); print('SAME ANSWERS' if worst < .3 else 'DIFFERENT ANSWERS', round(worst, 2)); sys.exit(worst >= .3)
if __name__ == '__main__': main()
