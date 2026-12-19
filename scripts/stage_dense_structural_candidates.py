"""Stage CPU-only candidate tapes; intentionally not a collection, split, or training-use decision."""
import argparse
from pathlib import Path
import traceback
import numpy as np
from overnight_pause_index import make_index
from so101.control_model.dense_tape import convert, read, sha, write


def stage(r, root, limits, *, allow_short_unobserved_tail=False):
    raw = Path(r['packet'])
    manifest = read(raw / 'manifest.json')
    assert r['hash_verified'] and r['recording_sha256'] == sha(raw / 'episode.npz')
    assert not r['holdout_excluded'] and not r['current'] and r['original_success'] is True
    row = root / 'packets' / r['id']
    public = row / 'public'
    public.mkdir(parents=True, exist_ok=False)
    files = ['episode.npz', 'manifest.json', 'frozen_command_source.json', 'supervision.npz']
    for key in ('episode.npz', 'frozen_command_source.json'):
        (row / key).symlink_to(raw / key)
    native = public / 'native_causal.npz'
    if r['causal_source'] == 'native_causal':
        path = next(p for p in (raw / 'public/native_causal.npz', raw / 'native_causal.npz') if p.is_file())
        native.symlink_to(path)
        files.append(str(path.relative_to(raw)))
    elif r['causal_source'] == 'combine_verified_proprio_applied':
        files += ['episode.proprio.npz', 'episode.applied.npz']
        with np.load(raw / files[-2]) as p, np.load(raw / files[-1]) as a:
            q = p['joint_q_rad']; applied = a['applied_joint_setpoints_rad']; ix = p['obs_to_tick']
            previous = np.arange(len(q)) - 1
            np.testing.assert_array_equal(p['previous_control_index'], previous)
            np.testing.assert_array_equal(a['previous_applied_control_index'], previous)
            assert q.shape == (len(applied) + 1, 6) and np.isfinite(applied).all()
            prior = np.zeros_like(q); prior[1:] = applied
            np.savez_compressed(native, obs_to_tick=ix, joint_q_rad=q, previous_control_index=previous,
                                previous_applied_joint_setpoints_rad=prior, has_previous_applied=previous >= 0)
    else:
        raise ValueError(f"unsupported causal source {r['causal_source']}")
    for k in ('episode.verify.json', 'behavior.json', 'supplemental_behavior.json'):
        if (raw / k).is_file(): files.append(k)
    _, plan = make_index(row / 'episode.npz',allow_short_unobserved_tail=allow_short_unobserved_tail)
    # Use converter's train-target cross-check, but never publish a trainable collection.
    paths = convert(row, raw, r, root / 'candidate_tapes', r['family'], 'train', limits, r, plan)
    n = sum(read(Path(p) / 'episode.json')['eligible_starts'] for p in paths)
    assert n == r['measured_starts']
    return dict(id=r['id'], command=r['command'], seed=r['seed'], provenance=r,
                source_hashes={k:sha(raw/k) for k in files}, original_training_admission=manifest.get('training_admission'),
                causal_hash=sha(native), eligible_starts=n, segments=paths, status='staged_only_not_admitted')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('inventory', type=Path); ap.add_argument('robot', type=Path); ap.add_argument('out', type=Path)
    a = ap.parse_args(); root=a.out.resolve(); root.mkdir(parents=True, exist_ok=False)
    assert sha(a.robot)=='6d84c23507dfb4d2a61217d4f78f64821a04b528e817d146f95735064da59176'
    limits=np.array([j['range'] for j in read(a.robot)['joints']]); rows=[]; errors=[]
    for r in read(a.inventory):
        if r.get('conversion_bucket') != 'structurally_convertible_not_admitted' or not r['behavior_confirmed_any']: continue
        try: rows.append(stage(r, root, limits))
        except Exception as e: errors.append(dict(id=r['id'],error=repr(e),traceback=traceback.format_exc()))
    result=dict(kind='candidate-tapes-not-training-use-v1', inventory_sha256=sha(a.inventory), robot_sha256=sha(a.robot), rows=rows, errors=errors)
    write(root/'candidate-index.json', result)
    print(len(rows), 'staged;', len(errors), 'exceptions;', sum(r['eligible_starts'] for r in rows), 'candidate starts')

if __name__ == '__main__': main()
