"""Do the model's depth and direction answers follow the actions it is given (foresee.py)? Change of the predicted place in the CAMERA's frame when another decision's actions are put in, against how differently the two actions move the camera (from the joints, same start)."""
import pickle
import sys

import numpy as np

import foresee as f


def main(weights):
    import json
    from so101.control_model.seen_scene import wrist_rig
    rows, ans = pickle.loads(f.FILE.read_bytes()), pickle.loads((f.W / f"foresee-{weights.replace('/', '-')}.pkl").read_bytes())
    rng, other = np.random.default_rng(1), {}
    for g in {r['group'] for r in rows}:  # As in foresee.ask; sets have another order in every process, so the pair is checked below.
        pass
    at = lambda a, k: a[0][k] / max(a[0][k][2], .2) * a[1][k] * 1e3
    for g in ('stays', 'pushed', 'taken', 'carried', 'lost'):
        own = [i for i, r in enumerate(rows) if r['group'] == g]
        for k in (14, 49):
            change = np.array([np.linalg.norm(at(ans[i]['deed'], k) - at(ans[i]['another'], k)) for i in own])
            plan = np.array([np.linalg.norm(at(ans[i]['deed'], k) - at(ans[i]['plan'], k)) for i in own])
            travel = np.array([1e3 * np.linalg.norm(rows[i]['origin'][k + 1] - rows[i]['origin'][0]) for i in own])
            true = np.array([1e3 * (rows[i]['axes'][k + 1].T @ (rows[i]['piece'][k + 1] - rows[i]['origin'][k + 1])) for i in own])
            move = np.array([np.linalg.norm(true[n] - 1e3 * (rows[i]['axes'][0].T @ (rows[i]['piece'][0] - rows[i]['origin'][0]))) for n, i in enumerate(own)])
            err = {name: np.array([np.linalg.norm(at(ans[i][name], k) - true[n]) for n, i in enumerate(own)]) for name in ('deed', 'another', 'plan')}
            big = travel > 30
            m = lambda v: f'{np.median(v):.0f}' if len(v) else '-'
            print(f'{g:8} row {k + 1}: camera went {m(travel)} mm, piece moved in its view {m(move)} | answer changes with other actions by {m(change)}, with its own plan {m(plan)} | wrong by: deed {m(err["deed"])}, another {m(err["another"])}, plan {m(err["plan"])} || where the camera went over 30 mm ({big.sum()}): in view {m(move[big])}, changes {m(change[big])}, wrong by deed {m(err["deed"][big])}, another {m(err["another"][big])}, plan {m(err["plan"][big])}')


if __name__ == '__main__':
    main(sys.argv[1])
