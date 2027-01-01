"""Real render worker, one process: the same looks with room for all piles and with room for two, so that piles are dropped and come back. Every input must be the same to the bit. About 2 GB."""
import json, os, sys, time
from pathlib import Path
import numpy as np

def looks(room, folders, config, norm):
    from so101 import rollout_policy as r
    from so101.trajectory_data import load_trajectory
    renders = r.Renders(1, config, norm, kept=room); out = {}; told = time.time(); saved = {f: load_trajectory(f) for f in folders}
    for turn in range(2):
        for i, f in enumerate(folders):
            t = saved[f]; k = 60 + 20 * turn; at = slice(k - 3, k + 1); ticks = t.observation_ticks[at]
            renders.ask(0, f, dict(frame=k, seed=7 + i, joints=t['joint_positions_rad'][at], previous_applied=t['applied_joint_targets_rad'][ticks - 1], arm_poses=t['arm_poses_xyz_wxyz'][at], body_poses=t['body_poses_xyz_wxyz'][at]))
            got = []
            while not got: got = renders.ready(.05)
            out[turn, i] = got[0][1]
    report = renders.report(); renders.close(); print('room', room, report, round(time.time() - told), 's', flush=True); return out

if __name__ == '__main__':
    from so101.control_model.modeling_entity_smolvla import EntityModelConfig
    from so101 import rollout_policy as r
    D = Path(os.environ['LEGO_ROOT']); K = D/'outputs/original-entity-sft-256-k/training'; config = EntityModelConfig(**json.loads((K/'entity_config.json').read_text())); norm = json.loads((K/'metadata.json').read_text())['normalization']
    v = json.loads((D/'data/sft/revisions'/json.loads((D/'data/sft/CURRENT.json').read_text())['revision']/'collection.json').read_bytes())
    folders = [str(D/'data/trajectories'/n) for n in sorted(x['trajectory'] for x in v['recordings'].values() if x['command'] == 'grasp')[::300]][:5]
    many = looks(48, folders, config, norm); few = looks(2, folders, config, norm)
    again = looks(48, folders, config, norm)
    def differ(a, b):
        out = {}
        for k in a:
            if isinstance(a[k], (str, list, tuple)): d = a[k] != b[k]
            else:
                x, y = np.asarray(a[k]).astype(float), np.asarray(b[k]).astype(float); d = 0 if np.array_equal(x, y) else (round(float(np.mean(x != y)), 5), float(np.abs(x - y).max()))
            if d: out[k] = d
        return out
    for x in many: print(x, 'dropped against kept', differ(many[x], few[x]), '| kept twice', differ(many[x], again[x]))
    same = [all(np.array_equal(np.asarray(a[k]), np.asarray(b[k])) if not isinstance(a[k], (str, list, tuple)) else a[k] == b[k] for k in a) for a, b in ((many[x], few[x]) for x in many)]
    print('looks', len(same), 'identical', sum(same), '| pictures differ between piles:', not np.array_equal(many[0, 0]['images'], many[0, 1]['images']), '| keys', sorted(many[0, 0]))
