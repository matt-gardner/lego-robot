"""On the very states of the scoring set: how far the plan of k follows the box, by the earlier 30 mm test and by the other targets. CPU only, own code for sampling and distances.
usage: follow_states.py COMMAND MOMENT COUNT"""
import json, os, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
os.environ.setdefault('LEGO_CODE', '/Users/matt/lego-robot-sft-next')
import torch
torch.set_num_threads(6)
import follow_box as f
from itertools import combinations
from scipy.spatial.transform import Rotation
from so101.corrections import EVALUATION, CorrectionWindows, decision_frame
from so101.control_model.rolling_resident import Snapshot


def main():
    import pickle
    f.K = f.D / 'outputs/original-entity-sft-256-k/training'; policy = f.model()
    rows = pickle.load(open(Path(__file__).parent / 'groups_evaluation.pkl', 'rb')); want = sys.argv[1]
    snap = Snapshot(f.D / 'data/corrections/round-1-evaluation/sft'); view = snap.view; groups = defaultdict(list)
    for r in rows:
        rid = snap.segments[snap.data[r['key']][2]][0]['recording_id']; t = view.trajectory(view.report['recordings'][rid]['trajectory']); entry = view.report['corrections'][rid]
        if r['command'] == want: groups[r['state']].append((r, t, entry))
    from so101.wrist_renderer import PartLibrary
    from so101.control_model.live_amodal import sight
    import mitsuba as mi
    mi.set_variant('scalar_rgb'); library = PartLibrary(); from so101.live_dense_photo import PROFILES
    with np.load(PROFILES / 'dense_arm_visual_v1.npz', allow_pickle=False) as rig: camera = json.loads(rig['meta'].item())['camera']
    for state, own in groups.items():
        samples, wanted, info = [], [], []
        for r, t, entry in own:
            s = {k: np.asarray(v) if hasattr(v, 'numpy') else v for k, v in r['sample'].items()}; g = f.robot_of(t); fr = decision_frame(t); i = t.command['target_index']; lim = np.array(t.joint_limits)
            last = f.encode_joints(t['applied_joint_targets_rad'][t.observation_ticks[fr] - 1], t.joint_limits).astype(np.float32)
            tip = lambda chunk: g.hand(np.clip(f.decode_joints(f.decode_actions(np.asarray(chunk, np.float32)[..., :6], last, f.norm), t.joint_limits)[49], lim[:, 0], lim[:, 1])) * 1e3
            base = {k: s[k] for k in ('images', 'history_state', 'history_action', 'actions', 'entity_box', 'entity_visibility', 'entity_mask', 'entity_depth_m', 'entity_depth_valid', 'entity_camera_position', 'task', 'roles')}; base['task'] = s['task']
            body, link = t['body_poses_xyz_wxyz'][fr, i], t['arm_poses_xyz_wxyz'][fr, camera['link']]; turn, rot = (Rotation.from_quat(np.roll(q, -1)).as_matrix() for q in (body[3:], link[3:])); origin, basis = link[:3] + rot @ np.array(camera['pos']), rot @ np.array(camera['rot']); hull = library.hull(t.parts[i]); middle = (hull.min(0) + hull.max(0)) / 2
            where = [k for k in range(2) if 'destination' not in str(s['roles'][k])][0]; ahead = body[:2] - g.frames(np.zeros(6))[0][0][:2]; ahead /= np.linalg.norm(ahead); side = np.array([-ahead[1], ahead[0]]); shifted = []
            for way in (ahead, -ahead, side, -side):
                move = np.array([*(.03 * way), 0.]); box = np.array(base['entity_box']); assert np.abs(np.float32(sight(hull @ turn.T + body[:3], turn @ middle + body[:3], origin, basis)) - box[where]).max() < 1e-5; box[where] = sight(hull @ turn.T + body[:3] + move, turn @ middle + body[:3] + move, origin, basis); shifted.append((way, dict(base, entity_box=box)))
            samples.append((base, shifted, tip)); wanted.append(tip(s['actions'])); info.append((i, float(np.linalg.norm(body[:2] - g.hand(t['joint_positions_rad'][fr])[:2]) * 1e3), entry['moment'], entry['decision'], len(t.parts)))
        plans, follows = [], []
        for base, shifted, tip in samples:
            out = f.plans(policy, [base, *[x for _, x in shifted]], [11, 12]); ends = [np.mean([tip(c) for c in o], 0) for o in out]; plans.append(ends[0]); follows.append(float(np.mean([(e - ends[0])[:2] @ way / 30 for e, (way, _) in zip(ends[1:], shifted)])))
        parts = [((plans[a] - plans[b]) @ (wanted[a] - wanted[b]) / ((wanted[a] - wanted[b]) @ (wanted[a] - wanted[b])), np.linalg.norm(wanted[a] - wanted[b]), np.linalg.norm(plans[a] - plans[b])) for a, b in combinations(range(len(plans)), 2) if np.linalg.norm(wanted[a] - wanted[b]) > 10]
        f.say(want, state[:22], 'moment', {x[2] for x in info}, 'decision', info[0][3], 'pieces', info[0][4], '| follows 30 mm', np.round(follows, 2).tolist(), '| other targets: separation', [f'{p[0]:.2f} (planner {p[1]:.0f} mm apart, policy {p[2]:.0f})' for p in parts], '| hand to piece mm', [round(x[1]) for x in info])


main()
