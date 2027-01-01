"""What the model sees at the first closing of failed tries (first_closings.py): its own mask of the told piece against the true pixels of every piece. usage: first_seen.py prepare | WEIGHTS"""
import json, os, pickle, sys
from pathlib import Path
import numpy as np
os.environ.setdefault('CODE', os.environ['CODES'] + '/code-closing')
sys.path[:0] = [os.environ['CODES'] + '/code-closing/src', os.environ['CODES'] + '/code-closing/scripts']
import push_panel as p
P, W, ROOT = Path(os.environ['LEGO_PLANNER']), p.W, p.ROOT
FILE = W / 'first-seen.pkl'


def prepare():
    from so101.control_model.dense_wrist import LiveWristScene
    from so101.control_model.live_policy import LivePolicy  # noqa: F401
    from so101.control_model.modeling_entity_smolvla import EntityModelConfig
    from so101.control_model.seen_command import JAW, Belief, Errors
    from so101.control_model.seen_scene import believe, wrist_rig
    from so101.rollout_policy import World
    from so101.trajectory_data import load_trajectory
    weights, rows, scene, rig = ROOT / 'outputs/night-3/weights-3280-mean', [], None, wrist_rig()
    config, norm = EntityModelConfig(**json.loads((weights / 'entity_config.json').read_text())), json.loads((weights / 'metadata.json').read_text())['normalization']
    data = P / 'other-commands/rl-starts-1/data/trajectories'
    known = {}
    for r in map(json.loads, open(P / 'results/first-closings.jsonl')):
        a = P / 'other-commands' / r['folder'] / 'attempts'
        if r['folder'] not in known:
            known[r['folder']] = {x['attempt']: x for x in map(json.loads, open(a / 'attempts.jsonl'))}
        line = known[r['folder']][r['attempt']]
        m, d = np.load(a / 'motion' / f"{r['attempt']}.npz"), np.load(a / 'decisions' / f"{r['attempt']}.npz")
        folder = data / line['trajectory']
        t = load_trajectory(folder)
        k = r['decision']
        f = int(np.argmin(abs(m['time_s'] - d['time_s'][k])))
        bodies, links, joints = m['body_poses_xyz_wxyz'][:f + 1], m['arm_poses_xyz_wxyz'][:f + 1], m['joint_positions_rad'][:f + 1]
        belief = believe(Belief(float(t.joint_limits[JAW, 0]), Errors()), bodies[:, r['target']], links[:, rig['link']], rig, joints[:, JAW], joints[:, JAW])
        sample = World(folder, config, norm, {'samples': 256}, Errors()).look(f, 0, joints[-4:], joints[-4:], links, bodies, belief, 'x')
        off = float(np.abs(np.asarray(sample['images'], float) - d['images'][k]).mean())
        roles_same = [str(x) for x in np.ravel(sample['roles'])] == [str(x) for x in d['roles'][k]]
        for key in ('images', 'history_state', 'history_action', 'entity_box', 'entity_visibility', 'entity_mask'):
            sample[key] = d[key][k]
        sample['roles'] = type(sample['roles'])(d['roles'][k].tolist()) if not isinstance(sample['roles'], np.ndarray) else d['roles'][k]
        scene = scene or LiveWristScene(t, samples=256)
        scene.bind_trajectory(t); scene._show()
        seen = {i: scene.renderer.visible(bodies[-1:], links[-1:], i)[0][0][0] for i in range(bodies.shape[1])}
        keep = [i for i in seen if seen[i].sum() >= 12 or i == r['target']]
        rows.append(dict(r, sample=sample, seed=int(d['seed'][k]), picture_off=off, roles_same=roles_same, told=keep.index(r['target']), masks=np.packbits(np.stack([np.asarray(seen[i], bool) for i in keep]), axis=-1)))
        if len(rows) % 20 == 0:
            p.say(len(rows), 'picture off', round(np.mean([x['picture_off'] for x in rows]), 2), 'roles', np.mean([x['roles_same'] for x in rows]))
    FILE.write_bytes(pickle.dumps(rows))
    p.say('READY', len(rows))


def read(weights):
    import torch
    from so101.control_model.mask_head import attach_mask_head, predicted_mask
    from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
    from so101.rollout_policy import BatchPolicy
    where, rows = ROOT / 'outputs' / weights, pickle.loads(FILE.read_bytes())
    loaded = load_entity_checkpoint(where, 'mps')
    loaded[0].float().eval()
    attach_mask_head(loaded[0], torch.load(where / 'mask_head.pt', map_location='cpu', weights_only=True))
    policy, thought = BatchPolicy(loaded, sizes=(1,)), {}
    loaded[0].model.action_out_proj.register_forward_pre_hook(lambda module, args: thought.update(action=args[0].detach()))
    unpack = lambda bits: np.unpackbits(bits, axis=-1).reshape(-1, 240, 320).astype(bool)
    out = []
    for r in rows:
        with torch.no_grad():
            policy.decide([r['sample']], [r['seed']])
            logits = predicted_mask(loaded[0].model, thought['action'][:1])
            sure = torch.nn.functional.interpolate(logits[:1, None].float().sigmoid(), (240, 320), mode='bilinear')[0, 0].cpu().numpy()
        masks, found = unpack(r['masks']), sure > .5
        on = np.array([(found & x).sum() for x in masks]) / max(found.sum(), 1)
        true = masks[r['told']]
        out.append(dict(folder=r['folder'], attempt=r['attempt'], pixels=int(true.sum()), marked=int(found.sum()), overlap=float((found & true).sum() / max((found | true).sum(), 1)), on_told=float(on[r['told']]), on_other=float(max([x for i, x in enumerate(on) if i != r['told']], default=0))))
    (P / 'results/first-closings-seen.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in out))
    for name in dict.fromkeys(x['folder'] for x in out):
        o = [x for x in out if x['folder'] == name]
        in_view = [x for x in o if x['pixels'] >= 40]
        print(name, len(o), '| piece in view', len(in_view), '| overlap 10/25/50%', np.percentile([x['overlap'] for x in in_view], [10, 25, 50]).round(2).tolist(), '| marks mostly another piece', sum(x['on_other'] > x['on_told'] for x in in_view), '| nothing', sum(not x['marked'] for x in in_view), '| overlap under .5', sum(x['overlap'] < .5 for x in in_view))


if __name__ == '__main__':
    prepare() if sys.argv[1] == 'prepare' else read(sys.argv[1])
