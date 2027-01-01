"""Are the targets of one state really different in what the model is fed? Real batches of the scoring set and of the training sampler, real renderer (one process).
usage: group_check.py STORE evaluation|training [GROUPS]"""
import json, os, sys, time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace as N


def main():
    sys.path.insert(0, '/Users/matt/lego-robot-sft-next/src'); os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '0'
    import numpy as np, pickle
    from so101 import wrist_renderer as R
    from so101.control_model.live_amodal import LiveAmodal
    from so101.control_model.modeling_entity_smolvla import EntityModelConfig
    from so101.control_model.simulation_dataset import EntityTrajectoryDataset
    from so101.corrections import EVALUATION, CorrectionBatches, decision_frame
    from so101.trajectory_data import decode_actions, encode_joints
    began = time.time(); store, kind = Path(sys.argv[1]), sys.argv[2]; per = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    K = Path('/Volumes/App Storage/lego-robot-data/outputs/original-entity-sft-256-k/training'); config = EntityModelConfig(**json.loads((K / 'entity_config.json').read_text())); norm = json.loads((K / 'metadata.json').read_text())['normalization']
    make = lambda root: EntityTrajectoryDataset(root, 50, config.history_steps, config.max_entities, normalization=norm, wrist_rgb_provider=object(), current_rgb_only=True, box_sights=config.box_sights)
    b = CorrectionBatches(store, make, seed=5, groups=2, workers=1, renderer={'samples': 256}, use=EVALUATION if kind == 'evaluation' else None); w = b.windows; print('open after', round(time.time() - began), 's', flush=True)
    chosen = defaultdict(list)
    if kind == 'evaluation':
        only = json.loads(os.environ['ONLY']) if 'ONLY' in os.environ else None
        for state, keys in sorted(w.states.items()):
            if only is not None and state not in only: continue
            own = defaultdict(list); [own[w.command[k]].append(k) for k in keys]
            for command, ks in own.items():
                if len(ks) > 1 and len(chosen[command]) < per: chosen[command].append((state, sorted(ks)))
        groups = [(c, s, k) for c in chosen for s, k in chosen[c]]
    else:  # As the trainer draws them: whole batches of 16.
        groups = []
        for _ in range(per * 3):
            keys = w.draw(16); by = defaultdict(list); [by[w.state_of[k]].append(k) for k in keys if k in w.state_of]; groups += [('/'.join(sorted({w.command[k] for k in ks})), s, ks) for s, ks in by.items() if len(ks) > 1]
    library = R.PartLibrary() if False else None
    segments, view = b.snapshot.segments, b.snapshot.view; kept = []; bad = defaultdict(int)
    for command, state, keys in groups:
        packets = b.packets(keys); rows = []
        for key, packet in zip(keys, packets):
            s = packet['sample']; rid = segments[b.snapshot.data[key][2]][0]['recording_id']; t = view.trajectory(view.report['recordings'][rid]['trajectory']); f = decision_frame(t); assert f == int(key.rsplit(':', 1)[1])
            roles = [str(x) for x in s['roles']]; box, mask = np.asarray(s['entity_box']), np.asarray(s['entity_mask'])
            live = N(library=LIB, parts=t.parts, target_index=t.command['target_index'], phrase=t.command['phrase'], goal=None if t.command['goal_xy'] is None else np.asarray([*t.command['goal_xy'], -.003]), _rig=RIG, _bodies=t['body_poses_xyz_wxyz'], _links=t['arm_poses_xyz_wxyz'])
            true = LiveAmodal(live).sights(live, f); fed = {}
            for i in range(int(mask.sum())): fed['goal' if 'destination' in roles[i] else 'piece'] = box[i]
            off = dict(piece=float(np.abs(fed['piece'] - np.array(true[0])).max()), **({'goal': float(np.abs(fed['goal'] - np.array(true[1])).max())} if 'goal' in fed else {}))
            ticks = t.observation_ticks[f:f + 50]; q = encode_joints(t['requested_joint_targets_rad'][ticks], t.joint_limits); last = np.asarray(s['history_action'])[-1] * np.asarray(norm['action_std']) + np.asarray(norm['action_mean'])
            label = float(np.abs(decode_actions(np.asarray(s['actions'])[..., :6].astype(np.float32), last.astype(np.float32), norm) - q).max())
            rows.append(dict(target=t.command['target_index'], goal=t.command['goal_xy'], box=box, off=off, label=label, actions=np.asarray(s['actions']), images=np.asarray(s['images']), state=np.asarray(s['history_state']), action=np.asarray(s['history_action']), task=s['task'], future=np.asarray(s['future_box'])))
        one = rows[0]; differ = [float(np.abs(np.sort(r['box'], 0) - np.sort(one['box'], 0)).max()) for r in rows[1:]]; same = all(np.array_equal(r[k], one[k]) for r in rows for k in ('images', 'state', 'action')); act = [float(np.abs(r['actions'] - one['actions']).max()) for r in rows[1:]]
        worst = max(max(r['off'].values()) for r in rows); label = max(r['label'] for r in rows)
        bad['box is not its own'] += worst > 1e-5; bad['boxes equal'] += any(x < 1e-6 for x in differ); bad['picture or joints differ'] += not same; bad['label is not its own'] += label > 1e-2; bad['labels equal'] += any(x < 1e-6 for x in act)
        print(f"{command:10} {state[:26]:26} targets {[r['target'] for r in rows]} tasks {sorted({r['task'][:24] for r in rows})} | fed boxes differ {np.round(differ, 3).tolist()}, from own projection at most {worst:.1e} | picture, joints, last target equal {same} | labels differ {np.round(act, 2).tolist()}, from own recording at most {label:.1e}", flush=True)
        kept += [dict(command=command, state=state, key=k, sample=p['sample']) for k, p in zip(keys, packets)]
    b.close(); print('GROUPS', len(groups), 'FAULTS', dict(bad)); pickle.dump(kept, open(Path(__file__).parent / f'groups_{kind}.pkl', 'wb')); print('done after', round(time.time() - began), 's')


if __name__ == '__main__':
    sys.path.insert(0, '/Users/matt/lego-robot-sft-next/src')
    import mitsuba as mi, numpy as np
    mi.set_variant('scalar_rgb')
    from so101 import wrist_renderer as R0
    LIB = R0.PartLibrary()
    with np.load(R0.PROFILES / 'dense_arm_visual_v1.npz', allow_pickle=False) as z: RIG = json.loads(z['meta'].item())
    RIG['camera'] = {k: np.asarray(v, float) if k in ('pos', 'rot') else v for k, v in RIG['camera'].items()}
    main()
