"""Pictures for places: is what the policy saw in a rollout what the training loader renders for the same moment? Failed and successful late places are saved
as if they were corrections, rendered by the real loader and compared. One render process, about 4 GB. Scratch in /tmp."""
import json, os, shutil, sys, time
from pathlib import Path
import numpy as np
sys.path[:0] = ['/Users/matt/lego-robot-sft-next/src']
from so101.control_model.modeling_entity_smolvla import EntityModelConfig
from so101.control_model.simulation_dataset import EntityTrajectoryDataset
from so101.corrections import CorrectionBatches, input_difference, open_main, publish_corrections
from so101.trajectory_data import load_trajectory, save_trajectory


def main():
    D, P, T, began = Path(os.environ['LEGO_ROOT']), Path('/Users/matt/data/dockyard/lego-planner-takeover'), Path('/tmp/picture-check'), time.time()
    shutil.rmtree(T, ignore_errors=True); T.mkdir()
    for name in ('piles', 'robot', 'catalog', 'engine', '.rust-pile-flat-index.json'):
        if (D / 'data' / name).exists(): (T / name).symlink_to(D / 'data' / name)
    want = {'attempts-2': ['p006a', 'p038a', 'p086a', 'p094a', 'p062a', 'p046a'], 'attempts-3': ['p972a', 'p954a', 'p979a', 'p922a']}; made = {}
    for d, names in want.items():
        lines = {(r := json.loads(l))['attempt']: r for l in open(P / d / 'attempts.jsonl')}
        for a in names:
            l = lines[a]; t = load_trajectory(D / 'data/trajectories' / l['trajectory']); m = np.load(P / d / 'motion' / f'{a}.npz'); channels = {k: m[k] for k in m.files if k != 'info'}; seen = np.load(P / d / 'decisions' / f'{a}.npz')
            for n in sorted({0, l['decisions'] // 3, l['decisions'] * 2 // 3}):
                tick = int(round(seen['time_s'][n] / .002)); rid = f'{a}-{n}'
                if len(channels['time_s']) - np.searchsorted(channels['time_s'], seen['time_s'][n] - 1e-6) < 54: continue
                save_trajectory(T / 'trajectories', dict({k: v for k, v in t.doc.items() if k != 'motion_sha256'}, trajectory_id=f'traj_{rid}', recording_id=rid, recording_sha256=rid.encode().hex().ljust(64, '0'), success=True, sft_exclusion=None,
                                correction=dict(attempt=a, decision=n, decision_tick=tick, kind='test', weights='w', state_repeats=True)), channels); made[rid] = n, seen
    view, skipped = publish_corrections(T, open_main(D / 'data')); print(len(made), 'made,', len(view.report['recordings']), 'usable; left out', skipped, flush=True)
    if '--render' not in sys.argv: return
    K = D / 'outputs/grasp-rl-1/training/weights-25'; config = EntityModelConfig(**json.loads((K / 'entity_config.json').read_text())); norm = json.loads((K / 'metadata.json').read_text())['normalization']
    make = lambda root: EntityTrajectoryDataset(root, 50, config.history_steps, config.max_entities, normalization=norm, wrist_rgb_provider=object(), current_rgb_only=True, box_sights=config.box_sights)
    b = CorrectionBatches(T / 'sft', make, at_decision=1., renderer={'samples': 256}); keys, who, worst = [], [], {}
    for key, (_, _, segment, _, _) in b.snapshot.data.items():
        rid = b.snapshot.segments[segment][0]['recording_id']
        if int(key.rsplit(':', 1)[1]) == b.snapshot.view.report['corrections'][rid]['decision_frame']: keys.append(key); who.append(rid)
    for rid, packet in zip(who, b.packets(keys), strict=True):
        n, seen = made[rid]; sample = dict(packet['sample']); seen = {k: seen[k] for k in seen.files}
        # Goal and piece come in random order: put them as the policy had them.
        now, then = np.asarray(sample['entity_box']), seen['entity_box'][n]; turn = [0, 1] if np.abs(now[0] - then[0]).max() <= np.abs(now[1] - then[0]).max() else [1, 0]
        for k in ('entity_box', 'entity_visibility'): v = np.array(sample[k]); v[:2] = v[turn]; sample[k] = v
        found = input_difference(sample, seen, n); print(rid, {k: round(v, 7) for k, v in found.items()}, flush=True)
        for k, v in found.items(): worst[k] = max(worst.get(k, 0), v)
    b.close(); print('WORST of', len(keys), worst, round(time.time() - began), 's'); shutil.rmtree(T)


if __name__ == '__main__': main()
