"""Does the loader rebuild what the policy saw? Successful attempts are saved as if they were corrections from several of their decisions, rendered by the real loader and compared. About 4 GB for one render process, a minute of GPU. Scratch in /tmp."""
import json, os, shutil, sys, time
from pathlib import Path
import numpy as np
from so101.control_model.modeling_entity_smolvla import EntityModelConfig
from so101.control_model.simulation_dataset import EntityTrajectoryDataset
from so101.corrections import CorrectionBatches, input_difference, open_main, publish_corrections
from so101.trajectory_data import load_trajectory, save_trajectory

def main():
    D = Path(os.environ['LEGO_ROOT']); R = D/'data/collection-logs/episode-tests/rl-6-attempts/report'; T = Path('/tmp/input-check'); shutil.rmtree(T, ignore_errors=True); T.mkdir(); began = time.time()
    for name in ('piles', 'robot', 'catalog', '.rust-pile-flat-index.json'): (T/name).symlink_to(D/'data'/name)  # Scratch only.
    lines = [json.loads(l) for l in (R/'attempts.jsonl').read_text().splitlines()]; good = [l for l in lines if l['success']]
    some = [next(l for l in good if l['kind'] == kind) for kind in ('whole', 'late', 'late beside')] + [l for l in good if l['kind'] == 'whole'][1:2]; made = {}
    for l in some:
        t = load_trajectory(D/'data/trajectories'/l['trajectory']); m = np.load(R/'motion'/f"{l['attempt']}.npz"); channels = {k: m[k] for k in m.files if k != 'info'}; seen = np.load(R/'decisions'/f"{l['attempt']}.npz")
        for n in range(0, l['decisions'], 3):
            tick = int(round(seen['time_s'][n] / .002)); rid = f"{l['attempt']}-{n}"
            if len(channels['time_s']) - np.searchsorted(channels['time_s'], seen['time_s'][n] - 1e-6) < 54: break
            save_trajectory(T/'trajectories', dict(t.doc, trajectory_id=f'traj_{rid}', recording_id=rid, recording_sha256=rid.encode().hex().ljust(64, '0'), success=True, sft_exclusion=None,
                            correction=dict(attempt=l['attempt'], decision=n, decision_tick=tick, kind='test', weights='w', state_repeats=True)), channels); made[rid] = l['attempt'], n, seen
    view, skipped = publish_corrections(T, open_main(D/'data')); print(len(made), 'made,', len(view.report['recordings']), 'usable; left out', skipped, round(time.time() - began), 's', flush=True)
    K = D/'outputs/grasp-rl-1/training/weights-25'; config = EntityModelConfig(**json.loads((K/'entity_config.json').read_text())); norm = json.loads((K/'metadata.json').read_text())['normalization']
    make = lambda root: EntityTrajectoryDataset(root, 50, config.history_steps, config.max_entities, normalization=norm, wrist_rgb_provider=object(), current_rgb_only=True, box_sights=config.box_sights)
    b = CorrectionBatches(T/'sft', make, at_decision=1., renderer={'samples': 256}); b.pool.watch.reserve = 0
    keys, who = [], []
    for key, (_, _, segment, _, _) in b.snapshot.data.items():
        rid = b.snapshot.segments[segment][0]['recording_id']
        if int(key.rsplit(':', 1)[1]) == b.snapshot.view.report['corrections'][rid]['decision_frame']: keys.append(key); who.append(rid)
    worst = {}
    for rid, packet in zip(who, b.packets(keys), strict=True):
        attempt, n, seen = made[rid]; found = input_difference(packet['sample'], seen, n); print(rid, {k: round(v, 7) for k, v in found.items()}, flush=True)
        # The first targets are the plan the policy itself sent then, as far as it was carried out.
        a, plan = packet['sample']['actions'].numpy(), None
        for k, v in found.items(): worst[k] = max(worst.get(k, 0), v)
    b.close(); print('WORST of', len(keys), worst, round(time.time() - began), 's'); shutil.rmtree(T)

if __name__ == '__main__': main()
