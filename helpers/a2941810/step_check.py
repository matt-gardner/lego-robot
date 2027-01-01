"""The new training step from end to end on the CPU: real weights (k), real pictures the policy saw, real corrections through the real loader. Only the renderer is replaced, by the saved pictures. Nothing is saved.
usage: step_check.py CORRECTIONS [SHARE]. A set without groups of one state gets one made up from a correction and other target pieces of its pile, only to test the loading."""
import hashlib, json, shutil, sys, time, numpy as np, torch, follow_box as f
from dataclasses import replace
from pathlib import Path
from so101 import corrections as C
from so101.control_model.simulation_dataset import EntityTrajectoryDataset
from so101.trajectory_data import load_trajectory, save_trajectory
SET, SHARE = Path(sys.argv[1]), float(sys.argv[2]) if len(sys.argv) > 2 else .4; T = Path('/tmp/step-check'); shutil.rmtree(T, ignore_errors=True); home = T/'data/corrections/first'; (home/'trajectories').mkdir(parents=True)
for n in ('piles', 'robot', 'catalog', 'engine', '.rust-pile-flat-index.json'): (T/'data'/n).symlink_to(f.D/'data'/n)
old = f.D/'data'; docs = [(p.parent, json.loads(p.read_text())) for p in sorted((SET/'trajectories').glob('pile_*/traj_*/trajectory.json'))]
groups = {}
for p, d in docs: groups.setdefault(((d['correction'].get('same_state') or {}).get('id')), []).append((p, d))
pictures = {x['attempt']: x for x in f.lines()}; has = lambda d: d['correction']['attempt'] in pictures
real = {k: v for k, v in groups.items() if k and len(v) > 1 and all(has(d) for _, d in v)}; single = [(p, d) for p, d in docs if has(d)]
for p, d in (next(iter(real.values()))[:4] if real else []) + single[::max(1, len(single) // 6)][:6]:
    q = home/'trajectories'/d['pile_id']/p.name
    if not q.exists(): shutil.copytree(p, q)
if not real:
    p, d = next((p, d) for p, d in single if d['correction']['decision'] >= 2); t = load_trajectory(p, piles=old/'piles', robots=old/'robot')
    for n, target in enumerate([d['command']['target_index'], *[i for i in range(len(t.parts)) if i != d['command']['target_index']][:2]]):
        name = f'traj_{hashlib.sha256(f"group{n}".encode()).hexdigest()[:20]}'; new = dict(d, trajectory_id=name, recording_id=f'group-{n}', recording_sha256=hashlib.sha256(name.encode()).hexdigest(), command=dict(d['command'], target_index=target), correction=dict(d['correction'], same_state=dict(id='made-up'))); new.pop('motion_sha256'); save_trajectory(home/'trajectories', new, {k: t[k] for k in t})
print('group of one state:', 'from the set' if real else 'made up from one correction, other targets with the same motion')
class SavedPictures:
    """In place of the renderer: the picture the policy saw at that decision, and labels computed from the recorded poses."""
    def __init__(self): self.jobs = {}
    def submit(self, slot, ordinal, request): self.jobs[slot] = ordinal, request
    def poll_ready(self, slot): return slot in self.jobs
    def close(self): pass
    def result(self, slot, ordinal, timeout):
        _, r = self.jobs.pop(slot); t = load_trajectory(Path(r['episode']['dense_recording'])); entry = t.doc['correction']; d = f.attempt(pictures[entry['attempt']])[3]; rgb = np.asarray(d['images'][entry['decision']]); rgb = rgb.reshape(-1, *rgb.shape[-3:])[-1]; rgb = np.ascontiguousarray(rgb.transpose(1, 2, 0) if rgb.shape[0] == 3 else rgb); rgb = rgb if rgb.dtype == np.uint8 else np.rint(rgb * 255).astype(np.uint8)
        assert r['frames'][0] == C.decision_frame(t); mo = dict(body_poses_xyz_wxyz=t['body_poses_xyz_wxyz'], arm_poses_xyz_wxyz=t['arm_poses_xyz_wxyz']); keep = f.cache.get('now'); f.cache['now'] = t, None, mo, None; labels = []
        for tick, frame in zip(r['ticks'], r['frames']):
            box = f.boxes(dict(attempt='now', target=t.command['target_index']), dict(frame=int(frame), ahead=[1, 0], side=[0, 1]), [(0, 0)])[0]
            labels.append(dict(amodal_valid=[1.], amodal_features=[box[:5].tolist()], amodal_sights=[box.tolist()], command_visibility=[1.], command_depth_m=[.2], command_depth_valid=[0.], command_center_valid=[1.], tick=tick, source_frame=frame, command_roles=r['roles']))
        del f.cache['now']; return dict(rgb=rgb, labels=labels, last=dict(recording_sha256=r['episode']['recording_sha256'], sample_index=r['offset'], tick=r['ticks'][0], images=[dict(sha256=hashlib.sha256(rgb.tobytes()).hexdigest())]), accounting={}, telemetry={})
if __name__ == '__main__':
    import box_gradient as g  # Loads the weights and the examples from successful attempts.
    from so101.corrections import CorrectionBatches, Prefetched, open_main, publish_corrections
    main = open_main(old); view, skipped = publish_corrections(home, main); print('corrections:', len(view.report['recordings']), 'left out:', skipped); policy = g.policy.policy; m = policy.model; norm = f.norm
    make = lambda root: EntityTrajectoryDataset(root, 50, 4, g.c.max_entities, normalization=norm, wrist_rgb_provider=object(), current_rgb_only=True, box_sights=True)
    batches = Prefetched(CorrectionBatches(home/'sft', make, seed=1, at_decision=1., pool=SavedPictures()), 6); extra = None
    for _ in range(5):
        extra = batches.next(); print('  a batch of corrections: moments', batches.moments, 'noise shared by', extra['noise_of'].tolist())
        if len(set(extra['noise_of'].tolist())) < 6: break
    batches.close(); same = extra['noise_of'].tolist(); row = next(i for i, s in enumerate(same) if same.count(s) > 1); own = [i for i, s in enumerate(same) if s == same[row]]
    for name in ('images', 'history_state', 'history_action'): assert all(torch.equal(extra[name][own[0]], extra[name][i]) for i in own)
    print('one state, targets', len(own), ': pictures and joints equal to the bit; boxes differ by at least', round(float(min((extra['entity_box'][own[0], 0] - extra['entity_box'][i, 0]).abs().max() for i in own[1:])), 3))
    main_batch = next(iter([b for b in [g.default_collate([dict(s, images=torch.from_numpy(s['images'])) for s in g.samples[:6]])]])); main_batch['images'] = main_batch['images'].float() / 255; m.entity_config = replace(m.entity_config, role_only_tracking=True); m.box_to_base = SHARE
    params = [p for p in policy.parameters() if p.requires_grad]; opt = torch.optim.AdamW(params, lr=4.4e-5, weight_decay=1e-10, foreach=False); began = time.time()
    def losses(which, seed=5):
        torch.manual_seed(seed); return g.supervised_batch_losses(policy, which, m.entity_config, 'cpu', 'blind', False, 1., 1., 1., .1, micro_batch_size=2)[0]
    opt.zero_grad(set_to_none=True); losses(extra)['box_loss'].backward(); print('gradient of the corrections\' box loss alone:', {k: f'{v:.2e}' for k, v in g.norms().items()}, flush=True)
    for step in range(4):
        opt.zero_grad(set_to_none=True); a = losses(main_batch)
        if step < 3: a['loss'].backward()
        b = losses(extra)
        if step < 3: (.2 * b['loss']).backward()
        print(f'after {step} updates | main', {k: round(float(v), 4) for k, v in a.items()}, '| corrections', {k: round(float(v), 4) for k, v in b.items()}, round(time.time() - began), 's', flush=True)
        if step < 3: print('   gradient norm', round(float(torch.nn.utils.clip_grad_norm_(params, 10)), 3), flush=True); opt.step()
    import psutil; print('GB', round(psutil.Process().memory_info().rss / 1e9, 1)); shutil.rmtree(T)
