"""Read small published metrics only, never model weights or image tensors."""
import json
import time
from pathlib import Path


def _read(path, default):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def live_training(root: Path):
    runs = [p for p in root.glob('native-multi-photo-*') if p.is_dir() and not p.is_symlink() and (p/'sync_status.json').is_file()]
    if not runs:
        return {'run': None}
    run = max(runs, key=lambda p: (p/'sync_status.json').stat().st_mtime_ns)
    status = _read(run/'sync_status.json', {})
    log = _read(run/'live_input_training.json', {})
    evidence = run/'evidence'
    latest = _read(evidence/'latest.json', {})
    resume = log.get('resume') or _read(evidence/'resume.json', {})
    steps = [{k: s.get(k) for k in ('step', 'loss', 'phase', 'row', 'wall_s', 'gradient_l2_preclip', 'action_head_max_delta')} | {'wrist_s': s.get('stages', {}).get('wrist_trace_s')} for s in log.get('steps', [])]
    denominator = _read(evidence/'sampler_denominator.json', {}).get('n_distinct_train_row_ticks')
    seen = set()
    if isinstance(denominator, int) and denominator > 0:
        for i, (raw, step) in enumerate(zip(log.get('steps', []), steps), 1):
            seen.add((raw.get('row'), raw.get('tick')))
            step.update(epochs=i/denominator, unique_windows=len(seen))
    history = _read(evidence/'validation_history.json', [])
    if not history:
        history = [{'step':v['step'], 'mean_loss':v['mean_current'], 'set_id':'three-recording paired protocol',
                    'n_trajectories':len({p['row'] for p in v['pairs']}), 'n_poses':len(v['pairs'])}
                   for v in _read(evidence/'validation_curve.json', []) if v.get('pairs') and 'mean_current' in v]
    heartbeat = status.get('heartbeat') or status.get('observed_at')
    state = status.get('state', 'unknown')
    if state == 'running' and (not heartbeat or time.time()-heartbeat > 90):
        state = 'heartbeat stale'
    pilot = _read(root/'native-dense-photo-pilot-20261218-c/evidence/summary.json', {})
    paired = _read(evidence/'paired_evaluation.json', None)
    if paired is None:
        paired = _read(run/'summary.json', {}).get('heldout_paired', [])
    return {'run': run.name, 'state': state, 'heartbeat': heartbeat, 'steps': steps,
            'eligible_windows': denominator, 'validation_history': history,
            'saved_step': latest.get('step', resume.get('imported_optimizer_steps')),
            'paired': [{k: v.get(k) for k in ('row','phase','before','after')} for v in paired],
            'pilot': pilot.get('heldout_paired_losses', [])}
