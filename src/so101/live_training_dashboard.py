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
    heartbeat = status.get('heartbeat') or status.get('observed_at')
    state = status.get('state', 'unknown')
    if state == 'running' and (not heartbeat or time.time()-heartbeat > 90):
        state = 'heartbeat stale'
    pilot = _read(root/'native-dense-photo-pilot-20261218-c/evidence/summary.json', {})
    paired = _read(evidence/'paired_evaluation.json', None)
    if paired is None:
        paired = _read(run/'summary.json', {}).get('heldout_paired', [])
    return {'run': run.name, 'state': state, 'heartbeat': heartbeat, 'steps': steps,
            'saved_step': latest.get('step', resume.get('imported_optimizer_steps')),
            'paired': [{k: v.get(k) for k in ('row','phase','before','after')} for v in paired],
            'pilot': pilot.get('heldout_paired_losses', [])}
