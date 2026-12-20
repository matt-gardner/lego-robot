"""Read small published metrics from the original wrist-only entity trainer."""
import json
import time
from pathlib import Path


def _read(path, default):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def live_training(root: Path):
    now = time.time()
    candidates = []
    for path in (*root.glob('original-entity-real-*'), *root.glob('original-entity-rolling-*')):
        if path.is_symlink() or not path.is_dir():
            continue
        status = _read(path/'sync_status.json', {})
        if not status:
            continue
        stamp = status.get('heartbeat') or status.get('observed_at') or 0
        active = status.get('state') == 'running' and 0 <= now-stamp <= 90
        candidates.append((active, stamp, path, status))
    if not candidates:
        return {'run': None}
    active, stamp, run, status = max(candidates, key=lambda x:x[:3])
    log = _read(run/'sft_training.json', {}) or _read(run/'training/sft_training.json', {})
    state = status.get('state','unknown')
    if state == 'running':
        state = log.get('status') or 'running' if active else 'heartbeat stale'
    denominator = log.get('dense_live', {}).get('train_eligible_starts')
    steps = []
    for s in log.get('steps', []):
        sample = s.get('last_live_sample', {})
        seen = s.get('samples_seen')
        steps.append({'step':s.get('step'), 'loss':s.get('loss'), 'row':sample.get('row'),
                      'tick':sample.get('tick'), 'wall_s':s.get('step_seconds'),
                      'data_s':s.get('data_seconds'), 'gradient_l2_preclip':s.get('gradient_norm'),
                      'epochs':seen/denominator if seen is not None and denominator else None,
                      'ready_examples':(s.get('pile_producer') or {}).get('ready_count_on_request'),
                      'batch_quota_misses':s.get('batch_quota_misses'),
                      'samples_seen':seen})
    history = _read(run/'training/validation_history.json', None)
    if history is None:
        history = [v for v in log.get('validation', []) if 'mean_loss' in v and 'set_id' in v]
    return {'run':run.name, 'state':state, 'heartbeat':stamp, 'steps':steps,
            'eligible_windows':denominator, 'validation_history':history,
            'batch_size':log.get('run_config',{}).get('batch_size'),
            'saved_step':_read(run/'checkpoint_receipt.json',{}).get('step')}
