"""Watches a round: writes its memory every 5 s and stops it above the limit. usage: guard.py OUTPUT-FOLDER LIMIT-GB LOG

Stops when trainer and render processes together stay above the limit for 15 s, or at 3 GB above it at once: first the trainer's own STOP file, which saves, after 90 s by force."""
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, __import__('os').environ['CHECKOUTS'] + '/lego-robot-turned/src')
import psutil

from so101.control_model.dense_render_memory import footprint

out, limit, log = Path(sys.argv[1]), float(sys.argv[2]), Path(sys.argv[3])
trainer, high, peak, stopped = None, 0, 0., None
swap_start, swapped = psutil.swap_memory().used, False
while True:
    if not swapped and psutil.swap_memory().used - swap_start >= 500e6:  # Above 32 GB is only agreed while swap stays flat (coordinator, Dec 25, 20:45).
        swapped = True
        print(time.strftime('%T'), 'swap grew by 500 MB: the limit is 32 GB from now on', flush=True)
    override = Path(__file__).parent / 'guard_limit'  # A limit agreed while the round runs.
    limit = float(override.read_text()) if override.exists() else float(sys.argv[2])
    limit = min(limit, 32.) if swapped else limit
    if trainer is None:
        found = [p for p in psutil.process_iter(['cmdline']) if '-m so101.train_entity_sim' in ' '.join(p.info['cmdline'] or ()) and str(out) in ' '.join(p.info['cmdline'] or ()) and 'python' in (p.info['cmdline'] or [''])[0]]
        trainer = min(found, key=lambda p: p.create_time()) if found else None
        time.sleep(1)
        continue
    if not trainer.is_running() or trainer.status() == psutil.STATUS_ZOMBIE:
        print(time.strftime('%T'), f'the round ended; peak {peak:.1f} GB', flush=True)
        break
    sizes = []
    for p in (trainer, *trainer.children(recursive=True)):
        try:
            sizes.append(footprint(p.pid) / 1e9)
        except Exception:
            pass
    total, peak = sum(sizes), max(peak, sum(sizes))
    with log.open('a') as file:
        file.write(json.dumps(dict(t=round(time.time(), 1), total=round(total, 2), each=[round(x, 2) for x in sizes], available=round(psutil.virtual_memory().available / 1e9, 1), swap=round(psutil.swap_memory().used / 1e9, 2))) + '\n')
    high = high + 1 if total > limit else 0
    if (high >= 3 or total > limit + 3) and stopped is None:
        stopped = time.time()
        (out / 'training' / 'STOP').write_text('memory\n')
        print(time.strftime('%T'), f'ABOVE THE LIMIT: {total:.1f} GB {[round(x, 1) for x in sizes]}; asked the round to save and stop', flush=True)
    if stopped and time.time() - stopped > 90:
        print(time.strftime('%T'), 'still running after 90 s: ended by force', flush=True)
        for p in (*trainer.children(recursive=True), trainer):
            p.kill()
        break
    time.sleep(5)
