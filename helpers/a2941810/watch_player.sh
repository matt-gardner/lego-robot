# Memory of the player with its children while it loads and plays, and the stop rules beside the Gallery: above 11 GB, below 30% free, +500 MB swap. usage: watch_player.sh MINUTES
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; cd $W; . ./env.sh
exec $PY - "$1" <<'E'
import sys, time, pathlib
sys.path.insert(0, '/Users/matt/lego-robot-play/src')
import psutil
from so101.control_model.dense_render_memory import footprint
end, swap, peak, said = time.time() + 60 * float(sys.argv[1]), psutil.swap_memory().used, 0, 0
began = None
while time.time() < end:
    total = 0
    for p in psutil.process_iter(['cmdline']):
        c = ' '.join(p.info['cmdline'] or ())
        if ' rollouts.py play ' in c and 'python' in c.split(' ')[0]:
            for q in (p, *p.children(recursive=True)):
                try: total += footprint(q.pid) / 1e9
                except Exception: pass
    if total and began is None: began = time.time()
    peak = max(peak, total)
    free, grown = psutil.virtual_memory(), (psutil.swap_memory().used - swap) / 1e6
    why = 'above 11 GB' if total > 11 else f'swap +{grown:.0f} MB' if grown >= 500 else None
    if why:
        pathlib.Path('rollouts_off').touch(); print(time.strftime('%T'), 'STOP:', why, f'{total:.1f} GB', flush=True); break
    if began and time.time() - said > (10 if time.time() - began < 120 else 120):
        said = time.time(); print(time.strftime('%T'), f'player {total:.1f} GB, peak {peak:.1f}, available {free.available / 1e9:.0f} GB, swap {grown:+.0f} MB', flush=True)
    time.sleep(.5)
E
