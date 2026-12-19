"""Publish canonical held-out history as ordinary JSON at monitor root; do not edit the live trainer's log."""
import argparse,json,os,time
from pathlib import Path
from so101.cloud_checkpoint import atomic_json


def publish(run):
    training=run/'training'
    if training.is_symlink() and Path(os.readlink(training)).is_absolute():
        target=training.resolve(strict=True)
        if target.parent.parent!=run.parent.resolve() or target.name!='training':raise ValueError('Unexpected recovery alias target')
        tmp=run/'.relative-training-link';tmp.symlink_to(os.path.relpath(target,run),target_is_directory=True);tmp.replace(training)
    hist=json.loads((training/'validation_history.json').read_text());panel=json.loads((training/'validation_set.json').read_text());steps=[v['step'] for v in hist]
    if not steps or steps!=sorted(set(steps)) or any(v['set_id']!=panel['id'] or v['n_trajectories']!=len(panel['members']) for v in hist):raise ValueError('Unmatched or unordered validation history')
    for name,value in [('validation_set.json',panel),('validation_history.json',hist)]:
        dest=run/name
        if not dest.exists() or json.loads(dest.read_text())!=value:atomic_json(dest,value)
    return steps

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('--watch',action='store_true');a=p.parse_args(); prev=None
    while True:
        steps=publish(a.run)
        if steps!=prev:print('published held-out steps',steps,flush=True);prev=steps
        if not a.watch or json.loads((a.run/'sync_status.json').read_text())['state']!='running':break
        time.sleep(10)
