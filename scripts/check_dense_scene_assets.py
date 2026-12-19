"""CPU source-closure inspection for all parts of active dense scenes, not just command targets."""
import argparse,json,zipfile,collections
from pathlib import Path
import numpy as np
from so101.control_model.dense_tape import read


def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('lib',type=Path);a=p.parse_args();cat=read(a.run/'collection/collection.json');st=read(a.run/'collection/staging-receipt.json');bad={};cache={}
    with zipfile.ZipFile(a.lib) as z:
        names={n.lower().removeprefix('ldraw/'):n for n in z.namelist()}
        def inspect(name):
            name=name.lower().replace('\\','/');key=next(k for k in ('parts/'+name,'p/'+name,name) if k in names)
            if key not in cache:
                lines=[s.split() for s in z.read(names[key]).decode('utf-8-sig',errors='replace').splitlines()];issues={key} if any('!TEXMAP' in f for f in lines) else set()
                for f in lines:
                    if f[:1]==['1']:issues.update(inspect(' '.join(f[14:])))
                cache[key]=issues
            return cache[key]
        for rid in st['train_ids']+st['held_ids']:
            ep=Path(cat['recordings'][rid]['segments'][0]);raw=Path(read(ep/'episode.json')['dense_recording']);
            with np.load(raw/'episode.npz') as data:parts={json.loads(t)['part_id'] for t in json.loads(data['texts'].item())}
            for name in sorted(parts):
                for k in inspect(name+'.dat'):bad.setdefault(k,[]).append([rid,name])
        print(json.dumps(bad));print('checked',len(cache),'distinct geometry dependencies')
if __name__=='__main__':main()
