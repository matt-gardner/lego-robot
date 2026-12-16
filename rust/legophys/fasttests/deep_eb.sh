#!/bin/bash
# export + cold repro (eb43428) + noproj diag + contact_scan for listed cases "seed:snap:body"
cd /mnt/dockyard/lego-robot-data/outputs/physics-fasttests-001/repo/rust/legophys/fasttests
P=${P:-$HOME/.cache/ft/venv-828549ce629eb126/bin/python}
R=${R:-/mnt/dockyard/lego-robot-data/outputs/pile-check80-eb43428-v26}
NP=${NP:-$HOME/.cache/ft/venv-3211084483f66f9c/bin/python}  # 1b53ebb depth-split diag (noproj on 819d0f1 base)
PFX=${PFX:-eb43428}
for c in "$@"; do
  IFS=: read s snap b <<< "$c"
  $P - <<EOF
import json, legophys, os, hashlib, glob
d='$R/$s'; snap='$snap'
f=glob.glob(d+'/failed_attempt_*/world.snapshot')[0] if snap=='end' else d+'/tick12000.snapshot'
w=legophys.World.restore(open(f,'rb').read())
names=[p['name'].split('#')[0] for p in w.body_mass_properties()]
nat=hashlib.sha256(open(legophys._native.__file__,'rb').read()).hexdigest()
bodies=[{'id':i+1,'name':n,'manifest_path':os.path.join(d,'pieces',n+'.json'),'pose_xyz_wxyz':list(p),'vel':list(v)} for i,(n,p,v) in enumerate(zip(names,w.poses(),w.velocities()))]
from frozen import state_static_boxes
json.dump({'schema':'fasttests-pile-state-v1','source':f,'tick':w.tick,'native_sha256':nat,'bodies':bodies,'static_boxes':state_static_boxes(w)},open('states/$PFX'+'_'+snap+'_'+'$s'+'.json','w'))
EOF
  S=states/${PFX}_${snap}_$s.json
  echo "== $s $snap body $b"
  $P pile_move.py $S $b
  LEGOPHYS_DIAG_NO_PROJ=1 $NP pile_move.py $S $b
  $P contact_scan.py $S $b 500 | tail -1 | cut -c1-400
done
