"""Ordinary H physical selector: PLACE only; private acquisition never earns separate credit."""
import os,re,shutil,time
from datetime import datetime,timezone
import continuous_h as h

from h_campaign_parity import at_parity as parity

def run(block,start,limit):
    c=h.c; a,entries=h.selected_entries();desc=h.read(c.OUT/f'block-{block:03d}.json'); assert 1<=limit<=4 and c.sha(h.A)==desc['accepted_sha256'] and desc['owner']=='H-continuous';assert c.sha(c.ROB)==c.ID['robot_sha256'] and c.sha(c.ID['wheel'])==c.ID['wheel_sha256'] and c.sha(c.legophys._native.__file__)==c.ID['native_sha256'];os.environ['H_PLACE_ONLY']='1';n=0
    for j,s in enumerate(desc['seeds']):
        if s<start:continue
        if n>=limit or time.time()>=c.cutoff or shutil.disk_usage(c.OUT).free<=45*2**30 or parity():return
        key=f'{block:03d}-{s}'; name='Hprep-place-'+key; row=c.OUT/name;place=c.OUT/('H-placeonly-'+key); skip=c.OUT/('place-only-no-target-'+key+'.json')
        if row.exists() or place.exists() or skip.exists() or any(c.OUT.glob(f'H-c{block:03d}-{s}-*')):continue
        e=entries[s]; p=h.A.parent/e['pile']; ranks=c.one(0,j,s,p,e,h.PIN,'grasp','dryrun','upright',True)
        if not ranks:
            c.save(skip,dict(seed=s,requested_command='place',preflight='no_eligible_upright_pickup',physics_ticks=0,quota_credit=False));continue
        print('PLACE ATTEMPT',key,'private acquisition; no standalone GRASP',flush=True);c.one(0,j,s,p,e,h.PIN,'grasp',name,compact='upright');m=h.read(row/'manifest.json');n+=1
        if m.get('original_behavior_pass') and h.qualified(row)['physical_hold_check_pass'] and time.time()<c.cutoff and shutil.disk_usage(c.OUT).free>45*2**30 and not parity():
            rc=c.calls(['shard_c_grasp_first.py',row,place],os.environ.copy(),row/'place_continuation.log',2700);print('PLACE SUFFIX',place,rc,flush=True);n+=int((place/'episode.npz').exists())
