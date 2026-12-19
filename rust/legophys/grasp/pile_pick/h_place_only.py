"""Ordinary H physical selector: PLACE only; private acquisition never earns separate credit."""
import os,re,shutil,time
from datetime import datetime,timezone
import continuous_h as h

from h_campaign_parity import at_parity as parity

def run(block,start,limit):
    c=h.c;desc=h.read(c.OUT/f'block-{block:03d}.json')
    if block<=2:
        src=h.A;digest=h.PIN;a,entries=h.selected_entries()
    else:
        from h_fallback_block import source,PIN_FILE
        pin,src,a,entries=source();digest=pin['accepted_sha256'];assert desc['family_namespace']=='list26' and desc['source_pin_sha256']==c.sha(PIN_FILE) and desc['accepted_file']==str(src) and set(desc['seeds'])<=set(pin['candidate_numeric_families']);assert desc['seeds']==[x['seed'] for x in desc['families']] and all(x['family']==f"list26:seed_{x['seed']:05d}" for x in desc['families'])
    assert 1<=limit<=4 and c.sha(src)==digest==desc['accepted_sha256'] and desc['owner']=='H-continuous';assert c.sha(c.ROB)==c.ID['robot_sha256'] and c.sha(c.ID['wheel'])==c.ID['wheel_sha256'] and c.sha(c.legophys._native.__file__)==c.ID['native_sha256'];os.environ['H_PLACE_ONLY']='1';n=0
    for j,s in enumerate(desc['seeds']):
        if s<start:continue
        if n>=limit or time.time()>=c.cutoff or shutil.disk_usage(c.OUT).free<=45*2**30 or parity():return
        key=f'{block:03d}-{s}'; name='Hprep-place-'+key; row=c.OUT/name;place=c.OUT/('H-placeonly-'+key); skip=c.OUT/('place-only-no-target-'+key+'.json')
        if row.exists() or place.exists() or skip.exists() or any(c.OUT.glob(f'H-c{block:03d}-{s}-*')):continue
        e=entries[s]; p=src.parent/e['pile']; ranks=c.one(0,j,s,p,e,digest,'grasp','dryrun','upright',True)
        if not ranks:
            c.save(skip,dict(seed=s,requested_command='place',preflight='no_eligible_upright_pickup',physics_ticks=0,quota_credit=False));continue
        print('PLACE ATTEMPT',key,'private acquisition; no standalone GRASP',flush=True);c.one(0,j,s,p,e,digest,'grasp',name,compact='upright');m=h.read(row/'manifest.json');n+=1
        if m.get('original_behavior_pass') and h.qualified(row)['physical_hold_check_pass'] and time.time()<c.cutoff and shutil.disk_usage(c.OUT).free>45*2**30 and not parity():
            rc=c.calls(['shard_c_grasp_first.py',row,place],os.environ.copy(),row/'place_continuation.log',2700);print('PLACE SUFFIX',place,rc,flush=True);n+=int((place/'episode.npz').exists())
