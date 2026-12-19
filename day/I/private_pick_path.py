"""Fresh private PLACE pickup only: rescue a radial plan with no swept-clear approach.
Same reserved body, unmodified pile in its local frame; choose the rigid base layout before tick zero.
"""
import json,math
from pathlib import Path
RULE='place.private-pick-part-frame.v1'
ROOT=Path('/mnt/dockyard/lego-robot-data/outputs/day-20261218/I/continuous-001')

def reservation(out,env,root=ROOT):
    p=Path(out); row=p.parent.parent
    if not (p.name=='episode.npz' and p.parent.name=='acquisition' and row.parent==root and env.get('DAY_I_CONTINUOUS')=='1' and env.get('GRASP_ONLY')=='1' and env.get('CMD')=='grasp'):return None
    m=json.loads((row/'manifest.json').read_text()); assert m['status']=='generating' and m['command']==m['collection_intent']=='place' and m['target']==int(env['TARGET']) and m['attempt_id']==row.name
    return row

def search(T,placements,plan):
    tried=[]
    for tag,yaw,off in placements:
        opts,counts=plan(T,yaw,off); tried.append(dict(layout=tag,counts={k:v for k,v in counts.items() if k!='why'}))
        if opts:
            cand=opts[0];assert cand['target']==T
            ee=dict(PILE_YAW_DEG=repr(math.degrees(yaw)),OFFX=repr(float(off[0])),OFFY=repr(float(off[1])))
            if cand.get('tilt_json'):ee['TILT_JSON']=cand['tilt_json']
            else:ee['HEADING_IDX']=str(cand['heading_idx'])
            return ee,dict(selected=tag,candidate=cand,trials=tried)
    return {},dict(selected=None,trials=tried)

def prepare(out,env,P,texts,T,yaw,off):
    row=reservation(out,env)
    if row is None:return
    receipt=dict(policy=RULE,target=T,parent=row.name,original_radial_yaw_deg=math.degrees(yaw))
    if env.get('HEADING_IDX') is not None:
        receipt.update(selected='keep_original_swept_vertical',trials=[])
    else:
        import dense_tilt as dt
        def layouts():
            yield 'original-layout-local-section',yaw,off
            _,placements=dt.offsets(P,texts,T,radii=(.20,.17),azimuths=(0.,25.,-25.))
            for r,az,y,o in placements:yield f'part-frame-r{r}-az{az}',y,o
        patch,detail=search(T,layouts(),dt.plan_one);env.update(patch);receipt.update(detail)
    receipt['applied_env']={k:env.get(k) for k in ('PILE_YAW_DEG','OFFX','OFFY','TILT_JSON','HEADING_IDX')}
    with (row/'acquisition'/'pickup_path.json').open('x') as f:json.dump(receipt,f,indent=2,allow_nan=False)
