"""Convert verified recorded Rust trajectories into pause-disjoint entity-controller observation rows.
No rendered pixels. Actions are expert commands at observation ticks, in the original BeamSimulation.encode units.
"""
import hashlib
import json
from pathlib import Path
import numpy as np

KIND='dense-wrist-entity-v1'

def read(p): return json.loads(Path(p).read_text())
def write(p,v):
    p=Path(p); t=p.with_suffix('.partial'); t.write_text(json.dumps(v,indent=2,allow_nan=False));t.replace(p)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def encode(rad,limits):
    # Vectorized BeamSimulation.encode: five joints in degrees, jaw as percentage of its physical range.
    x=np.asarray(rad); assert x.shape[-1]==6 and np.isfinite(x).all(); out=np.rad2deg(x).astype('float32');lo,hi=limits[-1];out[...,5]=100*(x[...,5]-lo)/(hi-lo);return out

def starts(rows,history,horizon):
    # No fabricated initial history, straddled cut, terminal action or clipped next-state label.
    return [i for i in range(history-1,len(rows)-horizon) if all(r['prior_valid'] for r in rows[i-history+1:i+1])]

def convert(row,raw,orig,out,group,split,limits,claim,plan,*,target_source='supervision'):
    row=Path(row); rid=claim['id']; digest=sha(row/'episode.npz');assert digest==claim['recording_sha256']==plan['source_sha256']; cmd=claim['command']; frozen=read(row/'frozen_command_source.json');assert frozen['command']==cmd and frozen['source_tick']==0
    with np.load(row/'episode.npz',allow_pickle=False) as pack:
        actions=pack['cmd']; ts=pack['t']; qframe=pack['q'];phase=pack['tick_phase'];text=list(map(json.loads,json.loads(pack['texts'].item())));target=int(pack['target']);assert frozen['target_index']==target and text[target]['part_id']==frozen['target_part'];assert actions.shape==(len(phase),6)
    with np.load(row/'public/native_causal.npz',allow_pickle=False) as pack:
        ix=pack['obs_to_tick'];prior=pack['previous_applied_joint_setpoints_rad'];valid=pack['has_previous_applied'].reshape(-1);np.testing.assert_array_equal(ix,np.rint(ts/.002).astype(int));np.testing.assert_array_equal(pack['previous_control_index'],np.arange(len(actions)+1)-1);assert prior.shape==(len(actions)+1,6) and ix[0]==0 and 0<=plan.get('unobserved_tail_controls',0)<17 and ix[-1]==len(actions)-plan.get('unobserved_tail_controls',0) and np.all(np.diff(ix)>0) and not valid[0] and valid[1:].all()
        if 'joint_q_rad' in pack:
            q=pack['joint_q_rad'];assert q.shape==prior.shape;np.testing.assert_array_equal(q[ix],qframe)
        else:
            assert pack['schema'].item()=='measured-observation-joints-v1';np.testing.assert_array_equal(pack['joint_q_observed_rad'],qframe)
        assert qframe.shape==(len(ix),6) and len(valid)==len(actions)+1
    if (raw/'episode.applied.npz').exists():
        with np.load(raw/'episode.applied.npz',allow_pickle=False) as ap:np.testing.assert_array_equal(prior[1:],ap['applied_joint_setpoints_rad'])
    if split=='train':
        if target_source == 'supervision':
            with np.load(raw/'supervision.npz',allow_pickle=False) as s:np.testing.assert_array_equal(actions,s['absolute_joint_targets_rad'])
        elif target_source == 'aligned_controls':
            with np.load(raw/'aligned_controls.npz',allow_pickle=False) as s:
                np.testing.assert_array_equal(actions,s['action_target_rad'])
                np.testing.assert_array_equal(ix,s['obs_completed_ticks'])
                np.testing.assert_array_equal(qframe,s['obs_joint_positions_rad'])
                np.testing.assert_allclose(s['obs_time_s'],ts,rtol=0,atol=1e-8)
                np.testing.assert_allclose(s['action_start_s'],.002*np.arange(len(actions)),rtol=0,atol=1e-8)
                np.testing.assert_allclose(s['action_end_s'],.002*np.arange(1,len(actions)+1),rtol=0,atol=1e-8)
        elif target_source == 'recorded_requested_cmd':
            # Some original archives have only the recorder's requested-command
            # stream. Never substitute physically applied setpoints as targets.
            if not claim.get('hash_verified') or read(raw/'manifest.json').get('recording_sha256') != digest:
                raise ValueError('recorded command stream not bound to original manifest')
        elif target_source=='h_place_ff_verified':
            # This receipt was produced against the original robot/native hashes without replay.
            audit=row/'h-requested-action-audit.jsonl';assert sha(audit)=='8f9e3eef4915116e5d499d235acbb6adf8d73f21737637564c6a0ef38d28290b'
            proof,=[x for x in map(json.loads,audit.read_text().splitlines()) if x['id']==rid and x['sha256']==digest];assert cmd=='place' and actions.dtype==np.float64 and proof['N']==len(actions)==proof['terminal_tick_without_next_action'] and proof['cmd_bytes_sha256']==hashlib.sha256(actions.tobytes(order='C')).hexdigest() and all(proof[k] is True for k in ('all_ticks_ff_exact','all_previous_applied_exact','prefix_bitwise')) and (raw/'episode.applied.npz').is_file()
        else:
            raise ValueError(f'unknown requested-action source {target_source!r}')
    assert np.all(actions>=limits[:,0]-1e-5) and np.all(actions<=limits[:,1]+1e-5); encoded=encode(actions,limits); states=encode(qframe,limits); past=encode(prior[1:],limits); srcs=[]; roles=['object','destination'] if cmd in ('place','push') else ['object']; last=-1
    for l,h in plan['segments']:
        assert last<l<h<len(ix);last=h
        if h-l<55:continue
        rows=[]
        for f in range(l,h):
            t=int(ix[f]);rows.append({'source_frame':f,'tick':t,'elapsed':float(ts[f]),'phase':str(phase[t]),'command_roles':roles,'state':states[f].tolist(),'action':encoded[t].tolist(),'prior_valid':bool(valid[t]),'previous_applied':past[t-1].tolist() if t else None})
        ids=starts(rows,4,50)
        if not ids:continue
        folder=out/f'{rid}--f{l}-{h}'; ep=folder/'episode';ep.mkdir(parents=True,exist_ok=False)
        (ep/'frames.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in rows)); meta={'task':cmd,'pair_id':f'dense:{rid}:{l}:{h}','scene_seed':claim['seed'],'target':target,'initial':{'seed':claim['seed']},'dense_recording':str(row),'original_packet':str(raw),'recording_id':rid,'recording_sha256':digest,'split':split,'split_group':group,'original_grade':orig,'range_observations':[l,h],'eligible_starts':len(ids),'frames_sha256':sha(ep/'frames.jsonl'),'units':'joint degrees + jaw range percent','temporal_contract':'state and requested target at observation tick; history action is last physically applied native control before that observation; next tracking labels at subsequent recorded wrist observations; source ticks not assumed constant command intervals'};write(ep/'episode.json',meta)
        srcs.append(str(ep.resolve()))
    if not srcs:raise ValueError(f'{rid}: no continuous 4-history/50-action window')
    return srcs
