"""CPU snapshot only: inventory recorded scripts and their original checks without regrading or granting admission."""
import argparse,collections,datetime,hashlib,json
from pathlib import Path
import numpy as np
from overnight_pause_index import make_index
from so101.control_model.dense_tape import read,write,sha,starts

def opt(p):return read(p) if p.is_file() else {}
def first(*vs):return next((v for v in vs if v is not None),None)
def ccount(rows,f):return dict(sorted(collections.Counter(f(r) for r in rows).items()))
def hkey(x):return isinstance(x,str) and len(x)==64 and all(t in '0123456789abcdef' for t in x)

class Families:
    def __init__(self):self.p={}
    def root(self,k):
        if k not in self.p:self.p[k]=k
        if k!=self.p[k]:self.p[k]=self.root(self.p[k])
        return self.p[k]
    def group(self,ks):
        ks=[k for k in ks if k is not None]; x=self.root(ks[0]);
        for k in ks[1:]: self.p[self.root(k)]=x

def catalog(s):
    g={}
    for filename in ['handoff_manifest.json','progress.json','confirmed_packet_audit.json']:
        m=opt(s/filename);vals=m.get('rows',m.get('attempts',m.get('attempt_manifests',[])));
        for v in vals if isinstance(vals,list) else []:
            if isinstance(v,dict):
                k=v.get('id',v.get('attempt_id')); 
                if k:
                    old=g.get(k,{})
                    g[k]={**v,**old,'catalog_rows':{**old.get('catalog_rows',{}),filename:v}}
    return g

def get_bool(v):return v if isinstance(v,bool) else None

def candidate(d,m,h):
    verify=opt(d/'episode.verify.json'); beh=opt(d/'behavior.json');su=opt(d/'supplemental_behavior.json');cmd=m['command'];res=m.get('result',{}); res=res if isinstance(res,dict) else {};oc=res or verify.get('command_outcome',{}); raw=first(get_bool(m.get('original_behavior_pass')),get_bool(h.get('original_success')),get_bool(h.get('original_behavior_success')),get_bool(h.get('raw_behavior_pass')),get_bool(h.get('original_behavior_pass')))
    if raw is None:
        if cmd=='place' and isinstance(oc.get('placed'),bool) and isinstance(oc.get('picked'),bool):raw=bool(oc['placed'] and oc['picked'] and not oc.get('aborted'))
        elif cmd in ('grasp','view','push'): raw=get_bool(oc.get('grasp_pass' if cmd=='grasp' else 'pass'))
    behavior=first(get_bool(beh.get('behavior_success')),get_bool(h.get('behavior_confirmed')),get_bool(h.get('behavior_success')),get_bool(m.get('post',{}).get('behavior_success')) if isinstance(m.get('post'),dict) else None);energy=verify.get('energy_whole',{});prefix=first(m.get('prefix_sha256'),oc.get('source_prefix_sha256'),h.get('shared_prefix_sha256'),h.get('prefix_sha256'));rpath=d/'episode.npz';digest=sha(rpath); expected=first(m.get('recording_sha256'),h.get('trajectory_sha256'),h.get('source_recording_sha256'),h.get('recording_sha256'),h.get('sha256'))
    return dict(id=d.name,shard=d.parent.name,packet=str(d),command=cmd,seed=m.get('seed'),source_group=first(m.get('split_group'),h.get('group')),source_split=first(m.get('split'),h.get('original_split'),h.get('split')),recording_sha256=digest,manifest_recording_sha256=expected,hash_verified=(expected==digest),original_success=raw,strict_behavior=behavior,supplemental=su.get('status'),behavior_receipt_present=bool(beh),review_only=h.get('review_only'),source_catalog_rows=h.get('catalog_rows',{}),catalog_status=h.get('status'),prefix_sha256=prefix,prefix_source=first(m.get('secure_grasp_prefix'),m.get('prefix_source'),oc.get('prefix_source'),h.get('shared_prefix_id'),h.get('prefix')),prefix_ticks=first(m.get('prefix_ticks'),oc.get('source_prefix_ticks')),pile_sha256=m.get('pile_sha256'),snapshot_sha256=m.get('snapshot_sha256'),verify_present=bool(verify),verify_bound=verify.get('sha256')==digest if verify else None,bit_exact=verify.get('bit_exact_all'),energy_checks={k:energy.get(k) for k in ('static_ok','system_ok','part_part_ok')},positive_bins=len(verify['flagged_100ms_gt_1uJ']) if 'flagged_100ms_gt_1uJ' in verify else None,source_reasons=first(h.get('reasons'),h.get('reason')),source_status=m.get('status'))

def geometry_check(d,m,r,*,allow_short_unobserved_tail=False):
    raw=d/'episode.npz'; files={f:(d/f).exists() for f in ['public/native_causal.npz','native_causal.npz','frozen_command_source.json','supervision.npz','episode.proprio.npz','episode.applied.npz','pre_action_joints.npz','terminal_measured_state.npz','aligned_controls.npz','causal_history.npz','camera.json','public_command.json']};r['file_evidence']=files; _,pl=make_index(raw,allow_short_unobserved_tail=allow_short_unobserved_tail); valid=None; source=None
    with np.load(raw,allow_pickle=False) as pack:
        obs=np.rint(pack['t']/.002).astype(int);cmd=pack['cmd'];q=pack['q'];tphase=pack['tick_phase'];bodies=pack['bodies'];links=pack['links'];assert len(cmd)==len(tphase)==obs[-1]+pl.get('unobserved_tail_controls',0) and q.shape==(len(obs),6) and bodies.shape[0]==links.shape[0]==len(obs);r['pose_arrays_ok']=bool(np.isfinite(q).all() and np.isfinite(links).all() and np.isfinite(bodies).all());r['frames']=len(obs);r['ticks']=len(cmd)
    if files['public/native_causal.npz'] or files['native_causal.npz']:
        cp=d/('public/native_causal.npz' if files['public/native_causal.npz'] else 'native_causal.npz');
        with np.load(cp,allow_pickle=False) as p:
            if all(k in p for k in ['obs_to_tick','joint_q_rad','previous_applied_joint_setpoints_rad','has_previous_applied','previous_control_index']):
                ix=p['obs_to_tick'];qs=p['joint_q_rad'];pr=p['previous_applied_joint_setpoints_rad'];valid=p['has_previous_applied'].reshape(-1);assert np.array_equal(obs,ix) and np.array_equal(qs[ix],q) and qs.shape==pr.shape==(len(cmd)+1,6) and np.array_equal(p['previous_control_index'],np.arange(len(cmd)+1)-1);source='native_causal'
    if valid is None and files['episode.proprio.npz'] and files['episode.applied.npz']:
        with np.load(d/'episode.proprio.npz',allow_pickle=False) as p,np.load(d/'episode.applied.npz',allow_pickle=False) as a:
            assert np.array_equal(p['obs_to_tick'],obs) and np.array_equal(p['joint_q_rad'][obs],q) and a['applied_joint_setpoints_rad'].shape==cmd.shape and np.array_equal(a['previous_applied_control_index'],np.arange(len(cmd)+1)-1);valid=np.arange(len(cmd)+1)>0;source='combine_verified_proprio_applied'
    if valid is None and files['pre_action_joints.npz'] and files['terminal_measured_state.npz']:
        with np.load(d/'pre_action_joints.npz',allow_pickle=False) as p,np.load(d/'terminal_measured_state.npz',allow_pickle=False) as a:
            qs=np.concatenate([p['q_rad'],a['q_rad'].reshape(1,6)]);assert np.array_equal(p['obs_completed_ticks'],obs) and np.array_equal(qs[obs],q) and p['servo_setpoint_after_ff_rad'].shape==cmd.shape;valid=np.arange(len(cmd)+1)>0;source='combine_verified_preaction_terminal'
    r['causal_source']=source;r['supervision_check']='missing separate receipt (requested cmd exists)';
    if files['supervision.npz']:
        with np.load(d/'supervision.npz',allow_pickle=False) as s:
            assert np.array_equal(s['absolute_joint_targets_rad'],cmd);r['supervision_check']='verified_cmd'
    elif files['aligned_controls.npz']:
        with np.load(d/'aligned_controls.npz',allow_pickle=False) as s:
            if 'action_target_rad' in s and np.array_equal(s['action_target_rad'],cmd):r['supervision_check']='verified_aligned_cmd'
    frozen=opt(d/'frozen_command_source.json');r['frozen_command_present']=bool(frozen);r['frozen_command_matches']=bool(frozen and frozen['command']==r['command'] and frozen['source_tick']==0 and (r['command'] not in ('push','place') or frozen.get('goal_xy') is not None));r['segments']=[];r['potential_starts']=0;r['measured_starts']=None if valid is None else 0;pref= int(r.get('prefix_ticks') or 0);r['starts_beginning_in_known_prefix']=None if valid is None or not pref else 0
    for l,h in pl['segments']:
        if h-l<55:continue
        mask=(obs[l:h]>0) if valid is None else valid[obs[l:h]]; ids=starts([{'prior_valid':bool(x)} for x in mask],4,50);r['potential_starts']+=len(ids)
        if valid is not None:r['measured_starts']+=len(ids)
        if r['starts_beginning_in_known_prefix'] is not None:r['starts_beginning_in_known_prefix']+=sum(int(obs[l+i])<pref for i in ids)
        if ids:r['segments'].append([l,h,len(ids)])

def main():
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);o=a.data/'outputs'; frozen=read(o/'validation-next20-20261218/manifest.json');current=read(o/'entity-live-qualified-20261219-b/collection/collection.json');cur={v['recording_sha256'] for v in current['recordings'].values() if v['segments'][0] in current['train_segments']}; union=Families();frozenkeys=set();
    for e in frozen['entries']:
        keys=['s:'+str(e['seed'])]+['h:'+h for h in (e['recording_sha256'],e.get('prefix_sha256'),e.get('pile_sha256')) if hkey(h)];union.group(keys);frozenkeys.update(keys)
    frozenkeys.update(['s:1720','s:1740']);rows=[];absence=[]; errs=[]
    for shard in [*'BCDEFGHI', 'I/continuous-001']:
        root=o/(('day' if shard[0] in 'HI' else 'overnight')+'-20261218')/shard; cat=catalog(root)
        for path in sorted(root.glob('*/manifest.json')):
            try:
                m=read(path);d=path.parent
                if not (d/'episode.npz').is_file():absence.append(dict(id=d.name,shard=shard,status=m.get('status'),reason='no recorded episode.npz'));continue
                row=candidate(d,m,cat.get(d.name,{}));rows.append(row);keys=['s:'+str(row['seed'])]+['h:'+v for v in (row['recording_sha256'],row['prefix_sha256'],row['pile_sha256'],row['snapshot_sha256']) if hkey(v)];union.group(keys)
                if row['source_split'] in ('validation','held','heldout','test'):frozenkeys.update(keys)
            except Exception as e:errs.append([str(path),repr(e)])
    excluded={union.root(x) for x in frozenkeys};byid={r['id']:r for r in rows}
    for r in rows:
        pref=r['prefix_source']; name=Path(str(pref)).name;name=Path(str(pref)).parent.name if name.endswith('.npz') else name
        if pref and name in byid:union.group(['h:'+r['recording_sha256'],'h:'+byid[name]['recording_sha256']]);r['resolved_prefix_id']=name
    excluded={union.root(x) for x in frozenkeys};records={}
    for r in rows:
        h=r['recording_sha256'];r['holdout_excluded']=union.root('h:'+h) in excluded;r['current']=h in cur;records.setdefault(h,[]).append(r)
    for h,al in records.items():
        r=next((x for x in al if x['original_success'] is True),al[0]);r['aliases']=[v['id'] for v in al if v is not r];r['family']='seed_'+str(r['seed']);r['behavior_confirmed_any']=any(v['strict_behavior'] is True for v in al)
        if r['original_success'] is True and not r['holdout_excluded']:
            try:geometry_check(Path(r['packet']),read(Path(r['packet'])/'manifest.json'),r)
            except Exception as exc:r['conversion_issue']=repr(exc)
        records[h]=r
    values=list(records.values()); raw=[r for r in values if r['original_success'] is True]; non=[r for r in raw if not r['holdout_excluded']];extra=[r for r in non if not r['current']];
    for r in extra:
        if r.get('conversion_issue'):bucket='needs_conversion_diagnosis'
        elif not r.get('hash_verified'):bucket='needs_hash_provenance'
        elif not r.get('measured_starts'):bucket='needs_causal_material_or_no_window'
        elif not r.get('frozen_command_matches'):bucket='needs_frozen_command_binding'
        elif r.get('supervision_check','').startswith('missing'):bucket='needs_action_crosscheck'
        else:bucket='structurally_convertible_not_admitted'
        r['conversion_bucket']=bucket
    summ={'snapshot_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'scope':'manifest.json packets with sibling episode.npz in overnight B–G, day H/I and I/continuous-001; no GPU/physics or source mutations','packet_manifests':len(rows)+len(absence)+len(errs),'recorded_packets':len(rows),'unique_recordings':len(values),'no_recording':len(absence),'scan_errors':errs,'raw_success':len(raw),'raw_negative':sum(r['original_success'] is False for r in values),'raw_unknown':sum(r['original_success'] is None for r in values),'heldout_raw_success':len(raw)-len(non),'nonheld_raw_success':len(non),'nonheld_confirmed':sum(r['behavior_confirmed_any'] for r in non),'current_records':len(cur),'additional_raw_success':len(extra),'additional_by_command':ccount(extra,lambda r:r['command']),'additional_confirmed':sum(r['behavior_confirmed_any'] for r in extra),'additional_by_shard':ccount(extra,lambda r:r['shard']),'additional_unique_families':len({r['seed'] for r in extra}),'additional_buckets':{},'current_window_count':sum(r.get('measured_starts') or 0 for r in non if r['current']),'existing_total_window_assertion':1107,'heldout_intake_sha':sha(o/'validation-next20-20261218/manifest.json')}
    for k in sorted({r['conversion_bucket'] for r in extra}):
        rr=[r for r in extra if r['conversion_bucket']==k];summ['additional_buckets'][k]={'records':len(rr),'measured_window_rows':sum(r.get('measured_starts') is not None for r in rr),'measured_windows':sum(r.get('measured_starts') or 0 for r in rr),'confirmed_records':sum(r['behavior_confirmed_any'] for r in rr),'commands':ccount(rr,lambda r:r['command'])}
    assert summ['current_window_count']==1107 and len(cur)==5;write(a.out/'summary.json',summ);write(a.out/'records.json',values);write(a.out/'packet_aliases.json',rows);write(a.out/'no_recording.json',absence);print(json.dumps(summ,indent=2))
if __name__=='__main__':main()
