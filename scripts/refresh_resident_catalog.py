"""CPU-only rolling tape publisher. A single atomic CURRENT pins an immutable snapshot.

Usage: PYTHONPATH=src python scripts/refresh_resident_catalog.py OUTPUTS DEST
Both paths must be absolute. Set --published-root/--published-outputs when staging
on a different machine. No collector, signed-v3 input, or training state is edited.
"""
import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import numpy as np
from inventory_scripted_recordings import candidate, catalog, opt, Families, hkey
from overnight_pause_index import make_index
from so101.control_model.dense_tape import read, write, sha, starts, convert

BASE = 'entity-campaign-sources-20261219-b'
SCHEMA = 'rolling-recorded-v1'
SHARDS = ['overnight-20261218/'+s for s in 'BCDEFG'] + ['day-20261218/'+s for s in ('H','I','H-continuous-001','I/continuous-001')]
FILES = ('manifest.json','episode.npz','supervision.npz','aligned_controls.npz','native_causal.npz','public/native_causal.npz','episode.proprio.npz','episode.applied.npz','pre_action_joints.npz','terminal_measured_state.npz','public_command.json','frozen_command_source.json','ordinary_place_command.json')

def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def require(v, why):
    if not v:raise ValueError(why)

def xy(v):return np.array(v.split(',') if isinstance(v,str) else v,dtype=float).reshape(-1)[:2]

def make_tape(raw, m, r, work, final, outputs, published, limits):
    row=work/'packet';(row/'public').mkdir(parents=True)
    def link(dst, src):dst.symlink_to(src)
    link(row/'episode.npz',raw/'episode.npz')
    bind=opt(raw/'frozen_command_source.json'); task=r['command'];env=m.get('env',{})
    if not bind:
        public=opt(raw/'public_command.json')
        target=int(env['TARGET']);part=m.get('part',m.get('target_part'));require(target==int(m.get('target',m.get('target_index'))) and bool(part) and env.get('CMD')==task,'manifest target/command != generation arguments')
        if 'phrase' in public:
            require(public['phrase']==task and public.get('source_timestamp')==0 and public.get('command_id')==r['id'],'public command identity/time mismatch');source='original-public-tick-zero'
        elif public.get('schema')=='frozen-public-pixel-command-v1':
            require(public['command']==task and public['source_tick']==0 and public['target_description']==part and sha(raw/'public_source.png')==public['source_rgb_sha256'],'frozen public image/description mismatch');source='original-frozen-public-pixel'
        elif not public and (m.get('started') or m.get('started_utc')):
            source='recorded-generation-arguments (simulated command; no original public box asserted)'
        else:raise ValueError('missing original tick-zero command/time/identity')
        bind=dict(command=task,target_index=target,target_part=part,source_tick=0,binding_evidence=source,goal_xy=env.get('GOAL',m.get('declared_goal_xy_m')))
        if task=='place' and bind['goal_xy'] is None:
            evidence=opt(raw/'frozen_goal_check.json');ground=opt(raw/'source_grounding_original.json')
            if evidence.get('unchanged_goal') is True and ground.get('source_completed_ticks')==0 and ground.get('original') is True:
                bind['goal_xy']=evidence['declared_xy_m']
        if task=='push' and bind['goal_xy'] is None:
            angle=np.deg2rad(float(env['DIR_DEG']));delta=float(env['DIST_MM'])/1000*np.array([np.cos(angle),np.sin(angle)])
            with np.load(raw/'episode.npz') as z:
                nominal=np.array([float(env['R_TARGET']),0])+delta;actual=z['bodies'][0,target,:2]+delta;recorded=xy(z['goal']);bind['goal_xy']=(nominal if np.allclose(nominal,recorded,rtol=0,atol=1e-7) else actual).tolist()
            # Some collectors use the pre-action projected target center rather
            # than its body origin. Accept only with original driver goal and
            # initial public destination; never derive a goal from final pose.
            if not np.allclose(bind['goal_xy'],recorded,rtol=0,atol=1e-7) and public.get('source_timestamp')==0 and any(e.get('role')=='destination' for e in public.get('entities',[])):
                result=m.get('result',{});start=result.get('target_xy_m');driver=result.get('env',{}).get('GOAL');
                if start is not None and driver is not None and np.allclose(xy(start)+delta,xy(driver),rtol=0,atol=1e-7):bind['goal_xy']=xy(driver).tolist()
    require(bind['command']==task and bind['source_tick']==0,'command/time mismatch')
    if task in ('place','push'):
        require(bind.get('goal_xy') is not None, 'no predeclared destination')
        with np.load(raw/'episode.npz') as z:np.testing.assert_allclose(xy(bind['goal_xy']),xy(z['goal']),rtol=0,atol=1e-7)
    write(row/'frozen_command_source.json',bind)
    native=row/'public/native_causal.npz'
    src=next((raw/n for n in ('native_causal.npz','public/native_causal.npz') if (raw/n).is_file()),None)
    if src:link(native,src)
    else:
        if (raw/'episode.proprio.npz').is_file() and (raw/'episode.applied.npz').is_file():
            with np.load(raw/'episode.proprio.npz') as p,np.load(raw/'episode.applied.npz') as a:
                q=p['joint_q_rad'];ix=p['obs_to_tick'];ap=a['applied_joint_setpoints_rad'];np.testing.assert_array_equal(p['previous_control_index'],np.arange(len(q))-1);np.testing.assert_array_equal(a['previous_applied_control_index'],np.arange(len(q))-1)
        elif (raw/'pre_action_joints.npz').is_file() and (raw/'terminal_measured_state.npz').is_file():
            with np.load(raw/'pre_action_joints.npz') as p,np.load(raw/'terminal_measured_state.npz') as a:
                q=np.concatenate([p['q_rad'],a['q_rad'].reshape(1,6)]);ap=p['servo_setpoint_after_ff_rad'];ix=p['obs_completed_ticks'];require(int(a['completed_tick'])==len(ap),'terminal causal tick mismatch');np.testing.assert_allclose(p['pre_time_s'],.002*np.arange(len(ap)),atol=1e-8,rtol=0)
        elif (raw/'episode.applied.npz').is_file():
            # Sources with *measured* joints only at camera ticks do not have
            # a native-rate q trajectory. Do not fill the missing rows with zeros,
            # interpolation, targets, or a later simulation.
            with np.load(raw/'episode.npz') as z,np.load(raw/'episode.applied.npz') as a:
                observed=z['q'];ix=np.rint(z['t']/.002).astype(int);ap=a['applied_joint_setpoints_rad'];require(ap.shape==z['cmd'].shape,'native applied count mismatch');np.testing.assert_array_equal(a['previous_applied_control_index'],np.arange(len(ap)+1)-1);q=None
        else:raise ValueError('missing measured pre-action joints / previous physically applied controls')
        prior=np.zeros((len(ap)+1,6),dtype=ap.dtype);prior[1:]=ap;prev=np.arange(len(prior))-1
        measured=dict(joint_q_rad=q) if q is not None else dict(schema='measured-observation-joints-v1',joint_q_observed_rad=observed)
        np.savez_compressed(native,obs_to_tick=ix,**measured,previous_control_index=prev,has_previous_applied=prev>=0,previous_applied_joint_setpoints_rad=prior)
    _,plan=make_index(raw/'episode.npz',allow_short_unobserved_tail=True)
    if task=='place' and r.get('prefix_ticks'):
        with np.load(native) as n:cut=int(np.searchsorted(n['obs_to_tick'],int(r['prefix_ticks'])))
        plan['segments']=[[max(lo,cut-3),hi] for lo,hi in plan['segments'] if hi-max(lo,cut-3)>=55]
    source=next((s for f,s in [('supervision.npz','supervision'),('aligned_controls.npz','aligned_controls')] if (raw/f).exists()),'recorded_requested_cmd')
    grade=dict(original_success=r['original_success'],energy=r['energy_checks'],action_source=source)
    seg=convert(row,raw,grade,work/'tapes','seed_'+str(r['seed']),'train',limits,r,plan,target_source=source)
    result=[]
    for value in seg:
        p=Path(value);md=read(p/'episode.json');md.update(dense_recording=str(final/'packet'),original_packet=str(published/raw.relative_to(outputs)));write(p/'episode.json',md);rows=list(map(json.loads,(p/'frames.jsonl').read_text().splitlines()));result.append(dict(path=str(final/p.relative_to(work)),offsets=starts(rows,4,50),frames_sha256=md['frames_sha256']))
    # Store relative links to original collector files, valid after relocation when
    # staged destination is a sibling of their roots in the published namespace.
    import os
    for p in (row/'episode.npz',native):
        if p.is_symlink():
            target=p.readlink();p.unlink();p.symlink_to(os.path.relpath(published/target.relative_to(outputs),final/p.parent.relative_to(work)))
    return dict(segments=result,grade=grade)

def unconfirmed_disposition(r):
    pending=r['original_success'] is True and r['surface_task_outcome'] is not False and any(x in ('awaiting_exact_replay_energy','pending_or_failed_physical_proof') for x in (r['source_grade_reasons'] or ()))
    if pending:return dict(status='pending_verification',role='pending_verification',expert_target=False)
    return dict(status='negative_or_unconfirmed_not_an_expert_target',role='observed_negative' if r['surface_task_outcome'] is False or r['original_success'] is False else 'unconfirmed_recording',expert_target=False)


def refresh(d,dest,published,pubout,*,native_ordinary_only=False):
    if not __debug__:raise RuntimeError('adapter validation requires assertions')
    base=d/BASE;origin=read(base/'collection/collection.json');cat=dict(origin);cat['recordings']=dict(origin['recordings']);cat['train_segments']=list(origin['train_segments']);cat['simulated_amodal_segments']=dict(origin['simulated_amodal_segments']);held=set(origin['validation_segments']);previous=None
    if (dest/'CURRENT.json').exists():
        pointer=read(dest/'CURRENT.json');pr=dest/'revisions'/pointer['revision'];require(sha(pr/'receipt.json')==pointer['receipt'],'previous receipt changed');pp=read(pr/'receipt.json');require(sha(pr/'collection.json')==pp['files']['collection.json'],'previous collection changed');previous=read(pr/'collection.json')
    baseline={v['recording_sha256']:k for k,v in cat['recordings'].items() if not set(v['segments'])<=held};old={r['recording_sha256']:r for r in read(base/'sources.json')};rows=[];fam=Families();deny={'s:1720','s:1740'};frozen=read(d/'validation-next20-20261218/manifest.json');deny.update('s:'+str(s) for s in frozen['excluded_from_training_seeds']);ledgers={}
    for e in frozen['entries']:deny.update(['s:'+str(e['seed'])]+['h:'+v for k in ('recording_sha256','pile_sha256','prefix_sha256') if hkey(v:=e.get(k))]);
    roots=set(SHARDS)
    # Detect J and future lanes/continuations as soon as their first manifest
    # or progress ledger arrives; an empty commissioned root is visible too.
    for campaign in sorted(d.glob('day-*'))+sorted(d.glob('overnight-*')):
        if campaign.is_dir():
            for path in campaign.iterdir():
                if path.is_dir() and (len(path.name)==1 and path.name.isupper() or (path/'progress.json').is_file()):
                    roots.add(str(path.relative_to(d)))
                    roots.update(str(x.relative_to(d)) for x in path.glob('continuous-*') if x.is_dir())
    for shard in sorted(roots):
        root=d/shard;ledger=catalog(root);ledgers[shard]=sha(root/'progress.json') if (root/'progress.json').is_file() else None
        for f in sorted(root.glob('*/manifest.json')):
            m=read(f);p=f.parent;g=ledger.get(p.name,{});r=dict(id=p.name,path=str(p.relative_to(d)),command=m.get('command'),seed=m.get('seed'),source_manifest=sha(f));rows.append(r)
            if not (p/'episode.npz').is_file():
                r.update(status='no_recording',reason=m.get('status'))
                if m.get('status') in ('place_acquisition_miss','held_no_landing') and m.get('acquisition_manifest')=='acquisition/manifest.json':
                    child=p/'acquisition';mf=child/'manifest.json';packet=child/'episode.npz'
                    if mf.is_file() and packet.is_file():
                        cm=read(mf);result=cm.get('result',{});h=sha(packet)
                        linked=cm.get('private_acquisition_for')==p.name and cm.get('seed')==m['seed'] and cm.get('recording_sha256')==h
                        hold=child/'terminal_hold_geometry_v2.json'
                        if linked and m['status']=='held_no_landing' and result.get('picked') is True and hold.is_file() and read(hold).get('passes') is True and read(hold).get('conclusive_off_support') is True:
                            rows.append(dict(id=p.name+'/acquisition',path=str(child.relative_to(d)),parent_id=p.name,recording_kind='private_acquisition',role='measured_private_hold',status='held_no_landing_private_prefix',recording_sha256=h,source_manifest=sha(mf),parent_manifest=r['source_manifest'],hold_evidence_sha256=sha(hold),seed=m['seed'],source_split=cm.get('split'),source_split_group=cm.get('split_group'),source_admission=cm.get('training_admission'),command=None,picked=True,lift_mm=result.get('lift_mm'),expert_target=False,standalone=False))
                        if linked and m['status']=='place_acquisition_miss' and result.get('picked') is False:
                            rows.append(dict(id=p.name+'/acquisition',path=str(child.relative_to(d)),parent_id=p.name,recording_kind='private_acquisition',role='observed_negative',status='measured_negative_private_pickup',recording_sha256=h,source_manifest=sha(mf),parent_manifest=r['source_manifest'],seed=m['seed'],source_split=cm.get('split'),source_split_group=cm.get('split_group'),family_key=f"list26:seed_{m['seed']:05d}" if str(cm.get('split_group','')).startswith('list26:seed_') else cm.get('split_group'),source_command=cm.get('command'),command=None,picked=False,lift_mm=result.get('lift_mm'),expert_target=False,standalone=False))
                continue
            v=candidate(p,m,g);h=v['recording_sha256'];prior=old.get(h,{});signed=opt(p/'signed_rest_behavior.json');surface=opt(p/'surface_task_outcome.json');known=prior.get('behavior_confirmed_any') is True or v['strict_behavior'] is True or any(x.get('behavior_success') is True or x.get('behavior_confirmed') is True for x in g.get('catalog_rows',{}).values()) or signed.get('source_sha256')==h and signed.get('behavior_success') is True or surface.get('recording_sha256')==h and surface.get('task_outcome') is True
            r.update(recording_kind=('paired_variant' if m.get('paired_reference_manifest') else 'private_prefix' if m.get('standalone') is False else 'ordinary'),paired_reference_manifest=m.get('paired_reference_manifest'),source_status=m.get('status'),source_grade_reasons=v['source_reasons'],source_behavior=v['strict_behavior'],surface_task_outcome=surface.get('task_outcome'),recording_sha256=h,hash_verified=v['hash_verified'],pile_sha256=v['pile_sha256'],snapshot_sha256=v['snapshot_sha256'],prefix_sha256=v['prefix_sha256'],prefix_ticks=v['prefix_ticks'],source_split=v['source_split'],source_admission=m.get('training_admission'),confirmed=bool(known),original_success=v['original_success'],energy_checks=v['energy_checks'],review_only=v['review_only']);keys=['s:'+str(r['seed'])]+['h:'+r[k] for k in ('recording_sha256','pile_sha256','snapshot_sha256','prefix_sha256') if hkey(r[k])];fam.group(keys)
            if v['source_split'] in ('held','validation','heldout','test') or prior.get('holdout_excluded'):deny.update(keys)
    denied={fam.root(x) for x in deny};known=dict(baseline);added={};limits=np.array([j['range'] for j in read(d/'dense-pick/scan/robot-6d84c235.json')['joints']]);obj=(dest/'objects').resolve();obj.mkdir(exist_ok=True)
    prior_sources={}
    if previous:
        require(sha(pr/'sources.json')==pp['files']['sources.json'],'previous inventory changed')
        prior_sources={v['recording_sha256']:v for v in read(pr/'sources.json') if v.get('status')=='included' and v.get('object')}
    adapter_version=digest([sha(Path(__file__)),sha(Path(__file__).parent/'overnight_pause_index.py'),sha(Path(__file__).parents[1]/'src/so101/control_model/dense_tape.py')])
    for r in rows:
        if 'status' in r:continue
        h=r['recording_sha256'];rid=r['id'];p=d/r['path'];held_family=fam.root('h:'+h) in denied
        if h in known:
            require(not held_family,'baseline/added recording now aliases held data: '+rid);r.update(status='included' if known[h]==rid else 'alias',canonical_id=known[h]);continue
        if held_family:r.update(status='independent_evaluation_family');continue
        if r['recording_kind']=='private_prefix':r.update(status='private_prefix_not_standalone');continue
        if not r['confirmed']:
            r.update(unconfirmed_disposition(r));continue
        if r['source_admission'] is False:r.update(status='explicit_source_withholding');continue
        try:
            require(r['hash_verified'],'original recording digest unavailable/mismatch');require(hkey(r['pile_sha256']),'missing pile digest');require(rid not in cat['recordings'],'recording ID collision');m=read(p/'manifest.json');prior=prior_sources.get(h);key=prior['object'] if prior and prior['id']==rid else digest([SCHEMA,adapter_version,rid,r['path'],{n:sha(p/n) for n in FILES if (p/n).is_file()},r['prefix_ticks'],r['energy_checks'],r['original_success']]);folder=obj/key;final=published/'objects'/key
            require(not prior or folder.is_dir(),'missing immutable prior object; restore from snapshot instead of silently re-decoding')
            if not folder.exists():
                with tempfile.TemporaryDirectory(dir=obj) as tmp:
                    w=Path(tmp)/'new';w.mkdir();res=make_tape(p,m,r,w,final,d,pubout,limits);write(w/'receipt.json',res);w.rename(folder)
            res=read(folder/'receipt.json');paths=[]
            for seg in res['segments']:
                path=seg['path'];ep=folder/Path(path).relative_to(final);require(sha(ep/'frames.jsonl')==seg['frames_sha256'],'cached frame digest mismatch');paths.append(path);cat['simulated_amodal_segments'][path]=dict(eligible_offsets=seg['offsets'])
            cat['recordings'][rid]=dict(group='seed_'+str(r['seed']),command=r['command'],segments=paths,recording_sha256=h,pile_sha256=r['pile_sha256'],snapshot_sha256=r['snapshot_sha256'],original_grade=res['grade']);cat['train_segments'].extend(paths);r.update(status='included',object=key);known[h]=rid;added[h]=rid
        except (ValueError,TypeError,KeyError,IndexError,AssertionError,FileNotFoundError) as e:r.update(status='adapter_blocked',reason=type(e).__name__+': '+str(e)[:500])
    legacy=read(d/'entity-recording-inventory-20261219-b/legacy-ledgers.json')['rows'];seen={r['recording_sha256'] for r in rows if 'recording_sha256' in r};
    from rolling_legacy_exports import export_record
    for r in legacy:
        h=r['recording_sha256'];path=Path(r['recording']);rel=path.relative_to(next(x for x in path.parents if x.name=='outputs'));require(sha(d/rel)==h,'legacy recording changed: '+str(rel));e=r['original_evidence'];task=e.get('command');entry=dict(path=str(rel),id=str(rel.with_suffix('')),recording_sha256=h,command=task,original_evidence=e,status='alias' if h in seen else 'legacy_missing_causal_packet',canonical_id=known.get(h),reason=None if h in seen else 'legacy archive has no mapped measured previous applied control tape');rows.append(entry)
        if task is None and rel==Path('dense-four-s1750/clean-push-followup/p78/push.npz'):
            task=entry['command']='push'
        if rel.parts[0]!='dense-four-s1750' or task not in ('view','grasp','push','place') or h in seen:continue
        ex=d/'dense-four-s1750/input-examples-v1'/task
        if not (ex/'EXPORT_RECEIPT.json').exists():continue
        if native_ordinary_only:
            evidence=read(ex/'EXPORT_RECEIPT.json');entry.update(status='legacy_export_pending_native_use',reason='separate legacy replay-export contract; original use flags retained',export_admitted=evidence['admitted'],export_training=evidence['training']);continue
        try:
            require(fam.root('s:1750') not in denied,'legacy seed is held');rid,h2,key,rec,segments=export_record(d,pubout,dest,published,task,limits,digest);require(h==h2,'legacy export belongs to a different source (see original/variant inventory)');require(h not in known and rid not in cat['recordings'],'legacy identity collision');entry.update(status='included',canonical_id=rid,object=key,reason=None);cat['recordings'][rid]=rec;cat['train_segments'].extend(rec['segments']);cat['simulated_amodal_segments'].update({s['path']:dict(eligible_offsets=s['offsets']) for s in segments});known[h]=rid;added[h]=rid
        except (ValueError,TypeError,KeyError,IndexError,AssertionError,FileNotFoundError) as exc:entry.update(status='adapter_blocked',reason=type(exc).__name__+': '+str(exc)[:500])
    if previous:
        for rid,rec in previous['recordings'].items():
            require(rid in cat['recordings'] and rec==cat['recordings'][rid],'refusing to supersede published recording '+rid)
        require(previous['validation_segments']==cat['validation_segments'] and all(cat['simulated_amodal_segments'].get(k)==v for k,v in previous['simulated_amodal_segments'].items()),'refusing to revoke committed offsets or modify independent cohort')
    cat.update(phase=SCHEMA,qualification='CPU tape inclusion; not renderer or optimizer activation',successful_episodes=cat['train_segments']+cat['validation_segments'],parent_catalog_sha256=sha(base/'collection/collection.json'));cat.pop('weights_only_parent',None);require(len(set(cat['train_segments']))==len(cat['train_segments']) and not held.intersection(cat['train_segments']),'split overlap or duplicate segment');report=dict(by_task=dict(Counter(cat['recordings'][rid]['command'] for rid in known.values())),records=len(known),new=len(added),starts=sum(len(cat['simulated_amodal_segments'][s]['eligible_offsets']) for s in cat['train_segments']),dispositions=dict(Counter(r['status'] for r in rows)),source_ledgers=ledgers,evaluation='frozen cohort excluded by family, hash and seed; not training metrics');rev=digest([cat,report,rows]);revs=dest/'revisions';revs.mkdir(exist_ok=True);target=revs/rev
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=revs) as tmp:
            stage=Path(tmp)/'new';stage.mkdir();write(stage/'collection.json',cat);write(stage/'split.json',dict(training={'all':cat['train_segments']},validation=cat['validation_segments']));shutil.copyfile(base/'collection/normalization.json',stage/'normalization.json');write(stage/'sources.json',rows);write(stage/'summary.json',report);write(stage/'receipt.json',dict(revision=rev,files={p.name:sha(p) for p in stage.iterdir()}));stage.rename(target)
    write(dest/'CURRENT.json',dict(revision=rev,receipt=sha(target/'receipt.json')));print(json.dumps(report),rev,flush=True);return target

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('outputs',type=Path);p.add_argument('dest',type=Path);p.add_argument('--published-root',type=Path);p.add_argument('--published-outputs',type=Path);a=p.parse_args();d=a.outputs.resolve();dest=a.dest.resolve();dest.mkdir(parents=True,exist_ok=True)
    with (dest/'.writer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);refresh(d,dest,a.published_root or dest,a.published_outputs or d)
if __name__=='__main__':main()
