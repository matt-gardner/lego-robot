"""CPU source discovery and conversion: all ten packet roots plus legacy evidence. No regrading, physics, or changes to source admissions."""
import argparse,collections,datetime,json
from pathlib import Path
import numpy as np
from inventory_scripted_recordings import Families,catalog,candidate,geometry_check,hkey,opt
from stage_dense_preaction_candidates import stage as preaction
from stage_dense_structural_candidates import stage as structural
from so101.control_model.dense_tape import read,write,sha


def main():
    p=argparse.ArgumentParser();p.add_argument('d',type=Path);p.add_argument('out',type=Path);a=p.parse_args();d=a.d;out=a.out;out.mkdir(exist_ok=False);base=d/'original-entity-real-signed-v3-20261219-a/collection';cat=read(base/'collection.json');active={r['recording_sha256']:r['segments'] for r in cat['recordings'].values() if set(r['segments'])<=set(cat['train_segments'])};indices=dict(active)
    for name in ('entity-broad-candidate-tapes-20261219-a','entity-broad-candidate-preaction-20261219-b','entity-short-tail-candidates-20261219-a'):
        for r in read(d/name/'candidate-index.json')['rows']:
            h=read(Path(r['segments'][0])/'episode.json')['recording_sha256'];indices[h]=r['segments']
    robot=read(d/'dense-pick/scan/robot-6d84c235.json');limits=np.array([j['range'] for j in robot['joints']]);u=Families();frozen=read(d/'validation-next20-20261218/manifest.json');denied={'s:'+str(s) for s in [1720,1740,*frozen['excluded_from_training_seeds']]};rows=[];provenance={}
    for m in frozen['entries']:
        ks=['s:'+str(m['seed'])]+['h:'+v for k in ('recording_sha256','pile_sha256','prefix_sha256') if hkey(v:=m.get(k))];u.group(ks);denied.update(ks)
    for shard in [*'BCDEFGHI','H-continuous-001','I/continuous-001']:
        root=d/(('day' if shard[0] in 'HI' else 'overnight')+'-20261218')/shard;ledger=catalog(root);progress=read(root/'progress.json');date=progress.get('updated');provenance[shard]=dict(updated=date,progress_sha256=sha(root/'progress.json'),counts=progress.get('counts',progress.get('by_command')))
        for f in sorted(root.glob('*/manifest.json')):
            raw=f.parent
            if not (raw/'episode.npz').exists():continue
            m=read(f);rid=raw.name;g=ledger.get(rid,{});r=candidate(raw,m,g);signed=opt(raw/'signed_rest_behavior.json');strict=r['strict_behavior'] is True;secondary=signed.get('behavior_success') is True and signed.get('source_sha256')==r['recording_sha256'];ledger_yes=any(x.get('behavior_success') is True or x.get('behavior_confirmed') is True for x in g.get('catalog_rows',{}).values());r.update(behavior_confirmed_any=strict or secondary or ledger_yes,secondary_exact=secondary,current=r['recording_sha256'] in active,family='seed_'+str(r['seed']),progress_date=date,generation_date=m.get('generation_ended',m.get('finished')),source_admission=m.get('training_admission'),manifest_sha256=sha(f));ks=['s:'+str(r['seed'])]+['h:'+v for k in ('recording_sha256','pile_sha256','snapshot_sha256','prefix_sha256') if hkey(v:=r.get(k))];u.group(ks);rows.append(r)
            if r.get('source_split') in ('validation','held','heldout','test'):denied.update(ks)
    byid={r['id']:r for r in rows}
    for r in rows:
        pref=Path(str(r.get('prefix_source')));rid=pref.parent.name if pref.name.endswith('.npz') else pref.name
        if rid in byid:u.group(['h:'+r['recording_sha256'],'h:'+byid[rid]['recording_sha256']]);r['resolved_prefix_id']=rid
    deny={u.root(k) for k in denied};found={};expanded=[]
    for r in rows:
        if not r['behavior_confirmed_any']:continue
        h=r['recording_sha256'];raw=Path(r['packet']);m=read(raw/'manifest.json');r['holdout_excluded']=u.root('h:'+h) in deny
        if h in found:found[h].setdefault('aliases',[]).append(r['id']);continue
        found[h]=r;status=None
        if r['holdout_excluded']:status='held_family_or_prefix'
        elif r['source_admission'] is False:status='explicit_source_withholding'
        elif not r['hash_verified']:status='source_digest_unverified'
        elif h in indices:r['segments']=indices[h];status='active' if h in active else 'qualified_tape_present_original_decision_retained'
        else:
            try:
                geometry_check(raw,m,r,allow_short_unobserved_tail=True)
                if not r['measured_starts']:raise ValueError('no verified causal complete window')
                if r['frozen_command_matches'] and (raw/'supervision.npz').is_file():x=structural(r,out,limits,allow_short_unobserved_tail=True)
                else:x=preaction(r,out,limits,allow_short_unobserved_tail=True)
                r['segments']=x['segments'];status='new_verified_tape'
            except (ValueError,KeyError,IndexError,AssertionError,FileNotFoundError) as exc:status='adapter_exception';r['exception']=type(exc).__name__+': '+str(exc)
        r['status']=status
        if status in ('active','qualified_tape_present_original_decision_retained','new_verified_tape'):
            ep=[read(Path(s)/'episode.json') for s in r['segments']];assert all(x['recording_sha256']==h and x['split']=='train' for x in ep);expanded.append(dict(id=r['id'],sha256=h,task=r['command'],segments=r['segments'],starts=sum(x['eligible_starts'] for x in ep),source_admission=r['source_admission'],original_behavior=r['original_success'],original_energy=r['energy_checks']))
    legacy=read(d/'entity-recording-inventory-20261219-b/legacy-ledgers.json');write(out/'legacy.json',legacy);write(out/'sources.json',list(found.values()));write(out/'source-ledgers.json',provenance);write(out/'converted-source-index.json',dict(schema='campaign-sources-v1',status='source-complete tape index, not a training admission override',rows=expanded,validation_segments=cat['validation_segments'],train_normalization_sha256=sha(base/'normalization.json')));summary=dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(),confirmed=dict(collections.Counter(r['command'] for r in found.values())),dispositions=dict(collections.Counter(r['status'] for r in found.values())),tapes_by_command=dict(collections.Counter(r['task'] for r in expanded)),record_count=len(expanded),legacy_evidence_rows=len(legacy['rows']));write(out/'summary.json',summary);print(summary)
if __name__=='__main__':main()
