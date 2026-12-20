"""Translate signed-v3 resident-any32 optimizer membership, never numerical state.

Caller obtains `saved_log` directly from its verified durable training_state;
`parent_receipt` is the matched durable receipt. This function never launches or
loads an optimizer and cannot authorize data use or native execution.
"""
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from .rolling_resident import RollingResident,digest,require
from .resident_any_ready import AnyReady
from .sparse_windows import SparsePass
from .dense_tape import sha,read,write


def migrate_any32(snapshot,saved_log,original_collection,journal_path,*,parent_receipt):
    p=Path(original_collection);q=saved_log['ready_checkpoint_plan'];ids=parent_receipt['dense_data_identity'];version='resident-four-sparse50-any32-v2';step=saved_log['steps'][-1]['step'];cursor=saved_log['pile_consumed_cursor'];cfg=saved_log['run_config'];phase=q['epoch'];sampler=cfg['pile_sampler'];cat=read(p/'collection.json');binding=[];episodes=[];samples=[];stable={}
    require(q['version']==saved_log['ready_shuffle_contract']==version and parent_receipt['step']==parent_receipt['committed_optimizer_step']==step and parent_receipt['committed_example_cursor']==q['cursor']==cursor,'use receipt and log from same durable optimizer step');require(cfg['dense_data_identity']==ids and ids['collection_sha256']==sha(p/'collection.json')=='7d5f72721a7deeb97b8b7f1b5dc547ab3a1c0714f22e01c170e2abd5c36564e4' and ids['normalization_sha256']==snapshot.norm==sha(p/'normalization.json') and ids['split_sha256']==sha(p/'split.json'),'wrong parent dataset/scaler')
    for src in cat['train_segments']:
        require(src in snapshot.segments,'previous signed segment absent');md,rows=snapshot.segments[src];ei=len(episodes);episodes.append((Path(src),md,rows));h=md['recording_sha256'];rid=md['recording_id'];pile=cat['recordings'][rid]['pile_sha256']
        for f in cat['simulated_amodal_segments'][src]['eligible_offsets']:
            frame=rows[f]['source_frame'];k=h+':'+str(frame);require(k in snapshot.data,'previous signed example absent');stable[len(samples)]=k;binding.append((pile,h,frame,src,f));samples.append((ei,f))
    require(digest(binding)==sampler['index_binding_sha256'] and len(stable)==sampler['windows'],'legacy dataset index binding failed');sp=SparsePass(None,SimpleNamespace(samples=samples,episodes=episodes),p,auditfile=snapshot.outputs/'entity-broad-split-audit-20261219-a/split-audit.json',local=snapshot.local);batches=defaultdict(list);start={};audit=[];debt=[]
    for row in saved_log['steps']:
        ws=row.get('pile_windows',[])
        if not ws or ws[0].get('sampler')!=version:continue
        ep=ws[0]['sparse_pass'];start.setdefault(ep,row['ordinal_start']);require(len(ws)==32 and [w['ordinal'] for w in ws]==list(range(row['ordinal_start'],row['next_ordinal'])) and row['ordinal_start']==start[ep]+len(batches[ep]),'gap in physical optimizer history')
        for w in ws:
            idx=w['index'];h,rid,pile,task,frame=sp.rows[idx];require((rid,pile,task,frame,ep,version)==(w['recording'],w['pile_id'],w['sparse_task'],w['source_frame_start'],w['sparse_pass'],w['sampler']),'legacy stable identity mismatch');batches[ep].append(idx)
    require(sorted(batches)==list(range(min(batches),phase+1)),'missing resident coverage round');used=expected=None
    for ep,group in sorted(batches.items()):
        piles,_=sp.select(ep);windows={i:(p,sp.rows[i][3]) for p,ii in piles.items() for i in ii};remaining=sorted(windows.keys()-set(group));require(len(set(group))==len(group) and set(group)<=windows.keys(),'duplicate or foreign legacy membership');audit.append(dict(epoch=ep,expected=len(windows),consumed=len(group),outstanding=[stable[i] for i in remaining]));
        if ep!=phase:
            require(len(remaining)<32,'earlier legacy pass not complete');debt.extend([ep,stable[i]] for i in remaining)
        else:
            check=AnyReady(windows,sampler['index_binding_sha256'],ep,start[ep],q['ledger']);require((start[ep],check.ledger()['cursor'])==(q['pass_start'],cursor) and set(check.committed)==set(group),'parent ledger/history mismatch');expected=[stable[i] for i in sorted(windows)];used=[stable[i] for i in group]
    base=dict(version=1,pin=dict(snapshot.pin),epoch=phase,step=step,expected=expected,committed=used,drains=[],historical_debt=debt,carried=[],repaid=[]);cp=dict(**base,sha256=digest(base));loader=RollingResident(snapshot,cp)
    try:out=loader.checkpoint()
    finally:loader.close()
    receipt=dict(source_training_state_sha256=parent_receipt['training_state_sha256'],durable_optimizer_step=step,committed_example_cursor=cursor,source_index_binding=sampler['index_binding_sha256'],rounds=audit,prior_discarded_obligations=len(debt),current_outstanding=len(expected)-len(used),rolling_checkpoint_sha256=out['sha256']);receipt['migration_sha256']=digest(receipt)
    if journal_path is not None:
        j=Path(journal_path);record=dict(checkpoint=out,migration=receipt)
        if j.exists():require(read(j)==record,'different migration already at journal path')
        else:write(j,record)
    return out,receipt
