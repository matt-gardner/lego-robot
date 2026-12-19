"""Finite signed-v3 job RAM owner: prepare original held-only samples concurrently without an optimizer, then serve sealed bytes locally."""
import argparse,concurrent.futures as cf,gc,json,multiprocessing as mp,os,tempfile,time
from pathlib import Path
import psutil
from so101.control_model.dense_tape import read,write
from so101.control_model.panel_ram import pack,unpack,serve,sha,EXPECTED


def held_dataset(c):
    from so101.control_model.dense_wrist_provider import DenseProvider
    from so101.control_model.simulation_dataset import EntityTrajectoryDataset
    cat=read(c/'collection.json');provider=DenseProvider(first_hit_labels=True,graph_reuse=True,simulated_command=True,signed_geometry=True,partial_future_geometry=True);ds=EntityTrajectoryDataset(c,50,4,normalization=read(c/'normalization.json'),excluded_sources=tuple(cat['train_segments']),wrist_rgb_provider=provider,current_rgb_only=True);assert {str(path) for path,_,_ in ds.episodes}==set(cat['validation_segments']);return ds,provider

def init(c):
    global DS,PROVIDER
    DS,PROVIDER=held_dataset(c)

def materialize(i,member):
    import numpy as np
    from torch.utils.data import default_collate
    start=time.monotonic();ei,f=DS.samples[i];path,e,rows=DS.episodes[ei];assert e['split']=='held' and e['recording_id']==member['id'] and rows[f]['tick']==member['tick'] and e['recording_sha256']==member['recording'];np.random.seed(member['seed']);PROVIDER.begin_update();b=default_collate([DS[i]]);account=PROVIDER.finish_update(1);assert account['rgb_frames']==1 and account['label_calls']==51 and account['fallback_frames']==0 and [x['source_frame'] for x in PROVIDER.images]==member['history_frames'];blob,size=pack([(b,member['seed'])]);end=time.monotonic();return blob,dict(id=member['id'],pid=os.getpid(),tick=member['tick'],seed=member['seed'],start=start,finish=end,wall_s=end-start,tensor_bytes=size,wire_bytes=len(blob),rgb_sha256=PROVIDER.images[0]['sha256'],accounting=account)

def main():
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('out',type=Path);p.add_argument('--workers',type=int,choices=[2,3,4],default=2);p.add_argument('--ttl',type=int,default=14400);a=p.parse_args();out=a.out;out.mkdir(exist_ok=False);socketdir=Path(tempfile.mkdtemp(prefix='vpanel-',dir='/tmp'));socketpath=socketdir/'owner.sock';c=a.source/'collection';manifest=read(a.source/'validation_set.json');assert manifest['id']==EXPECTED;seed=read(a.source/'training/sft_training.json')['run_config']['validation_seed']+100000;from so101.control_model.panel_identity import identity
    begin=time.monotonic();ds,provider=held_dataset(c);key,parts=identity(ds,c,seed,'blind',manifest);by={}
    for i,(ei,f) in enumerate(ds.samples):by.setdefault(ds.episodes[ei][1]['recording_id'],[]).append(i)
    plan=[(by[m['id']][len(by[m['id']])//2],m) for m in manifest['members']];del ds,provider;write(out/'job.json',dict(pid=os.getpid(),endpoint=str(socketpath),key=key,set_id=EXPECTED,identity=parts,workers=a.workers,ttl_s=a.ttl));receipts=[];cache=[None]*len(plan);peak=0;free=2**63
    try:
        with cf.ProcessPoolExecutor(a.workers,mp_context=mp.get_context('spawn'),initializer=init,initargs=(c,)) as pool:
            jobs={pool.submit(materialize,i,m):n for n,(i,m) in enumerate(plan)}
            while jobs:
                done,_=cf.wait(jobs,timeout=1,return_when=cf.FIRST_COMPLETED);avail=psutil.virtual_memory().available;free=min(free,avail);procs=[psutil.Process(),*psutil.Process().children(recursive=True)];rss=sum(x.memory_info().rss for x in procs if x.is_running());peak=max(peak,rss)
                if avail<12*2**30 or rss>38*2**30 or time.monotonic()-begin>1800 or (out/'STOP').exists():
                    for child in list(pool._processes.values()):child.terminate()
                    raise RuntimeError(f'panel preparation guard: available={avail} RSS={rss}')
                for future in done:
                    n=jobs.pop(future);blob,r=future.result();r['ipc_to_parent_s']=time.monotonic()-r['finish'];cache[n]=unpack(blob,[plan[n][1]])[0][0];receipts.append(r);write(out/'member-timing.json',receipts)
            del future,done
        blob,size=pack(cache);del cache;gc.collect();report=dict(state='built',cold_end_to_end_s=time.monotonic()-begin,owner_pid=os.getpid(),set_id=EXPECTED,key=key,sha256=sha(blob),wire_bytes=len(blob),tensor_bytes=size,peak_builder_rss_bytes=peak,min_available_bytes=free,member_count=len(receipts),ordered_members=[m['id'] for _,m in plan],trainer_blocked_for_this_build_s=0.0);write(out/'owner.json',report);print(report,flush=True);serve(socketpath,a.ttl,out/'STOP',(key,blob))
    finally:socketpath.unlink(missing_ok=True);socketdir.rmdir()
if __name__=='__main__':main()
