"""Ordered four-pile adapter for the original signed entity trainer. Bound to a single live request."""
from pathlib import Path
import hashlib,subprocess
import numpy as np
import psutil
from .pile_window_schedule import OrderedRequests


class SamplePayload:
    def __init__(self,src,offset,request,payload):
        self.src,self.offset,self.req,self.data=src,offset,request,payload;self.reads=0
    def prepare(self,source,ep,rows,index,end):
        assert source==self.src and index==self.offset and end==index+50 and len(self.data['labels'])==51
        for row,label in zip(rows[index:end+1],self.data['labels'],strict=True):
            for k in ('tick','source_frame','command_roles'):assert row[k]==label[k]
            for k in ('amodal_valid','amodal_features','command_visibility','command_depth_m','command_depth_valid','command_boxes','command_center_valid','visible_mask_command_boxes'):row[k]=label[k]
    def __call__(self,source,row):
        assert self.reads==0 and source==self.src and row['tick']==self.req['ticks'][0];self.reads+=1;return self.data['rgb']


class DatasetBridge:
    def __init__(self,ds,pool):self.ds,self.pool,self.jobs=ds,pool,{}
    def submit(self,slot,ordinal,index,pile_id,seed):
        ei,f=self.ds.samples[index];src,ep,rows=self.ds.episodes[ei];w=rows[f:f+51];req=dict(source=str(src),episode={k:ep[k] for k in ('recording_id','recording_sha256','target','task','dense_recording','frames_sha256')},pile_sha256=pile_id,offset=f,frames=[r['source_frame'] for r in w],ticks=[r['tick'] for r in w],roles=w[0]['command_roles']);req['reuse_label_window']=getattr(self,'queue_uint8',False);self.pool.submit(slot,ordinal,req);self.jobs[slot]=(ordinal,index,pile_id,seed,req)
    def receive(self,slot,timeout):
        ordinal,index,pile_id,seed,req=self.jobs.pop(slot);data=self.pool.result(slot,ordinal,timeout=timeout);ei,f=self.ds.samples[index];src,ep,rows=self.ds.episodes[ei];last=data['last'];assert last['recording_sha256']==ep['recording_sha256'] and last['sample_index']==f and last['tick']==rows[f]['tick'] and last['images'][0]['sha256']==hashlib.sha256(data['rgb'].tobytes()).hexdigest()
        payload=SamplePayload(src,f,req,data);payload.role_rng=np.random.RandomState(seed);payload.queue_uint8=getattr(self,'queue_uint8',False);saved=self.ds.wrist_rgb_provider;self.ds.wrist_rgb_provider=payload
        # Restore the original row objects after assembling the genuine sample. No geometry cache.
        original=rows[f:f+51];rows[f:f+51]=[r.copy() for r in original]
        try:sample=self.ds[index];assert payload.reads==1
        finally:rows[f:f+51]=original;self.ds.wrist_rgb_provider=saved
        return dict(slot=slot,ordinal=ordinal,index=index,pile_id=pile_id,sample=sample,last=last,accounting=data['accounting'],telemetry=data['telemetry'])


class TrainingLoader:
    def __init__(self,schedule,cursor,parallel,dataset,catalog):
        from .dense_render_pool import DenseRenderPool
        self.pool=DenseRenderPool(nslots=4,catalog=Path(catalog)/'collection.json');self.queue=OrderedRequests(schedule,DatasetBridge(dataset,self.pool),cursor,parallel);self.cursor=cursor;self.schedule=schedule
    def get(self):
        d=self.schedule.draw(self.queue.cursor);packet,wait=self.queue.next();assert packet['ordinal']==d.ordinal;sample=packet['sample'];last=packet['last'];assert tuple(sample['images'].shape)==(1,3,240,320) and tuple(sample['history_state'].shape)==(4,6) and tuple(sample['actions'].shape)==(50,6) and not sample['action_is_pad'].any() and not sample['entity_depth_valid'].any() and not sample['entity_camera_position'].any();assert packet['accounting']['rgb_frames']==1 and packet['accounting']['label_calls']==51 and packet['accounting']['fallback_frames']==0 and len(last['images'])==1
        report={k:v for k,v in packet.items() if k not in ('sample','last','accounting')};report.update(queue_wait_s=wait,ordinal=d.ordinal,worker_seed=d.seed,queue_outstanding=len(self.queue.outstanding),available_bytes=psutil.virtual_memory().available,trainer_rss_bytes=psutil.Process().memory_info().rss,draw_things_observed=any('draw things' in (p.info['name'] or '').lower() or 'draw-things' in (p.info['name'] or '').lower() for p in psutil.process_iter(['name'])),pressure_level=subprocess.check_output(['/usr/sbin/sysctl','-n','kern.memorystatus_vm_pressure_level'],text=True).strip());return sample,last,packet['accounting'],report
    def get_batch(self,n):
        assert n>0 and self.cursor==self.queue.cursor
        from torch.utils.data import default_collate
        items=[self.get() for _ in range(n)];samples,lasts,counts,info=zip(*items,strict=True)
        assert [x['ordinal'] for x in info]==list(range(self.cursor,self.cursor+n))
        batch=default_collate(samples);assert tuple(batch['images'].shape)==(n,1,3,240,320)
        combined={k:sum((v[k] for v in counts),[]) if k=='recording_ids' else sum(v[k] for v in counts) for k in counts[0]};return batch,lasts[-1],combined,info[-1],list(info),list(lasts)
    def committed(self,n=1):
        assert self.queue.cursor==self.cursor+n;self.cursor=self.queue.cursor;return self.cursor
    def close(self):self.pool.close()
