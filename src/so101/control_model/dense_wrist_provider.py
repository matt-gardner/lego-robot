"""One bounded native scene, wrist RGB freshly ray-traced on each training observation. No external image path."""
import gc,hashlib,os,time
from pathlib import Path
import drjit as dr
import mitsuba as mi
import numpy as np
import psutil
from so101.control_model.dense_wrist import DenseWristScene
from so101.control_model.dense_tape import read,sha,write,encode

class DenseProvider:
    def __init__(self, *, first_hit_labels=False, graph_reuse=False, simulated_command=False, partial_future_geometry=False,signed_geometry=False):
        self.key=None;self.scene=None;self.current=None;self.images=[];self.last=None
        self.first_hit_labels = first_hit_labels
        self.graph_reuse = graph_reuse
        self.simulated_command = simulated_command
        self.partial_future_geometry = partial_future_geometry
        self.signed_geometry = signed_geometry
        self.amodal = None
        self._update_samples = None
        self.scene_type = DenseWristScene
        if graph_reuse:
            from so101.experimental_wrist_replay import ReplayWristScene
            self.scene_type = ReplayWristScene
    def close(self):
        self.key=None;self.scene=None;gc.collect()
        if mi.variant() is not None:dr.sync_thread();dr.flush_malloc_cache()
    def prepare(self,source,episode,rows,index,end):
        self.images=[];self.current=source;key=episode['recording_sha256'];raw=Path(episode['dense_recording']);assert os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK')=='0'; self.guard()
        scene_switched=self.key is not None and key!=self.key
        scene_changed=key!=self.key; started=time.monotonic()
        if scene_changed:
            self.close();assert sha(raw/'episode.npz')==key;self.scene=self.scene_type.open(raw,variant='metal_ad_rgb');self.scene.first_hit_labels=self.first_hit_labels;self.key=key;assert self.scene.phrase==episode['task'] and self.scene.target_index==episode['target'] and self.scene._profile['samples']==1024 and mi.variant()=='metal_ad_rgb'
            if self.simulated_command:
                from so101.control_model.live_amodal import LiveAmodal
                self.amodal=LiveAmodal(raw,self.scene)
        scene_seconds=time.monotonic()-started if scene_changed else 0.
        self._prepare_labels(source,episode,rows,index,end,scene_changed,scene_switched,scene_seconds)

    def _prepare_labels(self,source,episode,rows,index,end,scene_changed,scene_switched,scene_seconds,*,previous_window=None):
        key=episode['recording_sha256']
        label_started=time.monotonic(); label_calls=0
        for offset,r in enumerate(rows[index:end+1]):
            if previous_window is not None:
                prior=previous_window.get((r['source_frame'],r['tick'],tuple(r['command_roles'])))
                if prior is not None:
                    r.update(prior)
                    continue
            if self.simulated_command:
                boxes=self.amodal.boxes(self.scene,r['source_frame'],allow_missing=(self.signed_geometry or self.partial_future_geometry and offset>0),signed=self.signed_geometry)
                r['amodal_valid']=[float(b is not None) for b in boxes]
                r['amodal_features']=[b if b is not None else (0.,)*5 for b in boxes]
            if self.simulated_command or 'command_boxes' not in r:
                label_calls+=1;labels=self.scene.wrist_labels(r['source_frame']); assert labels['command_roles']==r['command_roles'] and np.isfinite(labels['command_boxes']).all() and np.isfinite(labels['command_depth_m']).all();r.update(labels)
        self.last={'box_source':('live_full_CAD_wrist_projection_and_separate_first_hit_visibility' if self.simulated_command else 'visible_mask_gold'),'label_seconds':time.monotonic()-label_started,'label_calls':label_calls,'cached_label_frames':int(end-index+1-label_calls),'scene_changed':scene_changed,'scene_switched':scene_switched,'scene_load_seconds':scene_seconds,'source':str(source),'row':episode['recording_id'],'recording_sha256':key,'sample_index':index,'tick':rows[index]['tick'],'first_target_frame':rows[index+1]['source_frame'],'last_target_frame':rows[end]['source_frame'],'images':self.images}
        if self.signed_geometry:
            self.last.update(current_geometry_known=rows[index]['amodal_valid'],current_visibility=rows[index]['command_visibility'],future_invalid_geometry=sum(v==0 for r in rows[index+1:end+1] for v in r['amodal_valid']),projection_contract='signed-wholly-front-or-behind; no direction flag; unknown role retained')
        if self._update_samples is not None:self._update_samples.append(self.last)

    def begin_update(self):
        if self._update_samples is not None:raise RuntimeError('dense update already open')
        self._update_samples=[]

    def finish_update(self, expected_samples):
        samples=self._update_samples; self._update_samples=None
        if samples is None or len(samples)!=expected_samples:raise ValueError('incomplete dense update sample accounting')
        images=[im for s in samples for im in s['images']]
        if not images:raise ValueError('no observed RGB calls for update')
        return dict(samples=len(samples),recording_ids=[s['row'] for s in samples],
                    scene_loads=sum(s['scene_changed'] for s in samples),scene_switches=sum(s['scene_switched'] for s in samples),
                    scene_load_seconds=sum(s['scene_load_seconds'] for s in samples),label_calls=sum(s['label_calls'] for s in samples),
                    label_seconds=sum(s['label_seconds'] for s in samples),rgb_frames=len(images),
                    graph_recordings=sum(im['recordings_after']-im['recordings_before'] for im in images if im['render_mode']=='record'),
                    graph_rerecordings=sum(im['recordings_after']-max(1,im['recordings_before']) for im in images if im['render_mode']=='record'),
                    warm_reuse_frames=sum(im['render_mode']=='reuse' for im in images),stock_frames=sum(im['render_mode']=='stock' for im in images),
                    rgb_seconds=sum(im['render_seconds'] for im in images),fallback_frames=sum(im['fallback'] for im in images))

    def guard(self):
        if psutil.virtual_memory().available<12*2**30 or psutil.Process().memory_info().rss>52*2**30:raise MemoryError('dense live native memory headroom lost')
    def __call__(self,source,row):
        assert source==self.current;self.guard(); f=row['source_frame']
        graph = self.scene.trace_graph if self.graph_reuse else None
        before = int(graph.n_recordings) if graph is not None else None
        started=time.monotonic(); img=self.scene.render_wrist(f);render_seconds=time.monotonic()-started
        after = int(graph.n_recordings) if graph is not None else None
        if graph is not None and (after<=0 or after<before):raise RuntimeError('invalid native render graph recording counter')
        mode='stock' if graph is None else ('record' if after!=before else 'reuse')
        assert img.shape==(240,320,3) and img.dtype==np.uint8
        self.images.append({'render_seconds':render_seconds,'render_mode':mode,'recordings_before':before,'recordings_after':after,'fallback':False,'seed':int(self.scene._profile['seed'])+int(f),'source_frame':f,'tick':row['tick'],'sha256':hashlib.sha256(img.tobytes()).hexdigest()});return img

def verify_sample(ds,i,provider,limits):
    import torch
    epi,offset=ds.samples[i]; source,episode,rows=ds.episodes[epi]; sample=ds[i]; raw=Path(episode['dense_recording']); prior_slice=rows[offset-3:offset+1]; target_slice=rows[offset:offset+ds.horizon]; assert len(set(sample['task'])) and tuple(sample['images'].shape)==(1 if ds.current_rgb_only else 4,3,240,320) and not sample['action_is_pad'].any();assert [v['source_frame'] for v in provider.images]==[r['source_frame'] for r in (prior_slice[-1:] if ds.current_rgb_only else prior_slice)]
    sha_images=[hashlib.sha256(np.rint(v.permute(1,2,0).numpy()*255).astype('uint8').tobytes()).hexdigest() for v in sample['images']]; assert sha_images==[x['sha256'] for x in provider.images]; t=[r['tick'] for r in prior_slice];ft=[r['tick'] for r in target_slice];
    with np.load(raw/'public/native_causal.npz',allow_pickle=False) as pack:
        np.testing.assert_allclose(sample['history_state'].numpy()*ds.state_std+ds.state_mean,encode(pack['joint_q_rad'][t],limits),atol=2e-5);np.testing.assert_allclose(sample['history_action'].numpy()*ds.action_std+ds.action_mean,encode(pack['previous_applied_joint_setpoints_rad'][t],limits),atol=2e-5)
    with np.load(raw/'episode.npz',allow_pickle=False) as pack:np.testing.assert_allclose(sample['actions'].numpy()*ds.action_std+ds.action_mean,encode(pack['cmd'][ft],limits),atol=2e-5)
    from so101.control_model.command import ROLE_PROMPTS
    for slot in range(int(sample['entity_mask'].sum())):
        role=next(k for k in rows[offset]['command_roles'] if ROLE_PROMPTS[k]==sample['roles'][slot]); entity=rows[offset]['command_roles'].index(role); np.testing.assert_allclose(sample['entity_box'][slot],rows[offset]['visible_mask_command_boxes'][entity],atol=1e-6); assert not sample['entity_camera_position'].any() and not sample['entity_depth_m'].any() and not sample['entity_depth_valid'].any(); assert rows[offset]['command_visibility'][entity] or not sample['entity_box'][slot].any()
        for field,label in [('future_box','command_boxes'),('future_visibility','command_visibility'),('future_depth_m','command_depth_m'),('future_depth_valid','command_depth_valid')]:np.testing.assert_allclose(sample[field][:,slot],np.asarray([r[label][entity] for r in rows[offset+1:offset+ds.horizon+1]]),atol=1e-6)
    return {**provider.last,'action_units':'degrees and gripper percent','action_count':len(ft),'action_ticks':[ft[0],ft[-1]],'next_observation_labels':ds.horizon,'roles':rows[offset]['command_roles'],'visible_future_entity_slots':int(sample['future_visibility'].sum()),'four_distinct_rgb':len(set(sha_images))==4},sample
