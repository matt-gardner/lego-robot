"""One bounded native scene, wrist RGB freshly ray-traced on each training observation. No external image path."""
import gc,hashlib,os,time
import drjit as dr
import mitsuba as mi
import numpy as np
import psutil
from so101.control_model.dense_wrist import LiveWristScene
from so101.control_model.live_amodal import LiveAmodal
from so101.control_model.seen_command import Errors
from so101.control_model.seen_scene import SeenCommand, jaws_of
from so101.trajectory_data import load_trajectory

class DenseProvider:
    variant='metal_ad_rgb'
    seen=None  # ``Errors``: also describe each window's piece and goal as ``seen_command`` does, with these errors.
    def __init__(self, *, graph_reuse=False, simulated_command=False, partial_future_geometry=False,signed_geometry=False,renderer=None):
        self.renderer=renderer or {}
        self.key=None;self.scene=None;self.current=None;self.images=[];self.last=None
        self.graph_reuse = graph_reuse
        self.simulated_command = simulated_command
        self.partial_future_geometry = partial_future_geometry
        self.signed_geometry = signed_geometry
        self.amodal = None
        self._update_samples = self._recordings = None
        self.scene_type = LiveWristScene
    def close(self):
        self.key=None;self.scene=None;gc.collect()
        if mi.variant() is not None:dr.sync_thread();dr.flush_malloc_cache()
    def prepare(self,source,episode,rows,index,end):
        self.images=[];self.current=source;key=episode['recording_sha256'];assert os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK')=='0'; self.guard()
        scene_switched=self.key is not None and key!=self.key
        scene_changed=key!=self.key; started=time.monotonic()
        if scene_changed:
            self.close()
            trajectory=load_trajectory(episode['dense_recording'])
            if trajectory.doc['recording_sha256']!=key:raise ValueError('episode and trajectory differ')
            self.scene=self.scene_type(trajectory,**self.renderer);self.key=key;assert self.scene.phrase==episode['task'] and self.scene.target_index==episode['target'] and mi.variant()==self.variant
            if self.simulated_command:
                self.amodal=LiveAmodal(self.scene)
            if self.seen is not None:
                self.jaws=jaws_of(trajectory),float(trajectory.joint_limits[5,0])
        scene_seconds=time.monotonic()-started if scene_changed else 0.
        self._prepare_labels(source,episode,rows,index,end,scene_changed,scene_switched,scene_seconds)
        if self.seen is not None:
            self.describe(rows,index,end,*self.jaws,seed=key,errors=self.seen)

    def describe(self,rows,index,end,jaws,closed,*,seed,errors=Errors()):
        """What the policy is told in this window, and what there is to predict; into its first row. The scene must show the recording's states up to the window's end."""
        command=SeenCommand(self.scene,self.amodal.middle,closed); frame=rows[index]['source_frame']
        future,known=command.later([r['source_frame'] for r in rows[index+1:end+1]],errors.least_px)
        rows[index].update(seen_now=command.now(frame,command.belief(frame,jaws,errors),seed,errors),seen_future=future,seen_known=known)
        return command

    def _prepare_labels(self,source,episode,rows,index,end,scene_changed,scene_switched,scene_seconds,*,previous_window=None):
        key=episode['recording_sha256']
        label_started=time.monotonic(); label_calls=0
        wanted=[]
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
                r['amodal_sights']=self.amodal.sights(self.scene,r['source_frame'])
            if self.simulated_command or 'command_visibility' not in r:
                wanted.append(r)
        if wanted:
            # Every state of the window goes into one batch of ray queries.
            label_calls=len(wanted)
            for r,labels in zip(wanted,self.scene.wrist_label_window([r['source_frame'] for r in wanted]),strict=True):
                assert labels['command_roles']==r['command_roles'] and np.isfinite(labels['command_depth_m']).all();r.update(labels)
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
    def start(self,row):
        """Begin rendering this row's image; calling the provider for the same row collects it."""
        self._recordings=int(self.scene.trace_graph.n_recordings)
        self.scene.start_wrist(row['source_frame'])
    def __call__(self,source,row):
        assert source==self.current;self.guard(); f=row['source_frame']
        graph = self.scene.trace_graph if self.graph_reuse else None
        before = None if graph is None else int(graph.n_recordings) if self._recordings is None else self._recordings
        self._recordings = None
        started=time.monotonic(); img=self.scene.render_wrist(f);render_seconds=time.monotonic()-started
        after = int(graph.n_recordings) if graph is not None else None
        if graph is not None and (after<=0 or after<before):raise RuntimeError('invalid native render graph recording counter')
        mode='stock' if graph is None else ('record' if after!=before else 'reuse')
        assert img.shape==(240,320,3) and img.dtype==np.uint8
        self.images.append({'render_seconds':render_seconds,'render_mode':mode,'recordings_before':before,'recordings_after':after,'fallback':False,'seed':int(self.scene._profile['seed'])+int(f),'source_frame':f,'tick':row['tick'],'sha256':hashlib.sha256(img.tobytes()).hexdigest()});return img
