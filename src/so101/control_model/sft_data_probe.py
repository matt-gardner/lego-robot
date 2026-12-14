"""Bounded host attribution only: no changed model/render operators or caching."""
from collections import Counter
from contextlib import contextmanager, ExitStack
from functools import wraps
import time
from unittest.mock import patch


class SFTDataProbe:
    def __init__(self, active=lambda: True, clock=time.perf_counter):
        self.active, self.clock = active, clock
        self.events, self.stack = [], []
        self.observer_bookkeeping_s = 0.

    def wrap(self, name, function):
        @wraps(function)
        def measured(*args, **kwargs):
            if not self.active():
                return function(*args, **kwargs)
            before = self.clock()
            parent = self.stack[-1] if self.stack else None
            self.stack.append(name)
            start = self.clock()
            self.observer_bookkeeping_s += start-before
            try:
                return function(*args, **kwargs)
            finally:
                end = self.clock()
                self.stack.pop()
                self.events.append(dict(stage=name, parent=parent, wall_s=end-start))
                self.observer_bookkeeping_s += self.clock()-end
        return measured

    @contextmanager
    def capture(self, parent, renderer, sims):
        import mujoco as mj
        import so101.pathtrace_recordings as recordings
        import so101.control_model.live_rust_input as live
        from so101.control_model.rust_online import OnlineTeacherDataset
        with ExitStack() as stack:
            targets = [(OnlineTeacherDataset, '__init__', 'dataset_construct'),
                (OnlineTeacherDataset, '__getitem__', 'dataset_item_total'),
                (live.LiveRustDataset, '_image', 'image_request_total'),
                (recordings, 'restore_pose', 'state_restore_and_FK'),
                (mj, 'mj_forward', 'mujoco_FK_only'),
                (renderer, 'render', 'Metal_render_total'),
                (renderer, '_update_scene', 'Metal_scene_update_host'),
                (renderer, '_pixels', 'Metal_trace_readback_total'),
                (live, 'tensor_hash', 'CPU_image_hash_audit'),
                (parent, 'tensor_hash', 'parent_batch_hash_audit'),
                (parent, 'verify_consumed_images', 'verify_all_consumed_image_hashes'),
                (parent, 'default_collate', 'collate')]
            for sim in sims:
                targets += [(sim, '_recording_command_labels', 'GL_label_assembly'),
                            (sim, '_segmentation_image', 'GL_segmentation')]
            for owner, attribute, name in targets:
                stack.enter_context(patch.object(owner, attribute, self.wrap(name, getattr(owner, attribute))))
            yield

    def snapshot(self, records):
        names = sorted({event['stage'] for event in self.events})
        totals = {name:dict(calls=sum(e['stage']==name for e in self.events),
                           inclusive_s=sum(e['wall_s'] for e in self.events if e['stage']==name)) for name in names}
        requests = len(records)
        reused = sum(bool(r['reused_in_batch']) for r in records)
        fresh = [r for r in records if not r['reused_in_batch']]
        # Per-env identity: do not coalesce independent render requests across
        # environments or claim equality of separate numerical Metal renders.
        keys = [(r['env_id'],r['state_id'],r['frame_index'],r['qpos_sha256']) for r in fresh]
        if len(set(keys)) != len(fresh):
            raise AssertionError('Fresh request identities unexpectedly repeated within this update')
        return dict(scope='Inclusive nested HOST spans; do not sum parents+children. No per-op device synchronization added; scene-update host submission is not isolated GPU time.',
            events=self.events, stages=totals, observer_bookkeeping_s=self.observer_bookkeeping_s,
            image_requests=requests, fresh_unique_images=len(fresh), coalesced_requests=reused,
            fresh_images_by_env=dict(Counter(r['env_id'] for r in fresh)),
            GL_label_calls=totals.get('GL_label_assembly', {}).get('calls', 0),
            GL_segmentation_calls=totals.get('GL_segmentation', {}).get('calls', 0),
            GL_label_scope='SFT consumes actual pose-keyed labels recorded at control observation; no label generation is removed. Main-thread control GL/label events remain in host_events.',
            render_record_s={key:sum(r[key] for r in records) for key in
                ('mapping_seconds','scene_render_readback_seconds','tensor_preprocess_seconds',
                 'scene_update_seconds','pathtrace_seconds','readback_convert_seconds')},
            render_record_timing_scope='Existing production recorder; tensor_preprocess includes its image hash. scene_update/pathtrace/readback are nested parts of scene_render total.')


def calibrate_wrapper(samples=500):
    """Startup-only no-op host calibration; never subtracted as a GPU speedup."""
    probe = SFTDataProbe()
    def noop(): return None
    begin=time.perf_counter()
    for _ in range(samples): noop()
    unwrapped=time.perf_counter()-begin
    wrapped=probe.wrap('noop',noop)
    begin=time.perf_counter()
    for _ in range(samples): wrapped()
    measured=time.perf_counter()-begin
    return dict(samples=samples, unwrapped_s=unwrapped, wrapped_s=measured,
                added_per_call_s=(measured-unwrapped)/samples,
                scope='Host-only no-op calibration, not causal end-to-end overhead or a corrected training time.')
