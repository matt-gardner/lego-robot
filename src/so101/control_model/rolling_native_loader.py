"""Join stable, checkpointed pile leases to the four-lane renderer and authentic entity tensors."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import hashlib
import itertools
import json
from pathlib import Path
import sys
import threading
import time

import numpy as np
import torch
from torch.utils.data import default_collate

from so101.off_path import HISTORY, Shift
from so101.sft_view import current
from . import pauses
from .blind_grasps import leave_out_the_roll
from .dense_render_pool import DenseRenderPool
from .rolling_resident import RollingResident, Snapshot, adopt, require, same_terms
from .view_rows import loaded

VERSION = 'rolling-native-resident-v1'
TASKS = ('view', 'grasp', 'place', 'push')
LABELS = ('amodal_valid', 'amodal_features', 'amodal_sights', 'command_visibility', 'command_depth_m', 'command_depth_valid',
          'command_center_valid')
BEFORE_LIFT = ('approach', 'descend', 'settle', 'close')  # Phases of a grasp that a place begins with in the same way.
SEEN = 'seen_now', 'seen_future', 'seen_known'  # In a window's first row, where the policy is told what ``seen_command`` says.


def quotas(tasks):
    n = Counter(tasks)
    if sum(n.values()) != 32 or set(n) - set(TASKS):
        raise ValueError('invalid physical batch')
    return {'batch_quota_misses': sum(max(0, 8 - n[t]) for t in TASKS),
            'batch_command_counts': {t: n[t] for t in TASKS}, 'batch_command_targets': dict.fromkeys(TASKS, 8)}


def off_path_counts(packets):
    """How many windows of a batch are derived examples, by command, and why others that were asked could not be."""
    found = {'derived': Counter(), 'as recorded': Counter()}
    for packet in packets:
        if (asked := packet['off_path']) is not None:
            found['derived' if 'steps' in asked else 'as recorded'][packet['sparse_task'] if 'steps' in asked else asked['reason']] += 1
    return {name: dict(count) for name, count in found.items()}


def keyed(seed, *items):
    return int.from_bytes(hashlib.sha256(':'.join(map(str, (seed, *items))).encode()).digest()[:8], 'big')


def deep_bytes(x, seen=None):
    seen = set() if seen is None else seen
    if id(x) in seen:
        return 0
    seen.add(id(x))
    n = sys.getsizeof(x)
    if isinstance(x, torch.Tensor):
        return n + x.untyped_storage().nbytes()
    if isinstance(x, dict):
        return n + sum(deep_bytes(k, seen) + deep_bytes(v, seen) for k, v in x.items())
    if isinstance(x, (tuple, list)):
        return n + sum(deep_bytes(v, seen) for v in x)
    return n


class SamplePayload:
    """Feed one rendered window through the dataset's own sample assembly."""
    queue_uint8 = True

    def __init__(self, src, offset, request, payload, seed):
        self.src, self.offset, self.req, self.data = src, offset, request, payload
        self.role_rng = np.random.RandomState(seed)
        self.reads = 0

    def prepare(self, source, ep, rows, index, end):
        assert source == self.src and index == self.offset and end == index + 50 and len(self.data['labels']) == 51
        for row, label in zip(rows[index:end+1], self.data['labels'], strict=True):
            assert all(row[k] == label[k] for k in ('tick', 'source_frame', 'command_roles'))
            row.update({k: label[k] for k in LABELS}, **{k: label[k] for k in SEEN if k in label})

    def __call__(self, source, row):
        assert self.reads == 0 and source == self.src and row['tick'] == self.req['ticks'][0]
        self.reads += 1
        return self.data['rgb']


def shift_rows(rows, off_path):
    """Give a window's rows, its history first, the shifted states and targets that belong to the shifted picture."""
    shift = Shift(tuple(off_path['joints']), off_path['steps'], tuple(off_path['hand']))
    change = np.degrees(shift.joints)  # Policy units of the arm joints; the gripper is never shifted.
    if change[5]:
        raise ValueError('the gripper cannot be shifted')
    left = shift.left(np.arange(len(rows)) - HISTORY + 1)
    for row, share in zip(rows, left, strict=True):
        for key in ('state', 'action', 'previous_applied'):
            row[key] = (np.asarray(row[key], float) + share * change).tolist()


class DatasetBridge:
    def __init__(self, ds, pool):
        self.ds, self.pool, self.jobs, self.catalog = ds, pool, {}, None

    def submit(self, slot, ordinal, index, pile_id, seed, off_path_seed=None, attempt=None):
        """``attempt`` names what the fixed errors of a seen command belong to: windows with the same name get the same ones. The recording without it."""
        ei, f = self.ds.samples[index]
        src, ep, rows = self.ds.episodes[ei]
        w = rows[f:f+51]
        req = dict(source=str(src), episode={k: ep[k] for k in ('recording_id', 'recording_sha256', 'target', 'task', 'dense_recording', 'frames_sha256')},
                   pile_sha256=pile_id, offset=f, frames=[r['source_frame'] for r in w], ticks=[r['tick'] for r in w],
                   roles=w[0]['command_roles'], catalog=self.catalog, off_path_seed=off_path_seed, **({'target_mask': True} if getattr(self.ds, 'target_mask', False) else {}))
        if (errors := getattr(self.ds, 'seen_command', None)) is not None:
            req['seen'] = dict(attempt=str(attempt or ep['recording_sha256']), errors=asdict(errors))
        if (share := getattr(self.ds, 'open_table', 0.)):  # Windows of one state are shown the same.
            name = str(attempt or ep['recording_sha256'])
            req['open_table'] = int(hashlib.sha256(f'open:{name}'.encode()).hexdigest()[:8], 16) < share * 2 ** 32
        if (goals := getattr(self.ds, 'told_places', None)) and ep['task'] == 'grasp' and off_path_seed is None and w[0].get('phase') in BEFORE_LIFT:
            name = str(attempt or ep['recording_sha256'])  # Windows of one state are told the same.
            if int(hashlib.sha256(f'told:{name}'.encode()).hexdigest()[:8], 16) < self.ds.told_place_share * 2 ** 32:
                first = int(hashlib.sha256(f'goal:{name}'.encode()).hexdigest()[:8], 16)
                req['told_place'] = [goals[(first + 7919 * k) % len(goals)] for k in range(40)]
        self.pool.submit(slot, ordinal, req)
        self.jobs[slot] = (ordinal, index, pile_id, seed, req)

    def receive(self, slot, timeout):
        ordinal, index, pile_id, seed, req = self.jobs.pop(slot)
        data = self.pool.result(slot, ordinal, timeout=timeout)
        ei, f = self.ds.samples[index]
        src, ep, rows = self.ds.episodes[ei]
        rows = loaded(rows)  # Held here, so the dataset gets this same list below.
        last = data['last']
        assert (last['recording_sha256'] == ep['recording_sha256'] and last['sample_index'] == f and last['tick'] == rows[f]['tick']
                and last['images'][0]['sha256'] == hashlib.sha256(data['rgb'].tobytes()).hexdigest())
        payload = SamplePayload(src, f, req, data, seed)
        saved = self.ds.wrist_rgb_provider
        self.ds.wrist_rgb_provider = payload
        # Restore the original row objects after assembling the genuine sample. No geometry cache.
        begin = f - HISTORY + 1
        original = rows[begin:f+51]
        rows[begin:f+51] = [r.copy() for r in original]
        as_place = 'told_place' in req and len(data['labels'][0]['command_roles']) == 2
        if as_place:
            for r in rows[begin:f+51]:
                r['command_roles'] = ['object', 'destination']
        off_path = data.get('off_path')
        try:
            if off_path and 'steps' in off_path:
                shift_rows(rows[begin:f+51], off_path)
            sample = self.ds[index]
            assert payload.reads == 1
            used = None
            if getattr(self.ds, 'cut_pauses', False):
                used = pauses.cut(sample, rows, f, self.ds.normalization())
            if as_place:  # From the lift on a place goes another way: not taught.
                sample['task'] = 'place'
                phases = [rows[f + i].get('phase') for i in (range(len(sample['action_is_pad'])) if used is None else used)]
                sample['action_is_pad'] |= torch.from_numpy(np.maximum.accumulate([p not in BEFORE_LIFT for p in phases]))
            if 'target_mask' in req:
                sample['target_mask'] = torch.from_numpy(np.unpackbits(np.frombuffer(data['target_mask'], np.uint8)).reshape(240, 320).astype(bool))
                if 'seen' in req:  # Every window has the same entries, or they would not form a batch.
                    shown = data.get('goal_mask')
                    sample['goal_mask'] = torch.from_numpy(np.unpackbits(np.frombuffer(shown, np.uint8)).reshape(240, 320).astype(bool)) if shown else torch.zeros(240, 320, dtype=torch.bool)
                    sample['has_goal'] = torch.tensor(shown is not None)
            if (first := getattr(self.ds, 'blind_grasps', None)) is not None:
                leave_out_the_roll(sample, req['frames'][0] < first.get(ep['recording_id'], 0), self.ds.normalization())
            if (untaught := getattr(self.ds, 'untaught_moments', None)) and (spans := untaught.get('/'.join(Path(ep['dense_recording']).parts[-2:]))):
                # Steps that begin inside one of these spans of seconds are not taught; the rest of the window is.
                times = np.array([rows[f + i]['elapsed'] for i in (range(len(sample['action_is_pad'])) if used is None else used)])
                for start, end in spans:
                    sample['action_is_pad'] |= torch.from_numpy((times >= start - 1e-3) & (times <= end + 1e-3))
        finally:
            rows[begin:f+51] = original
            self.ds.wrist_rgb_provider = saved
        return dict(slot=slot, ordinal=ordinal, index=index, pile_id=pile_id, sample=sample, last=last, off_path=off_path,
                    accounting=data['accounting'], telemetry=data['telemetry'])


class NativeRolling:
    """``workers`` render processes fill a queue of up to ``ahead`` ready windows while the model trains.

    ``off_path`` is the chance that a window is turned into a derived example (see ``so101.off_path``). A window
    that does not allow it is used as recorded, and the reason is counted.
    """

    def __init__(self, snapshot, dataset, log, make_dataset, *, workers=3, ahead=96, renderer=None, off_path=0., follow=True, restart_bytes=None):
        """Without ``follow`` the view stays the one it began with. A view takes minutes to open and briefly the room of two."""
        self.off_path, self.follow = off_path, follow
        self.workers = workers
        self.store = snapshot.store
        self.make_dataset = make_dataset
        self.cursor = log['pile_consumed_cursor']
        self.tokens = itertools.count(1)
        self.lock = threading.Lock()
        self.pool = DenseRenderPool(nslots=workers, catalog=snapshot.root, renderer=renderer, restart_bytes=restart_bytes)
        self.bridge = DatasetBridge(dataset, self.pool)
        self.background = ThreadPoolExecutor(1, thread_name_prefix='view')
        self.arriving = self.refresh_error = None
        self.bind(snapshot, dataset)
        if log['steps']:
            plan = adopt(log['ready_checkpoint_plan'], snapshot)
            require(plan['step'] == log['steps'][-1]['step'], 'cursor/optimizer step mismatch')
        else:
            plan = None  # A new run starts at the first pass.
        self.q = RollingResident(snapshot, plan, capacity=ahead, produce=self.produce, lanes=workers)
        self.checkpoint_plan = plan or self.q.checkpoint()

    def bind(self, s, ds):
        """Use this view. Render workers keep running; each request names the view it comes from."""
        self.indices = {}
        for ix, (ei, f) in enumerate(ds.samples):
            src, e, _ = ds.episodes[ei]
            k = e['recording_sha256'] + ':' + str(ds.first_frames[ix])
            _, t, seg, off, _ = s.data[k]
            require(str(src) == seg and f == off and t == e['task'], 'native dataset binding mismatch')
            self.indices[k] = ix
        require(len(self.indices) == len(s.data) == len(ds.samples), 'native population mismatch')
        self.bridge.ds, self.bridge.catalog = ds, str(s.root)

    def produce(self, s, k):
        # Single-worker executors have a stable lane-N prefix. Only tensor assembly mutates dataset rows/provider.
        slot = int(threading.current_thread().name.split('_')[0].removeprefix('lane-'))
        i = self.indices[k]
        pile, t, src, f, _ = s.data[k]
        seed = keyed(61000, VERSION, self.q.epoch, k) & 0xffffffff
        token = next(self.tokens)
        begin = time.monotonic()
        chance = keyed(61000, 'off-path', self.q.epoch, k)  # Repeatable, and another one in every pass.
        self.bridge.submit(slot, token, i, pile, seed, chance if chance / 2 ** 64 < self.off_path else None, f"{self.q.epoch}:{k.split(':')[0]}")
        while not self.pool.poll_ready(slot):
            if time.monotonic() > begin + 360:
                raise TimeoutError((slot, k))
            time.sleep(.001)
        with self.lock:
            p = self.bridge.receive(slot, timeout=10)
        require(deep_bytes(p) <= 2*1024**2, 'rendered packet exceeds reservation')
        p.update(window_id=k, recording=s.segments[src][0]['recording_id'], source_frame_start=int(k.split(':')[1]), sparse_task=t,
                 sparse_pass=self.q.epoch, execution_lane=slot, worker_seed=seed, sampler=VERSION, revision=s.revision,
                 producer_token=token, enqueued_monotonic=begin, ready_monotonic=time.monotonic())
        return p

    def _open(self, revision):
        new = Snapshot(self.store, revision=revision)
        require(same_terms(new.view, self.q.snap.view), 'new view changes the evaluation set or normalization')
        return new, self.make_dataset(new.root)

    def refresh(self):
        """Adopt a newly published view. It is opened in the background, so training does not wait for it.

        A view that cannot be opened is reported in every step's log row and
        training continues on the present one until another view is published.
        """
        if not self.follow:
            return
        revision = current(self.store)
        if self.arriving is None:
            if revision not in (self.q.snap.revision, self.refresh_error and self.refresh_error['revision']):
                self.arriving = revision, self.background.submit(self._open, revision)
            return
        wanted, future = self.arriving
        if not future.done():
            return
        self.arriving = None
        if error := future.exception():
            self.refresh_error = dict(revision=wanted, error=f'{type(error).__name__}: {error}')
            print('view_refresh_failure', json.dumps(self.refresh_error), flush=True)
            return
        new, dataset = future.result()
        before = len(self.q.snap.segments)
        self.q.refresh(new)
        self.bind(new, dataset)
        for k, packet in self.q.ready.items():
            packet.update(revision=new.revision, index=self.indices[k])
        self.refresh_error = None
        print('view_refreshed', json.dumps(dict(revision=new.revision, segments_before=before, segments=len(new.segments), step=self.q.last_step)), flush=True)

    def get_batch(self, n):
        require(n == 32, 'physical batch 32 required')
        begin = time.monotonic()
        self.refresh()
        if not self.q.todo:
            self.q.next_pass()  # Keep rendering across the boundary; unused windows are carried.
        pairs = self.q.take()
        while pairs is None:
            if not self.q.next_pass():
                time.sleep(5)
                self.refresh()
            pairs = self.q.take()
        packets = [p for _, p in pairs]
        s = self.q.snap
        require(len(set.union(*(s.intervals(k) for k, _ in pairs))) == 32*50, 'overlapping optimizer windows')
        batch = default_collate([p['sample'] for p in packets])
        require(tuple(batch['images'].shape) == (32, 1, 3, 240, 320) and tuple(batch['actions'].shape) == (32, 50, 6)
                and tuple(batch['history_state'].shape) == (32, 4, 6), 'tensor shape mismatch')
        batch['images'] = batch['images'].float().div_(255)
        stats = dict(queue_wait_s=time.monotonic()-begin, execution_lanes=self.workers, windows_ready=len(self.q.ready), revision=s.revision, view_refresh_error=self.refresh_error, normalization_warnings=s.view.report.get('normalization_warnings', []), intake=s.view.report['summary'],
                     coverage_obligations=len(self.q.expected), sampler=VERSION, **({'off_path': off_path_counts(packets)} if self.off_path else {}), **quotas(p['sparse_task'] for p in packets))
        info = [{**{k: v for k, v in p.items() if k not in ('sample', 'accounting', 'last')}, 'ordinal': self.cursor+j}
                for j, p in enumerate(packets)]
        lasts, counts = [p['last'] for p in packets], [p['accounting'] for p in packets]
        combined = {k: sum((v[k] for v in counts), []) if k == 'recording_ids' else sum(v[k] for v in counts) for k in counts[0]}
        return batch, lasts[-1], combined, {**info[-1], **stats}, info, lasts

    def committed(self, n):
        require(n == 32, 'physical batch mismatch')
        self.checkpoint_plan = self.q.commit(self.q.last_step+1)
        self.cursor += n
        return self.cursor

    def close(self):
        self.background.shutdown(wait=True, cancel_futures=True)
        self.q.close()
        self.pool.close()
