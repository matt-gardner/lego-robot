"""Checkpoint-boundary rolling sparse tape loader. Never edits the live signed-v3 job.

A checkpoint pairs optimizer state with checkpoint() output from the *same* commit.
On recovery regenerate all undurable payloads, never infer consumption from issue,
enqueue, file mtime, or a separately written cursor. Pass tail waits for additions.
"""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from contextlib import contextmanager
import hashlib
from pathlib import Path
import random
import threading
from so101.sft_view import SftView, canonical_digest, current
from .sparse_windows import WindowIntervals
from .view_rows import RowReader, Rows, view_table


def require(v, why):
    if not v:raise ValueError(why)


digest = canonical_digest


class Snapshot:
    """Every eligible window of one SFT view, keyed by source recording and first frame."""
    def __init__(self,store,*,revision=None):
        self.store=Path(store);self.revision=current(self.store) if revision is None else revision
        require(len(self.revision)==64 and all(c in '0123456789abcdef' for c in self.revision),'invalid revision')
        self.root=self.store/'revisions'/self.revision;self.view=SftView(self.root);self.pin={'revision':self.revision}
        report=self.view.report;self.norm=canonical_digest(report['normalization']);self.held=canonical_digest([self.view.held_digest,report['reserved_entries']]);self.data={};self.segments={};windows={};index=0
        table=view_table(self.view);reader=RowReader(self.view)
        for key in report['train_segments']:
            known=table['segments'][key];md=known['episode'];self.segments[key]=md,Rows(reader,key,known['length']);spec=report['segments'][key]
            for offset,frame in zip(spec['offsets'],known['frames'],strict=True):
                k=md['recording_sha256']+':'+str(frame);require(k not in self.data,'duplicate canonical window ID')
                self.data[k]=(report['recordings'][md['recording_id']]['pile_sha256'],md['task'],key,offset,index);windows[k]=(spec['trajectory'],frame);index+=1
        self.windows=WindowIntervals(self.view,windows,table['joined'])

    def intervals(self,k):return self.windows.intervals(k)

    def payload(self,k):
        pile,task,src,f,_=self.data[k];md,rows=self.segments[src];return dict(window_id=k,pile=pile,task=task,source=src,offset=f,recording=md['recording_id'],history=rows[f-3:f+1],trajectory=rows[f:f+51])


def same_terms(a,b):
    return a.held_digest==b.held_digest and all(a.report[k]==b.report[k] for k in ('normalization','reserved_entries'))


def adopt(checkpoint,snapshot):
    """Carry sampler progress from the revision a view replaced. Window IDs name source recordings, so they survive."""
    plan=dict(checkpoint);checksum=plan.pop('sha256');require(digest(plan)==checksum,'corrupt sampler checkpoint')
    if plan['pin']==snapshot.pin:return checkpoint
    revision=plan['pin']['revision'];earlier=snapshot.store/'revisions'/revision
    # An earlier view of this store with the same evaluation set and scaler, or a dataset from before the store.
    related=earlier.is_dir() and same_terms(SftView(earlier),snapshot.view)
    require(related or revision in snapshot.view.report['replaces']['revisions'],'sampler checkpoint belongs to an unrelated dataset')
    require(set(plan['expected'])|{k for _,k in plan['historical_debt']}<=snapshot.data.keys(),'view lost windows the checkpoint reserved')
    plan['pin']=snapshot.pin;return dict(**plan,sha256=digest(plan))


class RollingResident:
    """Pass planner and ready queue over render lanes. `take` leases, `commit` alone advances.

    A pass is a set of windows that share no recorded interval. It is rendered in
    an order that keeps the four commands mixed in proportion to what is left, so
    any lane takes the next window whatever pile it belongs to. No window of a
    pass is dropped: what a batch does not use stays ready for a later one.

    `refresh` only at an optimizer boundary; it waits for submitted jobs. `produce(snapshot,id)` may supply the
    runtime's render/sample bridge; the default returns signed timeline rows.
    """

    def __init__(self, snapshot, checkpoint=None, *, capacity=40, produce=None, lanes=4):
        require(capacity >= 32, 'queue cannot hold a physical batch')
        self.snap, self.capacity, self.lanes = snapshot, capacity, lanes
        self.produce = produce or (lambda s, k: s.payload(k))
        self.jobs, self.ready, self.universe, self.held = {}, {}, {}, {}
        self.staged = self.previous_round = None
        self.debt, self.repaid, self.carried, self.expected, self.used = [], [], [], [], []
        self.last_step = self.epoch = 0
        self.closed = self.paused = False
        self.lock = threading.RLock()
        if checkpoint:
            cp = dict(checkpoint)
            checksum = cp.pop('sha256')
            require(digest(cp) == checksum and cp['version'] == 1 and snapshot.pin == cp['pin'], 'checkpoint/revision mismatch')
            self.epoch, self.last_step, self.previous_round = cp['epoch'], cp['step'], cp.get('previous_round')
            self.expected, self.used = list(cp['expected']), list(cp['committed'])
            self.debt, self.repaid, self.carried = (list(cp.get(k, [])) for k in ('historical_debt', 'repaid', 'carried'))
            require(len(set(self.expected)) == len(self.expected) and len(set(self.used)) == len(self.used)
                    and set(self.used) <= set(self.expected), 'invalid checkpoint membership')
        self.executors = [ThreadPoolExecutor(1, thread_name_prefix=f'lane-{i}') for i in range(lanes)]
        self.extend(snapshot)

    @staticmethod
    def identity(s, k):
        return s.data[k][:4]

    def _chance(self, *items):
        """Repeatable random numbers for this pass."""
        return random.Random(hashlib.sha256(':'.join(map(str, (self.epoch, *items))).encode()).digest())

    def _windows(self, starts, segment):
        """Non-overlapping starts from one segment.

        Every other pass takes the largest number that fits, with the spare
        frames spread at random. The passes between step the first start through
        the first 50 frames, which can cost a window but reaches every start
        within 100 passes.
        """
        rng = self._chance('windows', segment)
        turn = self.epoch + int(hashlib.sha256(segment.encode()).hexdigest(), 16) % 100
        frames = sorted(starts)
        early = []
        for f in frames:
            if not early or f >= early[-1] + 50:
                early.append(f)
        if turn % 2:
            first = [f for f in frames if f < frames[0] + 50]
            chosen = [first[turn // 2 * 17 % 50 % len(first)]]
            for f in frames:
                if f >= chosen[-1] + 50:
                    chosen.append(f)
        else:
            late = []
            for f in reversed(frames):
                if not late or f <= late[-1] - 50:
                    late.append(f)
            chosen = []
            for low, high in zip(early, reversed(late), strict=True):
                low = max(low, chosen[-1] + 50) if chosen else low
                chosen.append(rng.choice([f for f in frames if low <= f <= high]))
        return [starts[f] for f in chosen]

    def extend(self, s):
        """Add every compatible new window of ``s`` to this pass, keeping all windows it already reserved."""
        require(self.staged is None and not self.jobs, 'cannot refresh with unsettled optimizer/render transactions')
        require(self.snap.norm == s.norm and self.snap.held == s.held, 'normalization or independent cohort changed')
        require(all(k in s.data and self.identity(s, k) == v for k, v in self.universe.items()), 'superseded or changed source identity')
        occupied = set()
        for k in self.expected:
            keys = s.intervals(k)
            require(len(keys) == 50 and not occupied & keys, 'new alias conflicts with checkpoint reservations')
            occupied |= keys

        def reserve(k):
            keys = s.intervals(k)
            if len(keys) == 50 and not occupied & keys:
                self.expected.append(k)
                occupied.update(keys)

        priority = {k for _, k in self.debt}
        require(priority <= s.data.keys(), 'unresolved historical window identity')
        for k in sorted(priority - set(self.expected)):
            reserve(k)
        segments = defaultdict(dict)
        for k, (_, _, segment, _, _) in s.data.items():
            if k not in self.universe:
                segments[segment][int(k.rsplit(':', 1)[1])] = k
        # Recordings can share motion, for example a grasp and a place with the same pickup.
        # A new order every pass lets each of them supply the shared part in turn.
        for segment in sorted(segments, key=lambda x: self._chance('order', x).random()):
            free = {f: k for f, k in segments[segment].items() if not occupied & s.intervals(k)}
            if free:
                for k in self._windows(free, segment):
                    reserve(k)
        self.snap, self.universe = s, {k: self.identity(s, k) for k in s.data}
        self._queue()

    def _queue(self):
        """Order unrendered windows so every stretch of the queue has the commands in their overall proportion."""
        done = set(self.used) | self.ready.keys()
        by_task = defaultdict(list)
        for k in self.expected:
            if k not in done:
                by_task[self.snap.data[k][1]].append(k)
        placed = []
        for task, keys in by_task.items():
            # Neighbours in a command share a pile, so a pile is not switched for every window.
            keys.sort(key=lambda k: (self._chance('pile', self.snap.data[k][0]).random(), k))
            placed += [((i + .5) / len(keys), task, k) for i, k in enumerate(keys)]
        self.todo = [k for *_, k in sorted(placed, reverse=True)]

    def _next(self, lane):
        """The next window, or one close behind it from the recording this lane already holds."""
        pick = next((i for i in range(1, min(len(self.todo), 48) + 1) if self.snap.data[self.todo[-i]][2] == self.held.get(lane)), 1)
        k = self.todo.pop(-pick)
        self.held[lane] = self.snap.data[k][2]
        return k

    def _advance(self, finished=None):
        """Move finished windows to the queue and start more. Lanes call this too, so rendering continues while the model trains."""
        with self.lock:
            for lane, (k, future) in list(self.jobs.items()):
                # A lane leaves a failure in place for the training thread to raise.
                if future.done() and (finished is None or future.exception() is None):
                    self.ready[k] = future.result()
                    del self.jobs[lane]
            for lane in range(self.lanes):
                if self.todo and not self.paused and lane not in self.jobs and len(self.ready) + len(self.jobs) < self.capacity:
                    k = self._next(lane)
                    future = self.executors[lane].submit(self.produce, self.snap, k)
                    self.jobs[lane] = k, future
                    future.add_done_callback(self._advance)
            return [future for _, future in self.jobs.values()]

    def take(self):
        """Lease 32 ready windows, aiming at eight per command. None when the pass cannot fill a batch.

        A command with too few windows for eight in every remaining batch is
        spread over those batches; other ready windows fill its places.
        """
        require(self.staged is None, 'uncommitted batch')
        while True:
            running = self._advance()
            if len(self.ready) >= 32:
                break
            if running:
                wait(running, return_when=FIRST_COMPLETED)
            elif not self.todo:
                return None  # Durable tail, retry after refresh.
        with self.lock:
            return self._lease()

    def _lease(self):
        task = lambda k: self.snap.data[k][1]
        used = set(self.used)
        left = Counter(task(k) for k in self.expected if k not in used)
        even = {t: -(-32 * n // left.total()) for t, n in left.items()}
        # Within a command, windows carried from the last pass go first.
        carried = [k for k in self.carried if k in self.ready]
        waiting = carried + [k for k in self.ready if k not in set(carried)]
        chosen, counts = [], Counter()
        for limit in ({t: min(8, n) for t, n in even.items()}, even, dict.fromkeys(left, 32)):
            for k in waiting:
                if len(chosen) < 32 and counts[task(k)] < limit[task(k)] and k not in chosen:
                    chosen.append(k)
                    counts[task(k)] += 1
        self.staged = chosen
        return [(k, self.ready[k]) for k in self.staged]

    def commit(self, step):
        require(self.staged is not None and step == self.last_step + 1, 'optimizer transaction mismatch')
        self.last_step = step
        self.used.extend(self.staged)
        with self.lock:
            for k in self.staged:
                del self.ready[k]
        for k in self.staged:
            if k in self.carried:
                self.carried.remove(k)
            owed = next((x for x in self.debt if x[1] == k), None)
            if owed is not None:
                self.debt.remove(owed)
                self.repaid.append([*owed, step])
        self.staged = None
        return self.checkpoint()

    def checkpoint(self):
        require(self.staged is None, 'uncommitted optimizer transaction')
        cp = dict(version=1, pin=dict(self.snap.pin), epoch=self.epoch, step=self.last_step, expected=list(self.expected), committed=list(self.used),
                  historical_debt=list(self.debt), repaid=list(self.repaid), carried=list(self.carried), previous_round=self.previous_round)
        return dict(**cp, sha256=digest(cp))

    @contextmanager
    def _settled(self):
        """Finish submitted renders and start none while the plan changes."""
        self.paused = True
        try:
            while running := self._advance():
                wait(running)
            yield
        finally:
            self.paused = False

    def refresh(self, snapshot):
        require(self.staged is None, 'uncommitted optimizer transaction')
        if self.snap.pin == snapshot.pin:
            return
        # Finished windows stay ready: extend() refuses a snapshot that changes what they contain.
        with self._settled():
            self.extend(snapshot)

    def next_pass(self):
        """Plan the next pass once every window of this one is rendered. Unused windows stay ready and reserved.

        Returns False, changing nothing, when no new window fits beside them.
        """
        require(self.staged is None, 'uncommitted optimizer transaction')
        with self._settled():
            return self._plan_next()

    def _plan_next(self):
        used = set(self.used)
        outstanding = [k for k in self.expected if k not in used]
        require(not self.todo and set(self.ready) == set(outstanding), 'not a fully rendered pass')
        prior = self.checkpoint()
        saved = {k: v for k, v in self.__dict__.items() if k != 'paused'}
        self.epoch += 1
        self.previous_round = dict(epoch=saved['epoch'], step=self.last_step, checkpoint_sha256=prior['sha256'],
                                   expected=len(self.expected), committed=len(self.used), carried=list(outstanding))
        self.expected, self.carried, self.used, self.universe = list(outstanding), list(outstanding), [], {}
        self.extend(self.snap)
        if len(self.expected) < 32 or not self.todo:
            self.__dict__.update(saved)
            return False
        return True

    def close(self):
        self.paused = True
        for pool in self.executors:
            pool.shutdown(wait=True, cancel_futures=True)
        self.closed = True
