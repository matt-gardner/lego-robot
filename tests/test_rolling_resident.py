from collections import Counter
import time
from types import SimpleNamespace
import pytest
from so101.control_model.rolling_resident import RollingResident


def snap(count,rev='a',stride=50):
    s=SimpleNamespace(pin={'revision':rev},norm='scaler',held='test',data={})
    for i in range(count):
        n=i%6;frame=i//6*stride;k=f'h{n}:{frame}';s.data[k]=(f'p{n}',('view','place','grasp','push')[i//6%4],f'seg{n}',frame,i)
    def intervals(k):
        h,f=k.split(':');return {(h,i) for i in range(int(f),int(f)+50)}
    s.intervals=intervals;s.payload=lambda k:(s.data[k],k);return s


def test_arrival_after_queue_and_model_crash():
    old=snap(55);new=snap(96,'b');l=RollingResident(old,capacity=32)
    try:
        initial=l.checkpoint();batch=l.take();assert len(batch)==32
        with pytest.raises(ValueError):l.refresh(new)
        with pytest.raises(ValueError):l.checkpoint()
    finally:l.close()
    # Model not persisted: no issued or enqueued example became committed.
    l=RollingResident(old,initial,capacity=32)
    try:
        first=[k for k,_ in l.take()];cp=l.commit(1);assert cp['committed']==first
        assert l.take() is None and len(l.ready)==23
        l.refresh(new);assert set(l.expected)==set(new.data)
        cp=l.checkpoint()
    finally:l.close()
    # A model save at the refresh boundary: restore new revision, replay only debt.
    l=RollingResident(new,cp,capacity=32)
    try:
        while l.take():l.commit(l.last_step+1)
        assert len(l.used)==len(set(l.used))==96 and set(l.used)==set(new.data)
    finally:l.close()


def test_tail_waits_or_rolls_without_alias_overlap():
    tiny=RollingResident(snap(7))
    try:
        assert tiny.take() is None and not tiny.next_pass();assert len(tiny.ready)==7 and not tiny.used
    finally:tiny.close()
    l=RollingResident(snap(140,stride=25))
    try:
        while l.take():l.commit(l.last_step+1)
        tail=set(l.ready);assert 0<len(tail)<32;assert l.next_pass();assert set(l.carried)==tail
        # All prior obligations reserved throughout; no repeated transition in a round.
        keys=[key for k in l.expected for key in l.snap.intervals(k)];assert len(keys)==len(set(keys));assert tail<=set(l.expected)
        while l.take():l.commit(l.last_step+1)
        assert tail<=set(l.used)|set(l.carried) and len(l.used)==len(set(l.used))
    finally:l.close()


def test_every_window_of_a_pass_is_used_once_across_a_restart():
    old=snap(530);l=RollingResident(old,capacity=64)
    try:
        l.take();cp=l.commit(1)
    finally:l.close()
    r=RollingResident(old,cp,capacity=64)
    try:
        assert r.expected==l.expected and r.used==l.used
        while r.take():r.commit(r.last_step+1)
        assert set(r.used)|set(r.ready)==set(r.expected) and len(r.used)==len(set(r.used))
    finally:r.close()


def segment(length,name='s',task='view',shared=None):
    return {f'{name}:{f}':((task,task,name,f,f),{(shared or name,i) for i in range(f,f+50)}) for f in range(length-50)}


def joined(*segments):
    rows={k:v for s in segments for k,v in s.items()}
    s=SimpleNamespace(pin={'revision':'a'},norm='scaler',held='test',data={k:v[0] for k,v in rows.items()},intervals=lambda k:rows[k][1]);s.payload=lambda k:k;return s


def passes(s,count):
    q=RollingResident(s)
    try:
        for q.epoch in range(count):
            q.expected,q.used,q.universe=[],[],{};q.extend(s);yield list(q.expected)
    finally:q.close()


def test_packing_is_tight_mostly_and_reaches_every_start():
    s=joined(segment(207));seen=Counter();sizes=Counter()
    for plan in passes(s,100):
        starts=sorted(int(k.split(':')[1]) for k in plan);assert all(b-a>=50 for a,b in zip(starts,starts[1:]))
        seen.update(starts);sizes[len(starts)]+=1
    assert set(sizes)=={3,4} and sizes[4]>=50 and set(seen)==set(range(157))


def test_recordings_with_the_same_motion_take_turns():
    s=joined(segment(160,'a','grasp','m'),segment(160,'b','place','m'));used=Counter()
    for plan in passes(s,60):
        assert len({k.split(':')[0] for k in plan})>=1 and len(set.union(*(s.intervals(k) for k in plan)))==50*len(plan)
        used.update(k.split(':')[0] for k in plan)
    assert min(used['a'],used['b'])>40


def test_commands_stay_mixed_and_rendering_continues_without_take():
    s=joined(*(segment(2000,f'{t}{i}',t) for t,n in (('push',6),('view',2),('grasp',3),('place',4)) for i in range(n)))
    l=RollingResident(s,capacity=96)
    def fill():
        deadline=time.monotonic()+5
        while len(l.ready)<96 and time.monotonic()<deadline:time.sleep(.01)
        assert len(l.ready)==96
    try:
        l._advance();fill()  # Which windows a batch taken earlier finds ready depends on thread timing.
        first=l.take();mix=Counter(s.data[k][1] for k,_ in first);assert len(mix)==4 and max(mix.values())<=16
        fill()
        l.commit(1)
    finally:l.close()


def test_lane_failure_reaches_the_training_thread():
    def fail(s,k):raise RuntimeError('render failed')
    l=RollingResident(snap(96),produce=fail)
    try:
        with pytest.raises(RuntimeError,match='render failed'):l.take()
    finally:l.close()


def test_next_pass_keeps_unused_windows_ready():
    l=RollingResident(snap(140,stride=25),capacity=96)
    try:
        l.take();l.commit(1)
        while l.todo:l._advance();time.sleep(.001)
        kept={k for k in l.expected if k not in l.used};assert len(kept)>32 and l.next_pass()
        assert kept<=l.ready.keys() and kept<=set(l.expected)
        while not kept<=set(l.used):
            assert l.take();l.commit(l.last_step+1)
    finally:l.close()


def test_reject_rebound_identity_and_corrupt_checkpoint():
    l=RollingResident(snap(40));s=snap(39,'b')
    try:
        with pytest.raises(ValueError,match='superseded'):l.refresh(s)
        cp=l.checkpoint();cp['step']+=1
        with pytest.raises(ValueError,match='checkpoint/revision'):RollingResident(l.snap,cp)
    finally:l.close()
