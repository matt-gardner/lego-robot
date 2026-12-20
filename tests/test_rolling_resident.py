from collections import Counter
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
        for d in l.drains:assert d['expected']==d['queued']
        l.refresh(new);assert set(l.expected)==set(new.data)
        cp=l.checkpoint()
    finally:l.close()
    # A model save at the refresh boundary: restore new revision, replay only debt.
    l=RollingResident(new,cp,capacity=32)
    try:
        while l.take():l.commit(l.last_step+1)
        assert len(l.used)==len(set(l.used))==96 and set(l.used)==set(new.data)
        for d in l.drains:assert d['expected']==d['queued']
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


def test_partial_pile_keeps_its_slot_at_refresh_and_restart():
    old=snap(530);new=snap(570,'b');l=RollingResident(old,capacity=32)
    try:
        l.take();cp=l.commit(1);leases={d['slot']:d['pile'] for d in cp['active_leases']};assert leases
        l.refresh(new);assert all(l.leases[s][0]==p for s,p in leases.items());cp=l.checkpoint()
    finally:l.close()
    r=RollingResident(new,cp)
    try:assert all(r.leases[s][0]==p for s,p in leases.items())
    finally:r.close()


def test_reject_rebound_identity_and_corrupt_checkpoint():
    l=RollingResident(snap(40));s=snap(39,'b')
    try:
        with pytest.raises(ValueError,match='superseded'):l.refresh(s)
        cp=l.checkpoint();cp['step']+=1
        with pytest.raises(ValueError,match='checkpoint/revision'):RollingResident(l.snap,cp)
    finally:l.close()
