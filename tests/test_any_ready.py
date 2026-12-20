from collections import Counter
import random
from so101.control_model.resident_any_ready import AnyReady, quotas


def test_any32_without_rare_command_and_surplus_survives():
    windows={i:(f'p{i//6}', 'view' if i in (0,7) else 'push') for i in range(116)}
    q=AnyReady(windows,'test',0,1533);seen=set();rng=random.Random(44);n=0
    for _ in range(1000):
        for slot in range(4):
            if slot not in q.pending:q.issue(slot)
        if q.pending:
            slot=rng.choice(list(q.pending));q.complete(slot,q.pending[slot])
        if n==0 and len(q.ready)<38:continue
        ids=q.batch()
        if ids:
            available=Counter(windows[i][1] for i in q.ready);counts=Counter(windows[i][1] for i in ids);assert all(counts[t]>=min(8,num) for t,num in available.items());metrics=quotas(windows[i][1] for i in ids);assert metrics['batch_quota_misses']==32-sum(min(8,num) for num in counts.values());assert metrics['batch_quota_misses']>=16
            extras=set(q.ready)-set(ids);assert not seen.intersection(ids);seen.update(ids);ledger=q.commit(ids);assert set(q.ready)==extras;n+=1
            if n==1:
                assert extras; q=AnyReady(windows,'test',0,1533,ledger);assert not q.ready and not q.pending
        if q.left<32:break
    assert n==3 and len(seen)==96 and q.peak<=40


def test_ready_32_never_waits_for_outstanding_scarce_command():
    windows={i:(f'p{i//10}', 'place' if i==0 else 'grasp') for i in range(100)};q=AnyReady(windows,'test',7,0)
    hold=None
    for _ in range(200):
        for slot in range(4):
            if slot not in q.pending:q.issue(slot)
        for slot,ticket in list(q.pending.items()):
            if windows[ticket[1]][1]=='place':hold=slot
            elif slot!=hold:q.complete(slot,ticket)
        if q.batch() is not None:break
    assert hold in q.pending and len(q.batch())==32;assert quotas(windows[i][1] for i in q.batch())['batch_quota_misses']==24
