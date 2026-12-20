from collections import Counter
import random
import pytest
from so101.control_model.resident_quota import ResidentQuota,TASKS


def test_rotates_four_workers_discards_speculation_and_resumes():
    windows={i:(f'p{i//3}', TASKS[i%4]) for i in range(125)}
    start=1533; s=ResidentQuota(windows,'test',13,start); rng=random.Random(9); seen=set(); ledger=s.ledger(); crashed=False
    for _ in range(1000):
        for slot in range(4):
            if slot not in s.pending: s.issue(slot)
        if not s.pending:break
        assert len(set(p for p in s.piles if p is not None))==sum(p is not None for p in s.piles)
        slot=rng.choice(list(s.pending)); token=s.pending[slot]; s.complete(slot,token)
        with pytest.raises(ValueError):s.complete(slot,token)
        if seen and not crashed and sum(map(len,s.ready.values()))>=4:
            # Partly prepared, no update yet: recover only the last committed checkpoint.
            assert s.pending and s.ledger()==ledger
            s=ResidentQuota(windows,'test',13,start,ledger); crashed=True; continue
        ids=s.batch()
        if ids:
            assert not seen.intersection(ids);seen.update(ids);assert Counter(windows[i][1] for i in ids)==dict.fromkeys(TASKS,8)
            ledger=s.commit(ids); assert ledger['cursor']==start+len(seen)
        assert s.peak<=32
    assert crashed and len(seen)==96
    for bad in [{**ledger,'cursor':start}, {**ledger,'ids':ledger['ids'][:32]*3}]:
        with pytest.raises(ValueError):ResidentQuota(windows,'test',13,start,bad)
    with pytest.raises(ValueError):ResidentQuota(windows,'changed',13,start,ledger)
