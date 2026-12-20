"""CPU scheduler, independent of trainer/rendering. Journals contain metadata, never pixels.

One instance per already alias-disjoint SparsePass. Caller binds pass and source identity
and atomically stores ledger with model/optimizer/RNG on successful batch commit.
Unrenderable quota surplus remains metadata; never populate a queue with surplus PUSH.
"""
from collections import Counter, defaultdict
from itertools import chain
import hashlib
import json

TASKS = ('view', 'grasp', 'place', 'push')


class ResidentQuota:
    def __init__(self, windows, binding, epoch, start, resume=None):
        # windows maps immutable dataset index to (pile hash, task); sourced only from SparsePass.select.
        self.windows = dict(windows)
        if any(t not in TASKS for p, t in self.windows.values()):
            raise ValueError('unknown task')
        self.key = hashlib.sha256(json.dumps([binding, epoch, start, sorted(self.windows.items())], separators=(',', ':')).encode()).hexdigest()
        self.start = start
        self.committed = []
        if resume is not None:
            if resume['key'] != self.key or resume['cursor'] != start + len(resume['ids']):
                raise ValueError('wrong pass or cursor')
            self.committed = list(resume['ids'])
            if len(set(self.committed)) != len(self.committed) or len(self.committed) % 32:
                raise ValueError('invalid committed prefix')
            for k in range(0, len(self.committed), 32):
                if Counter(self.windows[i][1] for i in self.committed[k:k+32]) != dict.fromkeys(TASKS, 8):
                    raise ValueError('invalid committed batch')
        self.todo = defaultdict(lambda: defaultdict(list))
        old = set(self.committed)
        for i, (p, t) in sorted(self.windows.items(), reverse=True):
            if i not in old:
                self.todo[p][t].append(i)
        self.remaining = Counter(t for i, (_, t) in self.windows.items() if i not in old)
        self.piles = [None] * 4
        self.pending = {}
        self.ready = defaultdict(list)
        self.tokens = 0
        self.loads = 0
        self.peak = 0

    def issue(self, slot):
        if not 0 <= slot < 4 or slot in self.pending:
            raise ValueError('invalid or busy slot')
        if min(self.remaining[t] for t in TASKS) < 8:
            return None
        used = Counter({t:len(ids) for t, ids in self.ready.items()})
        used.update(self.windows[i][1] for _,i in self.pending.values())
        def useful(p):
            return [t for t in TASKS if p is not None and self.todo[p][t] and used[t] < 8]
        pile = self.piles[slot]
        if not useful(pile):
            candidates = [p for p in self.todo if p not in self.piles and useful(p)]
            if not candidates:
                return None
            def score(p):
                # Prefer scarce command coverage and enough consecutive useful examples to amortize a bind.
                return sum(min(8-used[t],len(self.todo[p][t])) / self.remaining[t] for t in useful(p))
            pile = max(sorted(candidates), key=score)
            self.piles[slot] = pile
            self.loads += 1
        task = min(useful(pile), key=lambda t:(self.remaining[t],used[t],t))
        idx = self.todo[pile][task].pop()
        self.tokens += 1
        ticket=(self.tokens,idx)
        self.pending[slot]=ticket
        self.peak=max(self.peak,sum(map(len,self.ready.values()))+len(self.pending))
        return ticket

    def complete(self, slot, ticket):
        if self.pending.get(slot) != ticket:
            raise ValueError('stale or foreign completion')
        del self.pending[slot]
        idx=ticket[1]
        self.ready[self.windows[idx][1]].append(idx)

    def batch(self):
        if not all(len(self.ready[t]) == 8 for t in TASKS):
            return None
        return list(chain.from_iterable(self.ready[t] for t in TASKS))

    def commit(self, ids):
        if ids is None or ids != self.batch() or self.pending:
            raise ValueError('cannot commit incomplete batch')
        self.committed.extend(ids)
        self.ready.clear()
        self.remaining.subtract(dict.fromkeys(TASKS, 8))
        return self.ledger()

    def ledger(self):
        return {'key':self.key, 'ids':self.committed.copy(), 'cursor':self.start+len(self.committed)}
