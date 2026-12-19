"""Pure renderer dispatch plan; input indexes refer only to an already-selected batch.

Does not select/order optimizer samples, render, buffer or submit requests. Caller
must reconstruct results by the original index. Each lane still owns one scene.
"""
from collections import defaultdict


def plan_scene_groups(keys, resident=(None,)*4, *, following=()):
    """Return per-lane lists of original positions, predicted opens and end keys.

    Keys are (pile SHA, static signature) when known, not a task/recording ID.
    `following` is optional metadata about a *fixed* next batch, never its frames.
    Prefer cold groups useful again at the end, but never render them twice.
    Heuristic weights give priority to balancing cold opens, then sample count.
    """
    if not resident or len(set(k for k in resident if k is not None))!=sum(k is not None for k in resident):
        raise ValueError('distinct resident keys or None required')
    groups=defaultdict(list)
    for i,k in enumerate(keys):
        if k is None: raise ValueError('invalid scene key')
        groups[k].append(i)
    n=len(resident);lanes=[[] for _ in resident];load=[0]*n;opens=0;end=list(resident)
    def assign(l,k):
        nonlocal opens
        cold=end[l]!=k;opens+=int(cold);load[l]+=int(cold)*16+len(groups[k]);lanes[l].extend(groups[k]);end[l]=k
    for l,k in enumerate(resident):
        if k in groups: assign(l,k)
    # group insertion order is determined by optimizer's immutable batch, not a set/hash iteration.
    pending=[k for k in groups if k not in resident];future=set(following)
    tail=[k for k in pending if k in future][:n]
    for k in sorted((k for k in pending if k not in tail),key=lambda k:-len(groups[k])):
        assign(min(range(n),key=lambda l:(load[l],l)),k)
    for l,k in zip(sorted(range(n),key=lambda l:(load[l],l)),sorted(tail,key=lambda k:-len(groups[k]))):assign(l,k)
    return lanes,opens,end
