"""Continuous production policy. Never use attempted/preflight counts as successes."""
ORDER = ('place', 'grasp', 'push')  # VIEW generation is explicitly disabled.
VERSION = 'no-view-grounded-deficit-v1'


def choose_task(progress):
    counts = progress['counts']
    grounded = {k:int(counts[k]['grounded_behavior_success']) for k in ('view', *ORDER)}
    confirmed = {k:int(counts[k]['behavior_success']) for k in grounded}
    if any(not 0 <= grounded[k] <= confirmed[k] for k in grounded):
        raise ValueError('inconsistent success counters')
    target = max(grounded.values())
    # Do not keep launching likely successes for a class already covered by its
    # verification backlog. Pending is a scheduling reservation, never a grade.
    pending = dict.fromkeys(ORDER, 0)
    for r in progress['attempt_manifests']:
        k = r['command']
        if k in pending and r['status']=='recorded' and r['original_behavior_success'] and not r['replay_energy_checked']:
            pending[k] += 1
    available = [k for k in ORDER if grounded[k] + pending[k] < target]
    selected = min(available, key=lambda k:(grounded[k], confirmed[k], ORDER.index(k))) if available else None
    return selected, dict(policy=VERSION, grounded=grounded, confirmed=confirmed, pending_reservations=pending,
                          target=target, selected=selected, view_generation=False)
