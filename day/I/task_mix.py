"""Continuous production policy. Never use attempts or pending cases as confirmed outcomes."""
VERSION = 'place-only-coordinator-release-v1'


def choose_task(progress):
    keys = ('view', 'grasp', 'place', 'push')
    counts = progress['counts']
    grounded = {k:int(counts[k]['grounded_behavior_success']) for k in keys}
    confirmed = {k:int(counts[k]['behavior_success']) for k in keys}
    if any(not 0 <= grounded[k] <= confirmed[k] for k in keys):
        raise ValueError('inconsistent success counters')
    pending = dict.fromkeys(keys, 0)
    for r in progress['attempt_manifests']:
        k = r['command']
        if k in pending and r['status']=='recorded' and r['original_behavior_success'] and not r['replay_energy_checked']:
            pending[k] += 1
    # The coordinator owns all-collector confirmed counts and explicitly releases
    # this mode. Neither local parity, pending verification nor an older numeric
    # snapshot of the global target can authorize another command.
    return 'place', dict(policy=VERSION, grounded=grounded, confirmed=confirmed,
                         pending_reservations=pending, selected='place', view_generation=False,
                         global_release='coordinate before exit; compare confirmed PLACE to largest other confirmed command')
