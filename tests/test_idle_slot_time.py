"""The time a slot stood idle is not counted as work of the try it takes over (grpo-2, update 20: two tries were withdrawn at their first decision)."""
from test_rollout_policy import Server, run

import so101.rollout_policy as rp


class Slow(Server):
    def abandon(self, slot, episode, then=None):
        del self.running[slot]
        self.open[slot] = [0, dict(ended=dict(episode=episode, success=False, failure='abandoned')), {}]


def test_idle_time_of_a_slot_is_not_work_of_the_try_it_takes_over(monkeypatch):
    now = iter(range(10 ** 9))
    monkeypatch.setattr(rp.time, 'perf_counter', lambda: next(now) * .01)
    asked = []

    def lag(slot):
        asked.append(slot)
        return 1 if asked == [0] else 600 if slot == 1 and len([s for s in asked if s == 1]) == 2 else 0  # Slot 1 decides first, so it reserves the third try; then it takes very long.
    server = Slow(dict(good=3, bad=3), 2, lag=lag)
    episodes, _, _ = run([server], count=3, most_busy=15., hold=0.)
    by = {episode.name: episode for episode in episodes}
    assert by['e2'].outcome == dict(episode='e2', success=True)  # It ran in slot 0, which had been idle for long.
    assert by['e1'].outcome['error'].startswith('withdrawn')  # The slow one itself.
