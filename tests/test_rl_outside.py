import sys; sys.path[:0]=['tests']
import torch
from test_rl_update import *
def test_a_step_far_outside_the_clip_is_halved():
    def run(limit):
        torch.manual_seed(0); policy=Follower(3); learn,_=learner(policy,rate=.01,batch=16); learn.most_outside=limit; learn.tries=6
        return learn.update([[Attempt(policy,[g*8+e,1000+g*8+e]) for e in range(8)] for g in range(2)],.3)
    a,b=run(1.),run(.2); print(a['ratio_outside_clip'],a['learning_rate'],b['ratio_outside_clip'],b['learning_rate'],b['applied'])
    assert a['ratio_outside_clip']>.2 and b['applied'] and b['ratio_outside_clip']<=.2 and b['learning_rate']<a['learning_rate']


def test_a_slow_try_is_withdrawn_only_when_none_waits():
    from test_rollout_policy import Server, run

    class Slow(Server):
        def abandon(self, slot, episode, then=None):
            assert self.running[slot][0] == episode and then is None
            del self.running[slot]
            self.open[slot] = [0, dict(ended=dict(episode=episode, success=False, failure='abandoned')), {}]

    server = Slow(dict(good=3, bad=5), 4, lag=lambda slot: 50 if slot == 0 else 0)
    episodes, _, _ = run([server], most_busy=1e-9)
    gone = [i for i, e in enumerate(episodes) if e.success is None]
    assert 0 < len(gone) <= 4 and server.begun[-1] == "e19" and all(episodes[i].outcome['error'].startswith('withdrawn after') for i in gone)
    assert all(e.success is (e.start == 'good') for i, e in enumerate(episodes) if i not in gone)
    episodes, _, _ = run([Slow(dict(good=3, bad=5), 4)], most_busy=1e-9, most_withdrawn=1)
    assert sum(e.success is None for e in episodes) == 1
    episodes, _, _ = run([Slow(dict(good=3, bad=5), 4)], most_busy=1000.)
    assert all(e.success is not None for e in episodes)
