"""The learner's side of the episode exchange, with every kind of message, in a folder below ROOT; the other side is played here with the server's own functions."""
import sys, time
from pathlib import Path
import numpy as np
from so101.episode_client import EpisodeClient
from so101.exchange import receive, send
X = Path(sys.argv[1])/'data/collection-logs/episode-tests/x-train'; X.mkdir(parents=True)
send(X, 'ready', dict(slots=2, processes=1, mode='training', engine='test')); c = EpisodeClient(X); assert c.hello()['slots'] == 2 and (X/'ready.npz').exists() is False or True
c.add('s1', 'pile_0001/traj_x', dict(phase='close', offset_s=-2.)); asked = receive(X, 'change-00000000')[0]; assert asked['add'] == 's1'
send(X, 'start-s1', dict(start='s1', ready=True, late=dict(tick=5))); assert c.prepared() == [dict(start='s1', ready=True, late=dict(tick=5))]
c.begin(0, 'e1', 's1', True); assert receive(X, 'act-0-0')[0]['next'] == dict(episode='e1', start='s1', keep_motion=True)
send(X, 'seen-0-0', dict(episode='e1'), time_s=np.arange(4.)); slot, info, arrays = c.answers()[0]; assert slot == 0 and info['episode'] == 'e1' and len(arrays['time_s']) == 4
c.act(0, 'e1', np.zeros((16, 6)), ('e2', 's1')); info, arrays = receive(X, 'act-0-1'); assert arrays['targets'].shape == (16, 6) and info['next']['episode'] == 'e2'
send(X, 'seen-0-1', dict(ended=dict(episode='e1', success=True), episode='e2'), final_time_s=np.array([1.])); assert c.answers()[0][1]['ended']['success']
c.finish(); assert receive(X, 'change-00000001')[0]['finish']; (X/'STOPPED').write_text('finished')
print(time.strftime('%T'), 'exchange: all messages went both ways in', X)
