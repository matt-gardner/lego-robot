"""Says a word to a waiting episode server, so that it does not end from silence. Not while a play uses it. usage: keep_awake.py SERVER"""
import os, sys, time
os.environ.setdefault('CODE', os.environ['CODES'] + '/code-seen')
import rollouts as r
server = r.ROOT / 'data/collection-logs/episode-tests' / sys.argv[1]
client = r.client_class()(server, r.H / 'servers' / sys.argv[1] / 'client.json')
client.drop('nothing'); client._keep(); n = client.changes - 1
for _ in range(30):
    left = list(server.glob(f'change-{n:08d}*'))
    if not left: break
    time.sleep(1)
print(sys.argv[1], 'heard it' if not left else f'DID NOT TAKE {left}', '| stopped', (server / 'STOPPED').exists())
