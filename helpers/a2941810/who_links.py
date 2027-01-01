"""Which sets still point (by link) into folders somebody wants to delete? usage: who_links.py NAME ..."""
import collections
import os
import sys
D = '/Volumes/App Storage/lego-robot/'
found = collections.Counter()
for root in ('data/data/corrections', 'planner/other-commands', 'planner/loop', 'data/data/trajectories', 'data/data/sft-audited-20261226', 'planner/work'):
    for base, dirs, files in os.walk(D + root):
        depth = base[len(D):].count('/')
        for n in list(dirs) + files:
            f = base + '/' + n
            if os.path.islink(f):
                to = os.readlink(f)
                for name in sys.argv[1:]:
                    if f'/{name}/' in to + '/':
                        found[name, '/'.join(f[len(D):].split('/')[:5])] += 1
        if depth > 7:
            dirs[:] = []
        dirs[:] = [n for n in dirs if not os.path.islink(base + '/' + n) and not n.startswith('traj_')]
for k, v in found.most_common(60):
    print(v, k)
print('LOOKED')
