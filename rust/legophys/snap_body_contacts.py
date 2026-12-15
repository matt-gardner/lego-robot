"""Contacts of one body in a saved generation snapshot (restore ONLY with the wheel that wrote it).
usage: snap_body_contacts.py WORLD.snapshot BODY [TICKS=50]"""
import sys
import numpy as np
import legophys
snap, body = sys.argv[1], int(sys.argv[2])
T = int(sys.argv[3]) if len(sys.argv) > 3 else 50
w = legophys.World.restore(open(snap, 'rb').read())
print('n poses', len(w.poses()))
rows = w.current_contacts_with_methods()
print('sample row', rows[:2])
for t in range(T):
    w.step(1)
    v = np.asarray(w.velocities())
    c = [r for r in w.current_contacts_with_methods() if body in (r[0], r[1])]
    if t % 5 == 0:
        print(t, np.round(v[body], 4), c)
