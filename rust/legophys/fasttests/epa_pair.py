"""Locate the pair whose tube-cap contact row is dropped by a caught parry EPA panic at tick T (prod cold builder).
Compares per-pair contact-row counts at ticks T-2..T+2 and prints pairs whose count dips only at T.
usage: python epa_pair.py PILE_DIR T"""
import collections, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cold30 import prod_cold_world
pile, T = sys.argv[1], int(sys.argv[2])
w, names = prod_cold_world(pile)
w.step(T - 3)
counts = {}
for t in range(T - 2, T + 3):
    sys.stderr.write(f"TICK {t}\n"); sys.stderr.flush()
    w.step(1)
    c = collections.Counter()
    for a, b, g in w.current_contacts():
        c[(min(a, b), max(a, b))] += 1
    counts[t] = c
pairs = set().union(*[set(c) for c in counts.values()])
nm = lambda i: names[i - 1] if 1 <= i <= len(names) else f"static{i}"
for p in sorted(pairs):
    row = [counts[t].get(p, 0) for t in range(T - 2, T + 3)]
    if row[2] < min(row[1], row[3]):
        print("DIP", p, nm(p[0]), nm(p[1]), "rows T-2..T+2:", row)
print("done T", T)
import json
from pathlib import Path
pj = json.load(open(os.path.join(pile, "pile.json")))
lst = json.loads(Path(pj["pile_eligible_list"]["path"]).read_text()); man = {i["part_id"]: i["manifest"] for i in lst["parts"]}
def tubey(i):
    if not (1 <= i <= len(names)): return False
    return "annular_tube" in Path(man[names[i - 1]]).read_text()
for p in sorted(pairs):
    if tubey(p[0]) or tubey(p[1]):
        print("TUBE-PAIR", p, nm(p[0]), nm(p[1]), "rows T-2..T+2:", [counts[t].get(p, 0) for t in range(T - 2, T + 3)],
              "min gap mm at T:", round(min([g for a, b, g in [] ] or [0]), 4))
