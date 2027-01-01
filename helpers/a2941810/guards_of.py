"""The guards of a run, one line each measuring. usage: guards_of.py turn-mix-6.jsonl"""
import json
import sys

for line in open(sys.argv[1]):
    r = json.loads(line)
    b = r.get('sideways in heaps of 40 and more')
    if b:
        print(f"      sideways 40+: off {b['off_mm']} mm, over 8 mm {b['over_8mm']}, goes {b['goes']} {b['range']} of the way, waits {b['waits']} (planner {b['planner_waits']}), closes with the planner {b['closes_where_planner_does']}, too early {b['closes_too_early']} | {b['of']} on {b['piles']} piles")
    m = r.get('mask in heaps of 40 and more')
    if m:
        print('      mask 40+:', ' | '.join(f"{k} told {v['told']} nothing {v['nothing']} overlap {v['overlap']} ({v['of']} on {v['piles']})" for k, v in m.items() if isinstance(v, dict)), '| gradient let through', m['to_base'])
    c, t, h, s, l = (r.get(k) or {} for k in ('closing in rows 0-14', 'turns of 5 to 20 degrees', 'hands that are right, planner turns up to 2 degrees', 'same state, way in 1 s against the planner', 'landing follows the goal'))
    part = lambda x: (s.get(x) or {}).get('middle')
    print(f"{r['step']:5} {r['share']:.2f} | closes {c.get('where_the_planner_does')} early {c.get('too_early')} waits {c.get('waits')} way {c.get('way')} | 5-20: slope {t.get('slope')} right way {t.get('right_way')} hardly {t.get('hardly_turns')} left {t.get('left')} | right hands turn {h.get('turn')} over5 {h.get('over5')} | grasp/push {part('grasp_against_push')} side {part('side_follows_the_goal_from_above')} | landing {l.get('new_scenes')} old {l.get('old_scenes_partly_remembered')} off {l.get('off_mm')} | follows unseen {r['unseen']['follows']} val {r['validation']['follows']} | roll157 {r['hand right']['roll']} | ordinary {r['ordinary']} | loss {r['loss']}")
