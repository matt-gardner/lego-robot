"""needed.py   Which scripts of /tmp/audit the tools in use need: from the roots on, every file whose name another one mentions or imports. Prints them, and what is mentioned but missing."""
import re
from pathlib import Path

A = Path('/tmp/audit')
ROOTS = '''from_main_same.py plays_now.py finished.py clear_finished.py lift_replay.py lift_told.py lift_rest_why.py until.sh stop_all.sh loop_worker.py loop_one.py loop_count.py loop_look.sh loop_publish.py rounds.py near_miss.py miss_why.py placed_why.py letting_go.py at_goal.py
at_goal_trace.py aim.py lift_time.py at_goal_lessons.py second.sh rider_down.py drag_after.py drag_work.py others_list.py swept.py tip.py near_rate.py far_rate.py lesson_reach.py
far_list.sh near_list.sh taken.py check_places.py place_tasks.py tasks_on.sh far_tasks.py overlap.py aim.sh aim_count.py short.sh playm.sh far.sh wrong.sh rested.sh wayin.sh fell.sh
fell.py fell_merge.py rested_pick.py work_close.py loads.py mass_publish.py publish_set.sh look_all.sh work_look.sh run.sh run_in.sh run_matt6.sh tests.sh barred_piles.py
matt_wait.sh matt_play.sh matt_rest_train.sh matt_done.py frames_of.py name_weights.py link_starts.py needed.py pushed.py set_up_tools.sh stock.py aim_share.py corrections_since.py what_moved.py where_ends.py published_kinds.py far_test.py'''.split()
have = {p.name: p for p in [*A.glob('*.py'), *A.glob('*.sh'), *(A / 'lib').glob('*.py')]}
todo, seen, missing = [*ROOTS], {}, set()
while todo:
    name = todo.pop()
    if name in seen or name in missing:
        continue
    if name not in have:
        missing.add(name)
        continue
    text = have[name].read_text()
    seen[name] = have[name]
    code = re.sub(r'^\s*#.*$', '', text, flags=re.M)
    names = set(re.findall(r'[\w-]+\.(?:py|sh)\b', code)) | {f'{m}.py' for m in re.findall(r'^\s*(?:from|import) (\w+)', code, re.M)} | {f'{m.strip()}.py' for line in re.findall(r'(?:^|;)\s*import ([\w, ]+)', code, re.M) for m in line.split(',')}
    todo += [n for n in names if n in have]
for name in sorted(seen):
    print(seen[name].relative_to(A), len(seen[name].read_text().splitlines()))
print('MISSING', missing)
