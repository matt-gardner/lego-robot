"""After the main run: try again for each original whose only replacements lift on open table. usage: redo_lifts.py [WORKERS]

The same piece up to four more times, then another piece of the pile up to four times (attempts 8 to 15 of the original).
Same recorder, same log; nothing is deleted. A second run goes on where the first stopped.
"""
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import calendar, json, multiprocessing, sys, time
sys.path.insert(0, '/tmp/feas')
import verdicts as v
CUTOFF = calendar.timegm((2026, 12, 24, 18, 45, 0))  # No attempt starts later: the data folder may move at 20:00 UTC and nothing may write after 19:15.
FIRST, SAME, LAST = 8, 12, 16


def attempt(name, target, number):
    row = v.replace_pushes.one(v.D, name, target, number, SAME)
    return row, v.judge(row['folder']) if row.get('success') else None


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    reserved = v.collect_trajectories.reserved_piles(v.D)[0]
    listed = v.replace_pushes.wanted((v.D / 'collection-logs/pushes-open-table-lift.txt').read_text(), 'training')
    todo = [row for row in listed if row[0].split('/')[0] not in reserved]
    rows = v.rows()
    done, tried = v.replace_pushes.progress(rows)
    if left := [name for name, _ in todo if name not in done and tried.get(name, 0) < FIRST]:
        print('the main run is not finished:', len(left), 'left')
        return 1
    known = v.verdicts(rows)
    counts = {r['replaces'] for r in rows if r.get('success') and not known['/'.join(r['folder'].split('/')[-2:])]['reason']}
    again = {}
    for r in rows:
        if r['attempt'] >= FIRST:
            again[r['replaces']] = max(again.get(r['replaces'], FIRST), r['attempt'] + 1)
    other = {r['replaces'] for r in rows if r.get('success') and not r['same_piece'] and r['attempt'] < FIRST}  # The same piece had already failed four times.
    queue = [(name, target, again.get(name, SAME if name in other else FIRST)) for name, target in todo if name in done and name not in counts]
    queue = [job for job in queue if job[2] < LAST]
    print(len(queue), 'to try again', flush=True)
    pending, errors = {}, 0
    with v.LOG.open('a') as log, ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn'), max_tasks_per_child=5) as pool:
        while queue and errors < 5 or pending:
            if queue and time.time() > CUTOFF:
                print('cut-off time reached; not tried further:', len(queue), flush=True)
                queue = []
            while queue and errors < 5 and len(pending) < workers:
                job = queue.pop(0)
                pending[pool.submit(attempt, *job)] = job
            for future in wait(pending, return_when=FIRST_COMPLETED).done:
                (name, target, number), (row, verdict) = pending.pop(future), future.result()
                errors = errors + 1 if 'error' in row else 0
                if verdict:
                    v.keep(verdict)
                log.write(json.dumps(row) + '\n')
                log.flush()
                if (verdict is None or verdict['reason']) and number + 1 < LAST and time.time() < CUTOFF:
                    queue.append((name, target, number + 1))
    print('ended', 'after five errors in a row' if errors >= 5 else '')
    return errors >= 5


if __name__ == '__main__':
    sys.exit(main())
