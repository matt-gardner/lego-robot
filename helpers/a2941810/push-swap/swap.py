"""The push swap in the SFT view: 814 pushes with a needless lift out, their 814 replacements in, rejected recordings out and kept out.

usage: swap.py DATA plan                 writes the lists and says what would happen; changes nothing in DATA
       swap.py DATA run GO               only after Matt's go, with no trainer running and the GPU free (it renders one window of each new push)
       swap.py DATA undo GO              the view and the marks as before
Lists and backups are beside this script, in the folder named after the data's current revision at the time of ``plan``.
"""
from collections import Counter
import json, os, shutil, subprocess, sys, time
from pathlib import Path
CODE = Path('/Users/matt/lego-robot-sft-next'); sys.path[:0] = [str(CODE/'src'), str(CODE/'scripts')]
from so101.sft_view import SftView, current, upcoming_piles
REASON = {'replaced': 'push: lifted between strokes on open table; replaced', 'rejected': 'push: replacement that still lifts on open table'}
D, what = Path(sys.argv[1]).absolute(), sys.argv[2]; S, T, L = D/'sft', D/'trajectories', D/'collection-logs'; H = Path(os.environ.get('SWAP_HOME') or Path(__file__).parent); say = lambda *a: print(time.strftime('%T'), *a, flush=True)
def names(file, column): return [line.split()[column] for line in (L/file).read_text().splitlines() if line.strip() and line[0] != '#']
def facts():
    r = SftView(S/'revisions'/current(S)).report; held = {r['segments'][k]['trajectory'] for k in r['validation_segments']}; rows = {v['trajectory']: v for v in r['recordings'].values()}
    return dict(revision=current(S), recordings=len(rows), by_command=dict(sorted(Counter(v['command'] for v in rows.values()).items())), validation=len(held), validation_names=sorted(held), train_segments=len(r['train_segments']), normalization=r['normalization'], names=set(rows))
def short(f): return {k: v for k, v in f.items() if k not in ('names', 'validation_names', 'normalization')}
def call(script, *args):
    done = subprocess.run([sys.executable, '-W', 'ignore', str(CODE/'scripts'/script), *map(str, args)], env=dict(os.environ, PYTHONPATH=str(CODE/'src')), capture_output=True, text=True); print(done.stdout[-3000:], flush=True)
    if done.returncode: raise SystemExit(f'{script} ended with {done.returncode}: {done.stderr[-1500:]}')
if what == 'plan':
    f = facts(); old, new, bad = names('push-replacements.txt', 0), names('push-replacements.txt', 2), names('push-replacements-rejected.txt', 0); held = set(f['validation_names'])
    assert len(set(old)) == len(set(new)) == 814 and len(set(bad)) == 34 and not set(new) & (set(old) | set(bad)) and all((T/n/'trajectory.json').exists() for n in old + new + bad)
    docs = {n: json.loads((T/n/'trajectory.json').read_text()) for n in old + new + bad}; blocked = {e['pile_sha256'] for e in SftView(S/'revisions'/f['revision']).report['reserved_entries']} | set(upcoming_piles(S).values())
    assert not (set(old) | set(bad)) & held and not any(docs[n]['pile_sha256'] in blocked for n in docs), 'touches validation or reserved piles'
    assert all(docs[n]['command']['phrase'] == 'push' and docs[n]['success'] and not docs[n]['sft_exclusion'] for n in docs)
    O = H/f['revision'][:12]; O.mkdir(parents=True, exist_ok=True); out = [n for n in old + bad if n in f['names']]; add = [n for n in new if n not in f['names']]
    for file, rows in (('replaced', old), ('rejected', bad), ('remove', out), ('add', add)): (O/f'{file}.txt').write_text('\n'.join(rows) + '\n')
    (O/'before.json').write_text(json.dumps({k: sorted(v) if isinstance(v, set) else v for k, v in f.items()})); (H/'plan.txt').write_text(O.name)
    expect = dict(f['by_command'], push=f['by_command']['push'] - len(out) + len(add)); say('now', short(f)); say(f'leaves the view: {len(out)} ({sum(n in f["names"] for n in old)} replaced, {sum(n in f["names"] for n in bad)} rejected); joins: {len(add)} ({len(new) - len(add)} replacements are in it already); expected', expect, 'recordings', f['recordings'] - len(out) + len(add))
else:
    if sys.argv[3:] != ['GO']: raise SystemExit('needs the word GO')
    if any(' -m so101.train_entity_sim ' in x or 'train_rl.py' in x for x in subprocess.check_output(['ps', '-axo', 'command='], text=True).splitlines()): raise SystemExit('a trainer is running')
    O = H/(H/'plan.txt').read_text(); before = json.loads((O/'before.json').read_text()); marks = O/'marks'; lists = {k: (O/f'{k}.txt').read_text().split() for k in ('replaced', 'rejected', 'remove', 'add')}
    if what == 'run':
        if current(S) != before['revision']: raise SystemExit('the view has changed since the plan; plan again')
        for n in lists['replaced'] + lists['rejected']: (marks/n).mkdir(parents=True, exist_ok=True); shutil.copy2(T/n/'trajectory.json', marks/n/'trajectory.json')
        shutil.copy2(S/'CURRENT.json', O/'CURRENT.json'); say('kept', len(list(marks.glob('*/*'))), 'marks and the revision')
        for k, reason in REASON.items(): call('exclude_recordings.py', D, O/f'{k}.txt', reason)
        call('correct_sft_view.py', D, '--remove', O/'remove.txt'); middle = facts(); say('after the removal', short(middle)); assert middle['recordings'] == before['recordings'] - len(lists['remove']) and middle['validation_names'] == before['validation_names']
        if os.environ.get('SWAP_REHEARSAL'):  # Everything but the GPU.
            import publish_sft_view as p; p.render = lambda root, some: say('rehearsal: would render', len(some)) or {}; p.update(D, only=set(lists['add']))
        else: call('publish_sft_view.py', D, '--only', *lists['add'])
        after = facts(); say('after', short(after)); missing = [n for n in lists['add'] if n not in after['names']]
        assert after['validation_names'] == before['validation_names'] and after['normalization'] == before['normalization'], 'validation or scaling changed'
        assert not after['names'] & set(lists['replaced'] + lists['rejected']) and after['names'] - set(before['names']) <= set(lists['add']) and {k: v for k, v in after['by_command'].items() if k != 'push'} == {k: v for k, v in before['by_command'].items() if k != 'push'}
        say('DONE' if not missing else f'DONE, but {len(missing)} were refused by the render check: {missing[:5]}', '| pushes', before['by_command']['push'], '->', after['by_command']['push'])
    elif what == 'undo':
        for n in lists['replaced'] + lists['rejected']:
            part = T/n/'.trajectory.back'; shutil.copy2(marks/n/'trajectory.json', part); part.replace(T/n/'trajectory.json')
        part = S/'.CURRENT.back'; shutil.copy2(O/'CURRENT.json', part); part.replace(S/'CURRENT.json'); after = facts(); assert after['revision'] == before['revision'] and after['names'] == set(before['names']); say('as before', short(after))
