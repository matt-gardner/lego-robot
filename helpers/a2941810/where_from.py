"""Where the running trainer and its children really read from: Python, cwd, every open file. usage: where_from.py"""
import json
import psutil

NEW, OLD = '/Volumes/App Storage/lego-robot/', ('/Users/matt/lego-robot', '/Volumes/App Storage/lego-robot-data', '/Users/matt/data/lego')
import subprocess
found = [p for p in psutil.process_iter() if p.pid and 'so101.train_entity_sim' in ' '.join(p.cmdline() if p.is_running() and p.username() == 'matt' else [])]
family = {q.pid: q for p in found for q in [p, *p.children(recursive=True)]}
others = set()
for pid, p in family.items():
    text = subprocess.run(['lsof', '-p', str(pid), '-Fn'], capture_output=True, text=True).stdout
    names = {line[1:] for line in text.splitlines() if line.startswith('n/')}
    others |= {n for n in names if not n.startswith(NEW)}
    print(pid, 'exe', p.exe(), '| argv0', p.cmdline()[0], '| cwd', p.cwd(), '| files', len(names), '| new place', sum(n.startswith(NEW) for n in names), '| OLD', [n for n in names if n.startswith(OLD)])
    old = {k: v for k, v in p.environ().items() if any(o in v for o in OLD)}
    print('   environment naming old places:', json.dumps(old)[:400])
print('elsewhere:', *sorted({'/'.join(n.split('/')[:6]) for n in others}), sep='\n  ')
