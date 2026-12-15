"""Safe loader for published pile lists: refuses withdrawn versions.

    from load_pile_list import load_pile_list
    data = load_pile_list('/mnt/.../pile-eligible-277/list-v24.json')
"""
import json
from pathlib import Path


class WithdrawnListError(RuntimeError):
    pass


def load_pile_list(path):
    p = Path(path)
    marker = p.with_name(p.stem+'.WITHDRAWN.json')
    if marker.exists():
        m = json.loads(marker.read_text())
        raise WithdrawnListError(f"{p.name} is withdrawn: {m.get('reason')} Use: {m.get('use_instead')}")
    return json.loads(p.read_text())


def latest_valid(dir_):
    """Highest list-vN.json in dir_ that has no withdrawal marker."""
    d = Path(dir_)
    vs = sorted((q for q in d.glob('list-v*.json') if '.WITHDRAWN' not in q.name),
                key=lambda q: int(q.stem.split('-v')[1]), reverse=True)
    for q in vs:
        if not q.with_name(q.stem+'.WITHDRAWN.json').exists():
            return q
    return None
