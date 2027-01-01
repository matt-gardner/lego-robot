"""Which folder links into which (262ce8a1, Jan 1 18:0xZ: keep / delete list for Matt). Read-only. Every symbolic link below lego-robot is read once; counted from unit to unit, a unit being a run, a set or a test.
Hard links need no count: deleting one name leaves the file to the others. Stands still while Matt plays.
usage: link_map.py OUT.json"""
from collections import Counter
import json
import os
from pathlib import Path
import sys
import time

from folder_sizes import busy

ROOT = '/Volumes/App Storage/lego-robot'
# Folders whose children are units by themselves; everything else is a unit at depth 2 below ROOT.
SPLIT = ('data/outputs', 'data/data', 'data/data/corrections', 'data/data/collection-logs', 'data/data/collection-logs/episode-tests', 'planner/other-commands', 'planner/work', 'planner/corrections', 'planner/loop', 'planner/results')


def unit(path):
    """The unit a path below ROOT lies in, or None outside."""
    if not path.startswith(ROOT + '/'):
        return 'outside: ' + '/'.join(path.split('/')[:5])
    parts = path[len(ROOT) + 1:].split('/')
    at = 2
    while '/'.join(parts[:at]) in SPLIT and len(parts) > at:
        at += 1
    return '/'.join(parts[:at])


def main(out):
    links, dead, alone, seen, began = Counter(), Counter(), {}, 0, time.time()
    stack = [ROOT]
    while stack:
        folder = stack.pop()
        try:
            entries = list(os.scandir(folder))
        except OSError:
            continue
        for entry in entries:
            if entry.is_symlink():
                target = os.readlink(entry.path)
                target = os.path.normpath(target if target.startswith('/') else os.path.join(folder, target))
                for name, real in (('/mnt/data/lego-planner-takeover', ROOT + '/planner'), ('/mnt/data/lego-robot', ROOT + '/data'), ('/Volumes/App Storage/lego-robot-data', ROOT + '/data')):  # Other names of the same folders.
                    if target.startswith(name + '/'):
                        target = real + target[len(name):]
                here, there = unit(entry.path), unit(target)
                if here != there:
                    links[here, there] += 1
                    dead[here, there] += not os.path.exists(entry.path)
                seen += 1
            elif entry.is_dir(follow_symlinks=False):
                stack.append(entry.path)
        if seen % 50 == 0:
            while busy():
                time.sleep(5)
    Path(out).write_text(json.dumps([dict(source=a, target=b, links=n, dead=dead[a, b]) for (a, b), n in links.most_common()]))
    print('OVER', seen, 'links', len(links), 'pairs', round(time.time() - began), 's', flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
