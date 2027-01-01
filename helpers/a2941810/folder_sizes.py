"""Sizes of the folders on the extra drive, for Matt's storage question (262ce8a1, Jan 1). Names and sizes only. One folder at a time at the lowest disk priority; stands still while Matt plays or the page's worker loads weights.
usage: folder_sizes.py OUT.jsonl"""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

DRIVE, PLAY = Path('/Volumes/App Storage'), Path('/Volumes/App Storage/lego-robot/data/play/worker')


def busy():
    try:
        wanted, state = json.loads((PLAY / 'wanted.json').read_text()), json.loads((PLAY / 'status.json').read_text())
        return wanted['idle_s'] < 120 and time.time() - wanted['at'] < 60 or state['state'] == 'loading'
    except (OSError, ValueError, KeyError):
        return False


def size(folder):
    """GB really taken, and whether something in it could not be read."""
    work = subprocess.Popen(['taskpolicy', '-b', '-d', 'throttle', 'nice', '-n', '19', 'du', '-xsk', str(folder)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
    halted = False
    try:
        while work.poll() is None:
            if busy() != halted:
                halted = not halted
                os.killpg(work.pid, signal.SIGSTOP if halted else signal.SIGCONT)
            time.sleep(1)
    finally:
        if work.poll() is None:
            os.killpg(work.pid, signal.SIGKILL)
    out, errors = work.communicate()
    return round(int(out.split()[0]) / 1048576, 2) if out.strip() else None, len(errors.splitlines())


def main(out):
    done = {json.loads(line)['folder'] for line in out.read_text().splitlines()} if out.exists() else set()

    def note(path):
        if str(path) in done:
            return
        began = time.time()
        gb, missed = size(path)
        with out.open('a') as file:
            file.write(json.dumps(dict(folder=str(path), gb=gb, not_read=missed, owner=path.lstat().st_uid, took_s=round(time.time() - began))) + '\n')
    top = sorted(path for path in DRIVE.iterdir() if not path.is_symlink() and path.name != 'lego-robot')
    for path in top:
        note(path)
    large = [Path(row['folder']) for row in map(json.loads, out.read_text().splitlines()) if (row['gb'] or 0) >= 20 and Path(row['folder']).parent == DRIVE]
    for folder in large:
        for path in sorted(p for p in folder.iterdir() if p.is_dir() and not p.is_symlink()):
            note(path)
    print('OVER', flush=True)


def deep(folder, out, depth=3):
    """One count of the whole folder with every subfolder down to ``depth``; a file with several links counts once."""
    with out.open('w') as file:
        work = subprocess.Popen(['taskpolicy', '-b', '-d', 'throttle', 'nice', '-n', '19', 'du', '-xk', '-d', str(depth), str(folder)], stdout=file, stderr=subprocess.DEVNULL, start_new_session=True)
        halted = False
        try:
            while work.poll() is None:
                if busy() != halted:
                    halted = not halted
                    os.killpg(work.pid, signal.SIGSTOP if halted else signal.SIGCONT)
                time.sleep(1)
        finally:
            if work.poll() is None:
                os.killpg(work.pid, signal.SIGKILL)
    print('OVER', work.returncode, flush=True)


if __name__ == '__main__':
    deep(Path(sys.argv[2]), Path(sys.argv[3])) if sys.argv[1] == 'deep' else main(Path(sys.argv[1]))
