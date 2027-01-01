"""Video of what the planner did, from the file that scripts/trace_planner.py wrote.

usage: show_planner.py TRACE.json ROBOT.bin SHOTS.json OUTPUT.webm [--only N ...] [--every 1]

SHOTS.json: {far, near: {at, from}, black: [pieces to show in black], shots: [...]}. A shot has a length ``s`` in seconds and what show_planner.html's ``shoot`` reads;
a pair [a, b] in ``frame``, ``count``, ``near`` or ``clock`` runs from a to b. ``--only`` saves single pictures as OUTPUT-N.png.
"""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading

from playwright.sync_api import sync_playwright

FPS = 20
MOVING = ('frame', 'count', 'near', 'clock')
HERE = Path(__file__).resolve().parent


class Quiet(SimpleHTTPRequestHandler):
    def log_message(self, *_):
        pass


def pictures(shots):
    for shot in shots:
        count = round(shot['s'] * FPS)
        for k in range(count):
            u = k / max(1, count - 1)
            now = {key: value[0] + (value[1] - value[0]) * u if key in MOVING and isinstance(value, list) else value for key, value in shot.items()}
            yield now | {key: round(now[key]) for key in ('frame', 'count') if key in now}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('trace', type=Path)
    parser.add_argument('robot', type=Path)
    parser.add_argument('shots', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--only', type=int, nargs='+')
    args = parser.parse_args()
    told = json.loads(args.shots.read_text())
    with tempfile.TemporaryDirectory() as folder, sync_playwright() as tools:
        site = Path(folder) / 'site'
        shutil.copytree(HERE.parent / 'src/so101/play/page', site)
        shutil.copy(HERE / 'show_planner.html', site)
        shutil.copy(args.robot, site / 'robot.bin')
        shutil.copy(args.trace.with_suffix('.meshes'), site / 'trace.meshes')
        (site / 'trace.json').write_text(json.dumps(json.loads(args.trace.read_text()) | dict(far=told['far'], near=told['near'], black=told.get('black', []))))
        server = ThreadingHTTPServer(('127.0.0.1', 0), partial(Quiet, directory=site))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        browser = tools.chromium.launch(channel='chromium', args=['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'])
        page = browser.new_page(viewport=dict(width=1280, height=720))
        page.on('pageerror', lambda error: print('page:', error))
        page.goto(f'http://127.0.0.1:{server.server_port}/show_planner.html')
        page.wait_for_function('window.ready', timeout=120_000)
        rows = list(pictures(told['shots']))
        print(len(rows), 'pictures; frames of each try', page.evaluate('window.lengths'), flush=True)
        encoder = None
        if not args.only:
            tool, = Path(tools.chromium.executable_path).parents[2].glob('ffmpeg-*/ffmpeg-linux')
            encoder = subprocess.Popen([tool, '-loglevel', 'error', '-f', 'image2pipe', '-c:v', 'mjpeg', '-framerate', str(FPS), '-i', 'pipe:0', '-y', '-an', '-r', str(FPS), '-c:v', 'libvpx-vp9', '-pix_fmt', 'yuv420p', '-row-mt', '1', '-qmin', '0', '-qmax', '40', '-crf', '8', '-b:v', '5M', '-deadline', 'good', '-speed', '3', '-threads', '4', args.output], stdin=subprocess.PIPE)
        for number, shot in enumerate(rows):
            if args.only and number not in args.only:
                continue
            page.evaluate('shot => window.shoot(shot)', shot)
            if args.only:
                page.screenshot(path=args.output.with_name(f'{args.output.stem}-{number}.png'))
            else:
                encoder.stdin.write(page.screenshot(type='jpeg', quality=95))
        if encoder:
            encoder.stdin.close()
            if encoder.wait():
                raise SystemExit('the video could not be written')
        browser.close()
        server.shutdown()


if __name__ == '__main__':
    main()
