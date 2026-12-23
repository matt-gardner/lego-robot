"""Recordings are made with the current engine build and rerun with their own. Stand-in builds replace the real ones."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import zipfile

import pytest

PACKAGE = '''import os
from . import _native
CONFIG = 'version=1 profile=' + os.environ['LEGOPHYS_PROFILE'] + ''.join(f' {name}=' + os.environ[f'LEGOPHYS_{name}'] for name in _native.REPORTED)
'''
OLD, NEW = "BUILD, REPORTED = 'old', ('SOLVER',)\n", "BUILD, REPORTED = 'new', ('SOLVER', 'REUSE')\n"
OLD_SHA, NEW_SHA = (hashlib.sha256(native.encode()).hexdigest() for native in (OLD, NEW))
SETUP = f'''
import os
from so101 import demo_recorder as d
d.ENGINES = {{'{OLD_SHA}': dict(commit='a', defaults=dict(LEGOPHYS_SOLVER='30')),
             '{NEW_SHA}': dict(commit='b', defaults=dict(LEGOPHYS_SOLVER='30', LEGOPHYS_REUSE='0'))}}
d.ENGINE_SHA256, d.ENGINE_SETTINGS = '{NEW_SHA}', dict(LEGOPHYS_PROFILE='exact', LEGOPHYS_SOLVER='0', LEGOPHYS_REUSE='1')
old = dict(native_sha256='{OLD_SHA}', settings=dict(LEGOPHYS_PROFILE='exact'))
new = dict(native_sha256='{NEW_SHA}', settings=d.ENGINE_SETTINGS)
wheels = os.environ['WHEELS']
def refused(kind, *arguments):
    try:
        d.engine(*arguments)
    except kind:
        return True
'''


@pytest.fixture
def run(tmp_path):
    """Runs a script with the old build installed and both wheels in the data folder."""
    wheels = tmp_path / 'engine'
    wheels.mkdir()
    for name, native in (('old', OLD), ('new', NEW)):
        with zipfile.ZipFile(wheels / f'{name}.whl', 'w') as archive:
            archive.writestr('legophys/__init__.py', PACKAGE)
            archive.writestr('legophys/_native.py', native)
    installed = tmp_path / 'installed'
    with zipfile.ZipFile(wheels / 'old.whl') as archive:
        archive.extractall(installed)
    (tmp_path / 'tmp').mkdir()
    environment = {name: value for name, value in os.environ.items() if not name.startswith('LEGOPHYS_')}
    environment.update(PYTHONPATH=os.pathsep.join([str(installed), str(Path(__file__).parents[1] / 'src')]), WHEELS=str(wheels), TMPDIR=str(tmp_path / 'tmp'))

    def go(script):
        result = subprocess.run([sys.executable, '-c', SETUP + script], env=environment, capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
    return go


def test_new_recordings_use_the_new_build_although_the_old_one_is_installed(run):
    for _ in range(2):  # The second process finds it already unpacked.
        run('''
engine = d.engine(wheels=wheels)
assert engine._native.BUILD == 'new' and 'SOLVER=0 REUSE=1' in engine.CONFIG
assert d.engine() is engine is d.engine(new)
assert refused(d.EngineSettings, old, wheels)
assert refused(d.EngineSettings, dict(new, settings=dict(LEGOPHYS_PROFILE='exact')))
''')


def test_an_old_recording_runs_in_its_own_build_and_settings(run):
    run('''
engine = d.engine(old, wheels)
assert engine._native.BUILD == 'old' and engine.CONFIG.endswith('SOLVER=30')
assert d.engine() is engine
assert refused(d.EngineSettings, new, wheels)
try:
    d.record(None, None, None, 'grasp', 0, {}, {})
except d.EngineSettings:
    pass
else:
    raise SystemExit('recorded in an old build')
''')


def test_a_build_that_is_unknown_or_missing_is_not_replaced_by_another(run):
    run('''
import sys
assert refused(RuntimeError, dict(old, native_sha256='0' * 64), wheels)
assert refused(RuntimeError, new)
assert 'legophys' not in sys.modules
assert d.engine(new, wheels)._native.BUILD == 'new'
''')
