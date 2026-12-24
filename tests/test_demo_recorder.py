"""Runs recorder_checks.py, episode_checks.py and episode_server_checks.py, each in a process of its own.

The physics engine fixes its settings when it is first imported, and other tests in this suite import it with
different ones. For one check: python -m pytest tests/recorder_checks.py -k NAME
"""
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

FOLDER = Path(__file__).parent


@pytest.mark.parametrize('name', ('recorder_checks', 'episode_checks', 'episode_server_checks'))
def test_checks_pass_in_their_own_process(name):
    environment = {name: value for name, value in os.environ.items() if not name.startswith(('LEGOPHYS_', 'PYTEST_'))}
    environment['PYTHONPATH'] = os.pathsep.join([str(FOLDER.parent / 'src'), environment.get('PYTHONPATH', '')])
    result = subprocess.run([sys.executable, '-m', 'pytest', '-q', '-rs', '-p', 'no:cacheprovider', str(FOLDER / f'{name}.py')],
                            capture_output=True, text=True, env=environment, cwd=FOLDER.parent)
    assert result.returncode == 0, result.stdout + result.stderr
    print(result.stdout)
    if skipped := re.search(r'(\d+) skipped', result.stdout):
        pytest.skip(f'{skipped[0]} without the pinned engine, robot model or camera; the other checks passed')
