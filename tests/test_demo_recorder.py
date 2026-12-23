"""Runs recorder_checks.py in a process of its own.

The physics engine fixes its settings when it is first imported, and other tests in this suite import it with
different ones. For one check: python -m pytest tests/recorder_checks.py -k NAME
"""
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

CHECKS = Path(__file__).with_name('recorder_checks.py')


def test_recorder_checks_pass_in_their_own_process():
    environment = {name: value for name, value in os.environ.items() if not name.startswith(('LEGOPHYS_', 'PYTEST_'))}
    environment['PYTHONPATH'] = os.pathsep.join([str(CHECKS.parents[1] / 'src'), environment.get('PYTHONPATH', '')])
    result = subprocess.run([sys.executable, '-m', 'pytest', '-q', '-rs', '-p', 'no:cacheprovider', str(CHECKS)],
                            capture_output=True, text=True, env=environment, cwd=CHECKS.parents[1])
    assert result.returncode == 0, result.stdout + result.stderr
    print(result.stdout)
    if skipped := re.search(r'(\d+) skipped', result.stdout):
        pytest.skip(f'{skipped[0]} without the pinned engine or robot model; the other recorder checks passed')
