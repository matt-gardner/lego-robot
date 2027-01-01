"""Digest of what a checkout draws from the winner's corrections, and of the state it saves. usage: draw_digest.py CHECKOUT"""
import hashlib
import json
import os
from pathlib import Path
import sys

sys.path[:0] = [sys.argv[1] + '/src']
from so101.control_model.rolling_resident import Snapshot
from so101.corrections import CorrectionWindows

windows = CorrectionWindows(Snapshot(Path(os.environ['LEGO_ROOT']) / 'data/corrections/round-4-B-without-faulty/sft'), 61000, .8, 2, .5, 0, .5)
drawn = [windows.draw(16) for _ in range(1000)]
print(hashlib.sha256(json.dumps(drawn).encode()).hexdigest()[:16], hashlib.sha256(json.dumps(windows.state(), sort_keys=True).encode()).hexdigest()[:16], sys.modules['so101.corrections'].__file__.split('/')[-4])
