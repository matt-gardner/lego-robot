"""Arm robot-only 8+8 and N6 52-fixture guards only (accept_065.py steps 9-10, same gates).
usage: arm_n6.py TEST_BINARY OUTDIR"""
import hashlib, os, subprocess, sys, json
from pathlib import Path
sys.path.insert(0, '/workspace/lego-physics-0.6.4-f3f2f1/rust/legophys')
import accept_065 as A

tb, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
e = dict(os.environ, ARM_APPEND_FIXTURE=str(A.ARM / 'fixture'), ARM_APPEND_OUTPUT=str(out / 'robot-only.jsonl'))
r = subprocess.run([tb, '--exact', 'pile::python::arm_catalog_append::arm_catalog_robot_only_bit_guard',
                    '--ignored', '--nocapture', '--test-threads=1'], env=e, capture_output=True, text=True, timeout=600)
same = r.returncode == 0 and (out / 'robot-only.jsonl').read_bytes() == (A.ARM / 'before/robot-only.jsonl').read_bytes()
res = {'test_binary_sha': sha(tb), 'arm_robot_only_8plus8': same, 'rc_arm': r.returncode}
lst = subprocess.run([tb, '--list', '--ignored'], capture_output=True, text=True).stdout
name = next(x.rsplit(': ', 1)[0] for x in lst.splitlines() if 'reference_hinge_n6_packet' in x)
e = dict(os.environ, HINGE_N6_OUTPUT=str(out / 'n6.json'),
         HINGE_ROBOT_XML=str(A.DATA / 'lego-canonical/piles/assets/robot-model/so101.xml'),
         HINGE_N6_STATES=str(A.OUT / 'physics-reference-suite-v1/baseline-001/rust-states.jsonl'))
r = subprocess.run([tb, '--exact', name, '--ignored', '--nocapture', '--test-threads=1'], env=e,
                   capture_output=True, text=True, timeout=600)
res['n6_52_fixture'] = r.returncode == 0 and sha(out / 'n6.json') == A.N6_SHA
res['rc_n6'] = r.returncode
print(json.dumps(res))
(out / 'arm_n6.json').write_text(json.dumps(res) + '\n')
