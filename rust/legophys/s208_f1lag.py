"""s208: run N ticks (wheel on PYTHONPATH; set LEGOPHYS_DIAG_F1_LAGS=1 to log F1 stale reasons).
usage: s208_f1lag.py [N]"""
import sys, json
FT = '/workspace/lego-physics-fasttests/rust/legophys/fasttests'
sys.path.insert(0, FT)
from frozen import load_state
from lp_scene import Scene
N = int(sys.argv[1]) if len(sys.argv) > 1 else 20
st = load_state(f'{FT}/states/warm067_s208_t12000.json')
sc = Scene()
for b in st['bodies']:
    p = b['pose_xyz_wxyz']; sc.add(json.load(open(b['manifest_path'])), p[:3], p[3:])
w = sc.build()
for _ in range(N):
    w.step(1)
