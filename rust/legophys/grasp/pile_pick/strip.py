"""Frame strip for a pp_record npz: 6 frames at phase boundaries (descend start, close start, close end, lift end,
transport mid, final), rendered with pp_render.py (MuJoCo kinematics only), tiled into one PNG with labels.
usage: MUJOCO_GL=egl strip.py RUN.npz OUT.png [cam]"""
import json, os, subprocess, sys, tempfile
import numpy as np
import struct, zlib
def save_png(path, a):
    h, w, _ = a.shape
    raw = b"".join(b"\x00" + a[y].tobytes() for y in range(h))
    ch = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    open(path, "wb").write(b"\x89PNG\r\n\x1a\n" + ch(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + ch(b"IDAT", zlib.compress(raw, 6)) + ch(b"IEND", b""))
HERE = os.path.dirname(os.path.abspath(__file__))
npz, out = sys.argv[1], sys.argv[2]
cam = sys.argv[3] if len(sys.argv) > 3 else None
d = np.load(npz, allow_pickle=True); ph = list(d["phase"]); t = d["t"]
def first(p):
    return next((i for i, x in enumerate(ph) if x == p), None)
def last(p):
    return max((i for i, x in enumerate(ph) if x == p), default=None)
idx = [first("descend"), first("close"), last("close"), last("lift"), (first("transport") + last("transport")) // 2 if first("transport") else None, len(ph) - 1]
idx = [i for i in idx if i is not None]
W, H = 480, 360
tiles = []
for i in idx:
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ, FRAMES=f"{i}:{i+1}", MUJOCO_GL="egl")
        cmd = [sys.executable, os.path.join(HERE, "pp_render.py"), npz, tmp, "--size", f"{W}x{H}"] + (["--cam", cam] if cam else [])
        subprocess.run(cmd, env=env, check=True, capture_output=True)
        raw = np.fromfile(os.path.join(tmp, "frames.rgb"), dtype=np.uint8)[: W * H * 3].reshape(H, W, 3)
        tiles.append(raw[::-1].copy() if os.environ.get("FLIP") else raw)
        print(f"tile {len(tiles)}: t={t[i]:.2f}s {ph[i]}")
rows = (len(tiles) + 2) // 3
S = np.zeros((H * rows, W * 3, 3), np.uint8)
for k, im in enumerate(tiles):
    S[(k // 3) * H:(k // 3 + 1) * H, (k % 3) * W:(k % 3 + 1) * W] = im
save_png(out, S); print(out)
