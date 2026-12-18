"""Stills of a pile at a placement with the arm at home (pp_render, the clip renderer): still_render.py PLAN.jsonl OUTPREFIX
Tints the uncovered top parts orange, labels them with their index (PIL, projected with the free-camera model),
draws reach arcs (0.14/0.29 m) on the table. Writes OUTPREFIX_{follow,robot,top}.png."""
import json, math, os, subprocess, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
plan = json.loads(open(sys.argv[1]).read().splitlines()[-1])
pref = sys.argv[2]
os.environ.update(PILE=plan["pile"], OFFX=repr(plan["OFFX"]), OFFY=repr(plan["OFFY"]), PILE_YAW_DEG=repr(plan["PILE_YAW_DEG"]))
import pile_pick as _pp
_pp.PILE = Path(plan["pile"])
_pp.OFFSET[:] = [plan["OFFX"], plan["OFFY"], 0.0]
_pp.YAW[0] = math.radians(plan["PILE_YAW_DEG"])
import dense_audit
w, robot, pile, texts, rim = _pp.build()
B = np.asarray(w.poses()); q = np.asarray(w.joints(), float); L = np.asarray(w.arm_poses(), float)
rows, n, _ = dense_audit.audit(Path(plan["pile"]))
unc = [r["i"] for r in rows]
locs = [_pp.shape_points(t) for t in texts]
ctrs = {i: (locs[i] @ _pp.quat_rot(B[i][3:]).T + B[i][:3]).mean(0) for i in unc}
npz = pref + "_still.npz"
T = unc[0]
np.savez(npz, t=np.array([0.0]), q=q[None], links=L[None], bodies=B[None], phase=np.array(["home"]), touch="[]",
         texts=json.dumps(texts), cmd=q[None], tick_phase=np.array(["home"]), target=T, goal=np.r_[0, 0, -1, 1, 0, 0, 0],
         rim=json.dumps(rim), result=json.dumps(dict(pile=plan["pile"], part="")), version="still")
c = np.vstack(list(ctrs.values())).mean(0)
views = dict(follow=[c[0], c[1], 0.04, 0.2 * 1.6, 240, -30], robot=[c[0], c[1], 0.03, 0.42, 180 + math.degrees(math.atan2(c[1], c[0])), -18],
             top=[c[0] - 0.05, c[1], 0.0, 0.62, 180 + math.degrees(math.atan2(c[1], c[0])), -89])
W_, H_ = 960, 720
from PIL import Image, ImageDraw
for name, v in views.items():
    raw = pref + "_raw_" + name
    env = dict(os.environ, TINT=",".join(map(str, unc)), NO_BOX="1", ARCS="0.14,0.29",
               MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", EGL_PLATFORM="surfaceless")
    subprocess.run([sys.executable, str(HERE / "pp_render.py"), npz, raw, "--size", f"{W_}x{H_}", "--cam", ",".join(map(str, v))], env=env, check=True)
    im = Image.frombytes("RGB", (W_, H_), open(raw + "/frames.rgb", "rb").read(W_ * H_ * 3))
    dr = ImageDraw.Draw(im)
    look, dist, az, el = np.array(v[:3]), v[3], math.radians(v[4]), math.radians(v[5])
    fwd = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    pos = look - fwd * dist
    right = np.cross(fwd, [0, 0, 1.0]); right /= np.linalg.norm(right); up = np.cross(right, fwd)
    f = (H_ / 2) / math.tan(math.radians(45) / 2)
    for i, p in ctrs.items():
        d_ = p - pos; z = d_ @ fwd
        if z <= 0:
            continue
        x, y = W_ / 2 + f * (d_ @ right) / z, H_ / 2 - f * (d_ @ up) / z
        dr.text((x - 6, y - 6), str(i), fill=(0, 0, 0))
    dr.rectangle([0, 0, W_, 34], fill=(0, 0, 0))
    dr.text((6, 4), f"{Path(plan['pile']).parent.name}  placement yaw {plan['PILE_YAW_DEG']:.0f} deg, offset ({plan['OFFX']:.3f}, {plan['OFFY']:.3f}) m, arm at home  view: {name}", fill=(255, 255, 255))
    dr.text((6, 18), "orange = uncovered top parts (index labels); red arcs on table = reach r 0.14 / 0.29 m from the base axis", fill=(255, 200, 120))
    im.save(f"{pref}_{name}.png")
    print("wrote", f"{pref}_{name}.png")
