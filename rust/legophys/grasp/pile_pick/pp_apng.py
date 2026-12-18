"""Assemble pp_render.py raw frames into a labelled APNG (system python3 + PIL). usage: pp_apng.py RAW OUT.png [--speed N]"""
import json, os, sys
from PIL import Image, ImageDraw

a = sys.argv
src, out = a[1], a[2]
speed = int(a[a.index("--speed") + 1]) if "--speed" in a else 1
meta = json.load(open(os.path.join(src, "meta.json")))
W, H, T, times, phases, res = meta["W"], meta["H"], meta["T"], meta["times_s"], meta["phases"], meta["result"]
n = W * H * 3
fh = open(os.path.join(src, "frames.rgb"), "rb")
_cmd = res.get("command") or ("grasp" if res.get("grasp_hold") else "place")
if _cmd == "grasp":
    g = res["grasp_hold"]
    pick = f"picked (lift {res['lift_mm']:.0f} mm)" if res["picked"] else "pick FAILED"
    place = (f"held 1 s: in-jaw drift {g['drift_mm']:.3f} mm, {g['clear_above_pile_mm']:.1f} mm clear of the pile below - "
             + ("GRASP PASS" if res.get("grasp_pass") else "GRASP FAIL"))
    res["placed"] = bool(res.get("grasp_pass"))
elif _cmd == "view":
    v = res.get("view", {})
    pick = f"wrist camera {v.get('dist_mm_min_max', [0])[0]:.0f} mm from target, arm-part contact ticks {res['arm_part_contact_ticks']}"
    place = f"target centre offset {100 * v.get('max_center_offset_frac', 1):.1f}% of image (limit 15%) - " + ("VIEW PASS" if res["pass"] else "VIEW FAIL")
    res["picked"] = res["arm_part_contact_ticks"] == 0; res["placed"] = bool(res["pass"])
elif _cmd == "push":
    pick = f"pushed (jaws closed), target moved {res.get('target_disp_mm', 0):.1f} mm, up-face change {res.get('up_face_change_deg', 0):.2f} deg"
    place = f"{res.get('final_xy_error_mm', 99):.1f} mm from destination (limit 8) - " + ("PUSH PASS" if res["pass"] else "PUSH FAIL")
    res["picked"] = True; res["placed"] = bool(res["pass"])
else:
    pick = f"picked (lift {res['lift_mm']:.0f} mm)" if res["picked"] else "pick FAILED"
    place = (f"placed: {res['final_xy_error_mm']:.1f} mm from goal, " + (f"on its up face (tilt {res['final_up_face_tilt_deg']:.2f} deg)" if res.get('reorient') else f"tilt {res['final_tilt_deg']:.2f} deg")) if res["placed"] else "place FAILED"
nb = res["neighbours"]
frames = []
for t in range(0, T, speed):
    fh.seek(t * n)
    im = Image.frombytes("RGB", (W, H), fh.read(n))
    if "--width" in a:
        nw = int(a[a.index("--width") + 1]); im = im.resize((nw, round(H * nw / W)), Image.LANCZOS)
    dr = ImageDraw.Draw(im)
    W_ = im.size[0]
    dr.rectangle([0, 0, W_, 50], fill=(0, 0, 0))
    H_ = im.size[1]
    dr.rectangle([0, H_ - 50, W_, H_], fill=(0, 0, 0))
    sp = f"  (15 fps, real time)" if speed == 2 else (f"  ({speed}x)" if speed > 1 else "")
    dr.text((6, 4), f"{meta['version']}  t = {times[t]:6.3f} s{sp}   phase: {phases[t]}", fill=(255, 255, 255))
    dr.text((6, 19), f"SO-101 {os.environ.get('PILE_KIND', 'dense')} pile {res['pile'].split('/')[-2]}   target {res['part']}   {os.environ.get('LABEL', '')}",
            fill=(220, 220, 220))
    dr.text((6, 34), "red/magenta = target brick    green = goal", fill=(255, 120, 255))
    dr.text((6, H_ - 46), pick, fill=(120, 255, 120) if res["picked"] else (255, 120, 120))
    dr.text((6, H_ - 31), place, fill=(120, 255, 120) if res["placed"] else (255, 120, 120))
    dr.text((6, H_ - 16), f"neighbours moved >1 mm at end: {nb['n_final_gt_1mm']} (max {nb['final_disp_mm_max']:.1f} mm)", fill=(220, 220, 120))
    frames.append(im.quantize(colors=256, method=Image.Quantize.MEDIANCUT))
ms = int(round(1000 * speed / 30))
if "--mp4" in a:
    import imageio.v2 as iio, numpy as np
    wr = iio.get_writer(a[a.index("--mp4") + 1], fps=30 // speed, codec="libx264", quality=8, macro_block_size=16)
    for fr in frames:
        im = fr.convert("RGB"); w_, h_ = im.size
        im = im.resize((w_ // 16 * 16, h_ // 16 * 16))
        wr.append_data(np.asarray(im))
    wr.close()
frames[0].save(out, save_all=True, append_images=frames[1:], duration=ms, loop=0, format="PNG", optimize=False)
os.chmod(out, 0o644)
frames[len(frames) // 2].convert("RGB").save(out[:-4] + "_mid.png")
os.chmod(out[:-4] + "_mid.png", 0o644)
print("wrote", out, os.path.getsize(out), "bytes", len(frames), "frames")
