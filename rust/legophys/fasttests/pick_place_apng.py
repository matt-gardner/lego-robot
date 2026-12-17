"""Assemble pick_place_video.py raw frames (RAW_DIR/meta.json + frames.rgb) into an animated PNG (APNG), each frame
labelled with the engine version and sim time, plus a legend; also writes OUT_mid.png. System python3 + PIL only.
Frames are palette-quantised (256 colours, shared adaptive palette per frame) to keep the APNG small.
usage: python3 pick_place_apng.py RAW_DIR OUT.png [--fps 30] [--speed N]"""
import json, os, sys
from PIL import Image, ImageDraw

args = sys.argv
src, out = args[1], args[2]
fps = float(args[args.index("--fps") + 1]) if "--fps" in args else 30.0
speed = int(args[args.index("--speed") + 1]) if "--speed" in args else 1
meta = json.load(open(os.path.join(src, "meta.json")))
W, H, T, times = meta["W"], meta["H"], meta["T"], meta["times_s"]
res = meta["result"]
n = W * H * 3
fh = open(os.path.join(src, "frames.rgb"), "rb")
frames = []
outcome = "PLACED (resting on support studs)" if res["top_seated"] else "NOT placed"
for t in range(0, T, speed):
    fh.seek(t * n)
    im = Image.frombytes("RGB", (W, H), fh.read(n))
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, W, 34], fill=(0, 0, 0))
    sp = f"  ({speed}x)" if speed > 1 else ""
    mode = "   smooth (min-jerk) arm goals" if meta.get("mode") == "smooth" else ""
    dr.text((6, 4), f"{meta['version']}   t = {times[t]:6.3f} s{sp}   stack_place_3003_on_3003{mode}", fill=(255, 255, 255))
    dr.text((6, 19), "magenta = target brick    green = target location", fill=(255, 120, 255))
    dr.text((W - 220, 19), f"end: {outcome}", fill=(120, 255, 120) if res["top_seated"] else (255, 120, 120))
    frames.append(im.quantize(colors=256, method=Image.Quantize.MEDIANCUT))
ms = int(round(1000 * speed / fps / speed))
frames[0].save(out, save_all=True, append_images=frames[1:], duration=ms, loop=0, format="PNG", optimize=False)
mid = out[:-4] + "_mid.png"
fh.seek((T // 2) * n)
frames[len(frames) // 2].convert("RGB").save(mid)
print("wrote", out, os.path.getsize(out), "bytes", len(frames), "frames;", mid)
