"""Assemble traj_frames.py raw output (DIR/meta.json + DIR/<engine>.rgb) into an animated WebP (and GIF unless
--no-gif), engines side by side, labelled with engine, frame counter and timestamp. Reads one frame at a time.
--speed N keeps every Nth frame (N x playback speed). numpy-free (system python3 + PIL).
usage: python3 traj_video.py RAW_DIR OUT_BASENAME [--fps F] [--speed N] [--no-gif]"""
import json, os, sys
from PIL import Image, ImageDraw

args = sys.argv
src, base = args[1], args[2]
fps = float(args[args.index("--fps") + 1]) if "--fps" in args else 30.0
speed = int(args[args.index("--speed") + 1]) if "--speed" in args else 1
meta = json.load(open(os.path.join(src, "meta.json")))
W, H, engines, times = meta["W"], meta["H"], meta["engines"], meta["times_s"]
T = min(meta["T"].values())
n = W * H * 3
fh = {e: open(os.path.join(src, f"{e}.rgb"), "rb") for e in engines}
frames = []
for t in range(0, T, speed):
    canvas = Image.new("RGB", (W * len(engines), H))
    for j, e in enumerate(engines):
        fh[e].seek(t * n)
        im = Image.frombytes("RGB", (W, H), fh[e].read(n))
        dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, W, 22], fill=(0, 0, 0))
        sp = f"  ({speed}x)" if speed > 1 else ""
        dr.text((6, 5), f"{e}   frame {t + 1}/{T}   t = {times[t]:.2f} s{sp}   red = body {meta['mover']}", fill=(255, 255, 255))
        canvas.paste(im, (j * W, 0))
    frames.append(canvas)
ms = int(round(1000 / fps))
frames[0].save(base + ".webp", save_all=True, append_images=frames[1:], duration=ms, loop=0, quality=75, method=4)
if "--no-gif" not in args:
    frames[0].save(base + ".gif", save_all=True, append_images=frames[1:], duration=ms, loop=0)
frames[len(frames) // 2].save(base + "_mid.png")
print("wrote", base + ".webp", len(frames), "frames", f"speed {speed}x")
