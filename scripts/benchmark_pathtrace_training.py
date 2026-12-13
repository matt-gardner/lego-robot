"""Benchmark path-traced wrist RGB for training: replay exactness, speed, memory, quality, size.

Records a short physics trajectory (per-frame qpos only), renders it live, re-renders it from
the saved qpos in a fresh MjData, and compares pixels. Then times the online renderer
(`so101.rl_renderer.PathtraceSimulation`'s FrameRenderer path, 320x240) across sample counts
and thread counts, compares each sample count against a 1024-spp reference, times a reuse-scene
mode (Mitsuba scene built once; per frame only mesh vertices and camera update), and reports
encoded bytes per frame. Writes images and `results.json` under --output.

Linux CPU (LLVM):

    PYTHONPATH=src python scripts/benchmark_pathtrace_training.py \
        --model-root <robot-model> --scene-mjb <lego-canonical>/piles/pile_0104/model.mjb \
        --output /tmp/pathtrace-bench --threads 8 32 --samples 1 4 16 64 256

Mac Studio GPU (Mitsuba >= 3.9 ships metal_ad_rgb; MuJoCo must equal the pile's
integration_state.json physics_version, 3.17.0), in a throwaway venv outside the project .venv:

    python3 -m venv /tmp/pt-metal && /tmp/pt-metal/bin/pip install "mitsuba>=3.9" \
        "mujoco==3.17.0" numpy opencv-python-headless
    PYTHONPATH=src /tmp/pt-metal/bin/python scripts/benchmark_pathtrace_training.py \
        --model-root <robot-model> --scene-mjb <lego-canonical>/piles/pile_0104/model.mjb \
        --output /tmp/pathtrace-metal --variant metal_ad_rgb --threads 1 \
        --samples 1 4 16 64 256 --frames 8
"""

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np

from so101.pathtrace_pile import DEFAULT_PROFILE
from so101.pathtrace_recordings import FrameRenderer, cad_render_xml, restore_pose, visible_geoms
from so101.rl_renderer import compile_visual_model
from so101.robot_sim import scene_xml


def peak_rss_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2**20 if sys.platform == "darwin" else peak / 1024


def psnr(image: np.ndarray, reference: np.ndarray) -> float:
    error = np.mean((image.astype(float) - reference.astype(float)) ** 2)
    return float("inf") if error == 0 else float(10 * np.log10(255 ** 2 / error))


def record_trajectory(model, frames: int, stride: int) -> list[np.ndarray]:
    """Drive arm joints smoothly with physics stepping; keep only qpos per saved frame."""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    rng = np.random.default_rng(0)
    goal = rng.uniform(-.4, .4, model.nu)
    poses = []
    for frame in range(frames):
        for _ in range(stride):
            data.ctrl[:] = goal * min(1, (frame + 1) / frames)
            mujoco.mj_step(model, data)
        poses.append(data.qpos.copy())
    return poses


def reuse_scene_benchmark(renderer, model, poses, args) -> list[dict]:
    """Build the Mitsuba scene once, then per frame update only mesh vertices and the camera."""
    mi = renderer.mi
    captured = {}
    load_dict, render = mi.load_dict, mi.render
    mi.load_dict = lambda value, *a, **k: captured.setdefault("scene", load_dict(value, *a, **k)) \
        if isinstance(value, dict) and value.get("type") == "scene" else load_dict(value, *a, **k)
    mi.render = lambda scene, *a, **k: render(scene, *a, **k)
    data = mujoco.MjData(model)
    rows = []
    try:
        for samples in (s for s in args.samples if s >= 4):
            renderer.profile["samples"] = samples
            captured.clear()
            restore_pose(model, data, {"qpos": poses[0].tolist()})
            renderer.render(data, 0)
            scene = captured["scene"]
            params = mi.traverse(scene)
            camera = model.camera("wrist_cam").id
            seconds, psnrs = [], []
            for index, pose in enumerate(poses[1:], 1):
                restore_pose(model, data, {"qpos": pose.tolist()})
                started = time.perf_counter()
                for geom, (vertices, normals) in renderer.meshes.items():
                    rotation = data.geom_xmat[geom].reshape(3, 3)
                    params[f"geom_{geom}.vertex_positions"] = (
                        vertices @ rotation.T + data.geom_xpos[geom]).astype("float32").ravel()
                    params[f"geom_{geom}.vertex_normals"] = (normals @ rotation.T).astype("float32").ravel()
                rotation, origin = data.cam_xmat[camera].reshape(3, 3), data.cam_xpos[camera]
                params["sensor.to_world"] = mi.ScalarTransform4f.look_at(
                    origin=origin, target=origin - rotation[:, 2], up=rotation[:, 1])
                params.update()
                image = render(scene, seed=renderer.profile["seed"] + index, spp=samples)
                image = np.asarray(mi.Bitmap(image * renderer.profile["exposure_gain"]).convert(
                    mi.Bitmap.PixelFormat.RGB, mi.Struct.Type.UInt8, srgb_gamma=True))
                seconds.append(time.perf_counter() - started)
                rebuilt = renderer.render(data, index)
                psnrs.append(psnr(image, rebuilt))
            rows.append({"samples": samples, "median_seconds": float(np.median(seconds)),
                         "min_psnr_vs_full_rebuild_db": float(min(psnrs))})
    finally:
        mi.load_dict, mi.render = load_dict, render
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--scene-mjb", type=Path,
                        help="Saved pile model.mjb with sibling integration_state.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", default="llvm_ad_rgb",
                        choices=("llvm_ad_rgb", "cuda_ad_rgb", "metal_ad_rgb"))
    parser.add_argument("--samples", type=int, nargs="+", default=[1, 4, 16, 64, 256])
    parser.add_argument("--threads", type=int, nargs="+", default=[4, 8, 16])
    parser.add_argument("--reference-samples", type=int, default=1024)
    parser.add_argument("--frames", type=int, default=6)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    if args.scene_mjb is None:
        xml = cad_render_xml(scene_xml(args.model_root), (args.model_root / "so101.xml").read_text())
        model = compile_visual_model(xml)
        poses = record_trajectory(model, args.frames, stride=50)
    else:
        # Saved pile scene: replay a sweep of the arm over the settled pile.
        model = mujoco.MjModel.from_binary_path(str(args.scene_mjb))
        # Saved pile models can have a huge stat.extent, making near_clip (znear * extent)
        # exceed the camera-to-pile distance; use the RL scene's clip range instead.
        results_extent = float(model.stat.extent)
        model.stat.extent = 1.375
        settled = np.asarray(json.loads(
            (args.scene_mjb.parent / "integration_state.json").read_text())["qpos"])
        # Arm pose found by kinematic search to aim the wrist camera at the pile centre.
        settled[:5] = [0.134, -1.650, 1.154, 1.335, -2.134]
        poses = []
        for frame in range(args.frames):
            pose = settled.copy()
            pose[:5] += np.linspace(-.05, .05, 5) * frame / max(1, args.frames - 1)
            poses.append(pose)
    profile = json.loads(DEFAULT_PROFILE.read_bytes())
    profile.update(width=320, height=240, threads=max(args.threads), samples=16)
    # FrameRenderer only admits llvm/cuda; Metal (Mitsuba >= 3.9 on macOS) is switched in after
    # construction, which only sets the variant and thread count before lazy mesh creation.
    renderer = FrameRenderer(model, profile, reuse_meshes=True,
                             variant="llvm_ad_rgb" if args.variant == "metal_ad_rgb" else args.variant)
    if args.variant == "metal_ad_rgb":
        renderer.mi.set_variant("metal_ad_rgb")
        renderer.variant = "metal_ad_rgb"
    results = {"variant": args.variant, "mitsuba": renderer.mi.__version__,
               "mujoco": mujoco.__version__, "resolution": [320, 240],
               "scene": str(args.scene_mjb or args.model_root),
               "saved_stat_extent": results_extent if args.scene_mjb else None,
               "visible_geoms": len(renderer.visible)}

    # 1. Exact replay: live render vs re-render from saved qpos in fresh MjData.
    live = mujoco.MjData(model)
    live_images = []
    for index, pose in enumerate(poses):
        live.qpos[:] = pose
        mujoco.mj_forward(model, live)
        live_images.append(renderer.render(live, index))
    replay = []
    for index, pose in enumerate(poses):
        fresh = mujoco.MjData(model)
        restore_pose(model, fresh, {"qpos": pose.tolist()})
        replay.append(renderer.render(fresh, index))
    results["replay"] = {
        "frames": len(poses),
        "identical_frames": sum(np.array_equal(a, b) for a, b in zip(live_images, replay)),
        "max_abs_pixel_difference": int(max(np.abs(a.astype(int) - b).max()
                                            for a, b in zip(live_images, replay))),
    }
    print("replay", results["replay"], flush=True)

    # 2-3. Timing/memory per spp and threads; quality against the reference.
    data = mujoco.MjData(model)
    restore_pose(model, data, {"qpos": poses[-1].tolist()})
    renderer.visible = visible_geoms(model)
    renderer.profile["samples"] = args.reference_samples
    started = time.perf_counter()
    reference = renderer.render(data, 0)
    results["reference"] = {"samples": args.reference_samples,
                            "seconds": time.perf_counter() - started}
    cv2.imwrite(str(args.output / f"spp{args.reference_samples:04d}.png"), reference[..., ::-1])
    timings = []
    for threads in args.threads:
        if args.variant == "llvm_ad_rgb":
            import drjit as dr
            dr.set_thread_count(threads)
        for samples in args.samples:
            renderer.profile["samples"] = samples
            renderer.render(data, 1)  # warm kernel cache for this spp
            seconds = []
            for repeat in range(args.repeats):
                started = time.perf_counter()
                image = renderer.render(data, 2 + repeat)
                seconds.append(time.perf_counter() - started)
            row = {"threads": threads, "samples": samples, "median_seconds": float(np.median(seconds)),
                   "psnr_vs_reference_db": psnr(image, reference),
                   "peak_rss_mb": peak_rss_mb()}
            if threads == max(args.threads):
                cv2.imwrite(str(args.output / f"spp{samples:04d}.png"), image[..., ::-1])
                denoised = cv2.fastNlMeansDenoisingColored(image[..., ::-1], None, 7, 7, 5, 15)
                cv2.imwrite(str(args.output / f"spp{samples:04d}_nlmeans.png"), denoised)
                row["psnr_nlmeans_vs_reference_db"] = psnr(denoised[..., ::-1], reference)
                row["png_bytes"] = len(cv2.imencode(".png", image)[1])
                row["jpeg90_bytes"] = len(cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])[1])
                row["webp90_bytes"] = len(cv2.imencode(".webp", image, [cv2.IMWRITE_WEBP_QUALITY, 90])[1])
            timings.append(row)
            print(row, flush=True)
    results["timings"] = timings
    results["reuse_scene"] = reuse_scene_benchmark(renderer, model, poses, args)
    print("reuse_scene", results["reuse_scene"], flush=True)
    results["reference_png_bytes"] = len(cv2.imencode(".png", reference)[1])
    results["reference_jpeg90_bytes"] = len(
        cv2.imencode(".jpg", reference, [cv2.IMWRITE_JPEG_QUALITY, 90])[1])
    (args.output / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
