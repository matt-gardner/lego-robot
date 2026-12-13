"""Measure persistent Metal renderer queues concurrently with local MPS SFT."""
import argparse
import json
import logging
import multiprocessing as mp
import os
from pathlib import Path
import queue
import resource
import signal
import statistics
import subprocess
import sys
import time

import cv2
import mujoco
import numpy as np

from so101.pathtrace_pile import DEFAULT_PROFILE
from so101.pathtrace_recordings import FrameRenderer, restore_pose


def worker(model_path, samples, scenes, denoise_strength, denoise_threads, requests, results):
    if denoise_strength:
        cv2.setNumThreads(denoise_threads)
    model = mujoco.MjModel.from_binary_path(str(model_path))
    pose = np.asarray(json.loads(
        (model_path.parent / "integration_state.json").read_text(),
    )["qpos"])
    pose[:5] = [.134, -1.650, 1.154, 1.335, -2.134]
    profile = json.loads(DEFAULT_PROFILE.read_text())
    profile.update(samples=samples, threads=1)
    renderers = [FrameRenderer(model, profile, variant="metal_ad_rgb", reuse_meshes=True)
                 for _ in range(scenes)]
    data = mujoco.MjData(model)
    for renderer in renderers:
        restore_pose(model, data, {"qpos": pose.tolist()})
        for frame in range(3):
            renderer.render(data, frame)
    results.put({"ready": True})
    index = 0
    while (request := requests.get()) is not None:
        frame, submitted = request
        started = time.time()
        shifted = pose.copy()
        shifted[0] += .001 * ((index // scenes) % 8)
        restore_pose(model, data, {"qpos": shifted.tolist()})
        scene_index = index % scenes
        pixels = renderers[scene_index].render(data, frame)
        index += 1
        rendered = time.time()
        if denoise_strength:
            pixels = cv2.fastNlMeansDenoisingColored(
                pixels, None, denoise_strength, denoise_strength, 7, 21,
            )
        results.put({
            "submitted": submitted, "started": started, "completed": time.time(),
            "shape": list(pixels.shape),
            "pid": os.getpid(),
            "scene_index": scene_index,
            "pose_offset": float(shifted[0] - pose[0]),
            "denoise_seconds": time.time() - rendered if denoise_strength else 0,
            "rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, nargs="+", default=[0, 1, 4, 8])
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--denoise-strength", type=float, default=0,
                        help="Optional CPU NLMeans quality/contention experiment")
    parser.add_argument("--denoise-threads", type=int, default=1)
    parser.add_argument("--scenes-per-worker", type=int, default=1)
    parser.add_argument("--target-fps", type=float, default=60)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--render-only-seconds", type=float, default=0)
    parser.add_argument("--benchmark-only-allow-unadmitted", action="store_true")
    args = parser.parse_args()
    if args.denoise_threads < 1:
        raise ValueError("Denoiser thread count must be positive")
    if args.benchmark_only_allow_unadmitted:
        root = Path(__file__).resolve().parents[1] / "outputs"
        if not args.output.resolve().is_relative_to(root) or args.output.resolve() == root:
            raise ValueError("Benchmark-only checkpoints must stay inside outputs/")
        logging.getLogger(__name__).warning("BENCHMARK ONLY: unadmitted throughput inputs enabled")
    args.output.mkdir(parents=True, exist_ok=False)
    if args.benchmark_only_allow_unadmitted:
        (args.output / "benchmark_only.json").write_text('{"benchmark_only": true}\n')
    context = mp.get_context("spawn")
    summaries = []
    for count in args.workers:
        run = args.output / f"n{count}"
        run.mkdir()
        results = context.Queue()
        requests = [context.Queue(maxsize=2) for _ in range(count)]
        processes = [context.Process(
            target=worker,
            args=(args.data_root / "lego-canonical/piles/pile_0104/model.mjb",
                  args.samples, args.scenes_per_worker, args.denoise_strength,
                  args.denoise_threads, request, results),
        ) for request in requests]
        trainer = None
        log = (run / "training.log").open("w")
        rows = []
        try:
            for process in processes:
                process.start()
            deadline = time.monotonic() + 180
            ready = 0
            while ready < count:
                if any(p.exitcode is not None for p in processes):
                    raise RuntimeError("Renderer initialization failed")
                if time.monotonic() > deadline:
                    raise TimeoutError("Renderer initialization timed out")
                try:
                    ready += int(results.get(timeout=1).get("ready", False))
                except queue.Empty:
                    pass
            started = time.time()
            if not args.render_only_seconds:
                env = dict(os.environ, HF_HOME=str(args.data_root / "hf"),
                           HF_HUB_OFFLINE="1", PYTHONUNBUFFERED="1")
                trainer = subprocess.Popen([
                    sys.executable, "scripts/benchmark_local_sft.py",
                    "--data-root", str(args.data_root), "--device", "mps",
                    "--batch-sizes", "64", "--micro-batch-size", "8",
                    "--gradient-accumulation", "--steps", str(args.steps),
                    "--output", str(run / "sft"),
                ] + (["--benchmark-only-allow-unadmitted"]
                     if args.benchmark_only_allow_unadmitted else []),
                    env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            frame = 0
            next_frame = time.monotonic()
            deadline = time.monotonic() + (args.render_only_seconds or 900)
            while time.monotonic() < deadline:
                if trainer is not None and trainer.poll() is not None:
                    break
                if count and time.monotonic() >= next_frame:
                    try:
                        requests[frame % count].put_nowait((frame, time.time()))
                        frame += 1
                        next_frame = max(next_frame + 1 / args.target_fps,
                                         time.monotonic() - .1)
                    except queue.Full:
                        pass
                while True:
                    try:
                        rows.append(results.get_nowait())
                    except queue.Empty:
                        break
                if any(p.exitcode is not None for p in processes):
                    raise RuntimeError("Renderer worker exited unexpectedly")
                time.sleep(.001)
            if trainer is not None:
                if trainer.poll() is None:
                    raise TimeoutError("Training exceeded 900 seconds")
                if trainer.returncode:
                    raise RuntimeError(f"Training failed; see {run / 'training.log'}")
            ended = time.time()
            summary = {
                "workers": count, "samples": args.samples,
                "benchmark_only": args.benchmark_only_allow_unadmitted,
                "denoise_strength": args.denoise_strength,
                "denoise_threads_per_worker": args.denoise_threads if args.denoise_strength else 0,
                "scenes_per_worker": args.scenes_per_worker,
                "target_fps": args.target_fps, "rendered_frames": len(rows),
                "elapsed_seconds": ended - started,
                "render_fps": len(rows) / (ended - started),
                "median_denoise_seconds": statistics.median(
                    r["denoise_seconds"] for r in rows
                ) if rows else 0,
                "distinct_pose_offsets": sorted({round(r["pose_offset"], 6) for r in rows}),
                "scenes_rendered_per_worker": {
                    str(pid): sorted({r["scene_index"] for r in rows if r["pid"] == pid})
                    for pid in {r["pid"] for r in rows}
                },
                "worker_peak_rss_bytes": max((r["rss_bytes"] for r in rows), default=0),
                "sum_worker_peak_rss_bytes": sum(
                    max(r["rss_bytes"] for r in rows if r["pid"] == pid)
                    for pid in {r["pid"] for r in rows}
                ),
            }
            if trainer is not None:
                summary["training"] = json.loads((run / "sft/summary.json").read_text())[0]
                if summary["training"]["status"] != "completed":
                    raise RuntimeError("Training benchmark did not complete")
                steps = json.loads((run / "sft/b64/sft_training.json").read_text())["steps"]
                begin = steps[1]["completed_at"] - steps[1]["step_seconds"]
                end = steps[-1]["completed_at"]
                active = [r for r in rows if begin <= r["completed"] <= end]
                summary["steady_training_render_fps"] = len(active) / (end - begin)
            for row in rows:
                row["benchmark_only"] = args.benchmark_only_allow_unadmitted
            (run / "frames.json").write_text(json.dumps(rows, indent=2) + "\n")
            summaries.append(summary)
            (args.output / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
            print(json.dumps(summary), flush=True)
        finally:
            if trainer is not None and trainer.poll() is None:
                os.killpg(trainer.pid, signal.SIGTERM)
                trainer.wait(timeout=30)
            for process in processes:
                if process.is_alive():
                    process.terminate()
                process.join(timeout=30)
            log.close()


if __name__ == "__main__":
    main()
