"""Benchmark from-scratch SFT throughput on the local machine (e.g. MPS on a Mac).

Trains fresh entity modules on pretrained SmolVLA for a few updates per batch
size and reports steady-state step time, samples/s, data-loading share and
memory. The default input is the small path-traced grasp-window collection;
its loss values are meaningless for model quality.
"""
import argparse
import json
import logging
from pathlib import Path
import resource
import statistics
import subprocess
import sys
import tempfile

from so101.episode_storage import require_training_admission

CONTAINER_PILES = "/mnt/dockyard/lego-robot-data/piles/"
DEFAULT_COLLECTION = "sft/50d51bd1-continuous-grasp-v1/qualified-collection-v4/collection.json"


def portable_collection(data_root: Path, destination: Path, *,
                        benchmark_only_allow_unadmitted: bool = False) -> Path:
    piles = data_root / "lego-canonical/piles"
    text = (piles / DEFAULT_COLLECTION).read_text().replace(CONTAINER_PILES, str(piles) + "/")
    sources = json.loads(text)["successful_episodes"]
    for source in sources:
        if not (Path(source) / "frames.jsonl").exists():
            raise FileNotFoundError(f"Episode not found under data root: {source}")
    if benchmark_only_allow_unadmitted:
        logging.getLogger(__name__).warning("BENCHMARK ONLY: using unadmitted throughput inputs")
        catalog = json.loads(text)
        catalog["benchmark_only"] = True
        text = json.dumps(catalog)
    else:
        require_training_admission(sources)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "collection.json").write_text(text)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("../lego-robot-data"))
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="mps")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[8, 32, 64, 128])
    parser.add_argument("--micro-batch-size", type=int, default=16)
    parser.add_argument("--gradient-accumulation", action="store_true",
                        help="Backpropagate each microbatch without activation recomputation")
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--output", type=Path, default=Path("outputs/local_sft_benchmark"))
    parser.add_argument("--benchmark-only-allow-unadmitted", action="store_true")
    args = parser.parse_args()
    if args.steps < 3:
        raise ValueError("Use at least three steps so the first update can be excluded")
    if args.benchmark_only_allow_unadmitted:
        root = Path(__file__).resolve().parents[1] / "outputs"
        if not args.output.resolve().is_relative_to(root) or args.output.resolve() == root:
            raise ValueError("Benchmark-only checkpoints must stay inside outputs/")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.benchmark_only_allow_unadmitted:
        (args.output / "benchmark_only.json").write_text('{"benchmark_only": true}\n')
    results = []
    with tempfile.TemporaryDirectory() as temporary:
        collection = portable_collection(
            args.data_root.resolve(), Path(temporary) / "collection",
            benchmark_only_allow_unadmitted=args.benchmark_only_allow_unadmitted,
        )
        for batch_size in args.batch_sizes:
            run = args.output / f"b{batch_size}"
            if run.exists():
                raise FileExistsError(f"{run} exists; choose a fresh --output")
            command = [
                sys.executable, "-m", "so101.train_entity_sim",
                "--collection", str(collection), "--output", str(run),
                "--pretrained", "lerobot/smolvla_base", "--steps", str(args.steps),
                "--batch-size", str(batch_size), "--micro-batch-size", str(args.micro_batch_size),
                "--depth-mode", "known", "--device", args.device, "--no-paired-batches",
                "--learning-rate", "1e-5", "--seed", "61000",
                "--training-state", str(run / "training_state.pt"),
                "--checkpoint-interval", str(args.steps + 1),
            ] + (["--gradient-accumulation"] if args.gradient_accumulation else [])
            if args.benchmark_only_allow_unadmitted:
                command.append("--benchmark-only-allow-unadmitted")
            completed = subprocess.run(command)
            peak_rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
            log_path = run / "sft_training.json"
            rows = json.loads(log_path.read_text())["steps"][1:] if log_path.exists() else []
            if completed.returncode or not rows:
                results.append({"batch_size": batch_size, "status": "failed",
                                "returncode": completed.returncode,
                                "benchmark_only": args.benchmark_only_allow_unadmitted})
                print(json.dumps(results[-1]), flush=True)
                continue
            step = statistics.median(row["step_seconds"] for row in rows)
            data = statistics.median(row["data_seconds"] for row in rows)
            results.append({
                "batch_size": batch_size, "status": "completed", "device": args.device,
                "benchmark_only": args.benchmark_only_allow_unadmitted,
                "micro_batch_size": min(batch_size, args.micro_batch_size),
                "gradient_accumulation": args.gradient_accumulation,
                "measured_updates": len(rows), "median_step_seconds": step,
                "samples_per_second": batch_size / step, "median_data_seconds": data,
                "data_fraction": data / step,
                "mps_driver_allocated_bytes_max": max(
                    (row.get("mps_driver_allocated_bytes", 0) for row in rows), default=0),
                "cuda_peak_allocated_bytes": max(
                    (row.get("device_peak_allocated_bytes", 0) for row in rows), default=0),
                # ru_maxrss is bytes on macOS, KiB on Linux; max over all children so far.
                "children_max_rss_raw": peak_rss, "platform": sys.platform,
            })
            print(json.dumps(results[-1]), flush=True)
    (args.output / "summary.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
