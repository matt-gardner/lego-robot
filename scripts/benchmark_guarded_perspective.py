"""One bounded render-only ABBA diagnostic, launched by sync_gpu_dashboard.py.

CPU preflight freezes native04, unchanged source operations, model, original
same-host FK hashes and 16 last-B4 requests (10 fresh, 6 bounded cache hits).
No stored RGB, policy/optimizer, teacher admission or native stepping is used.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.metadata
import json
from pathlib import Path
import statistics
import subprocess
import time
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import torch

from so101.cloud_checkpoint import atomic_json
from so101.control_model.backend_update_probe import BackendUpdateProbe, identities
from so101.control_model.live_rust_input import tensor_hash, verify_consumed_images
from so101.control_model.rust_online import OnlineTeacherDataset
from so101.pathtrace_recordings import FrameRenderer, restore_pose
from so101.robot_sim import BeamSimulation
from check_guarded_perspective import check as camera_check

ROOT = Path(__file__).resolve().parents[1]
BASE = "5fac16e810c83564c6fb5f16f8090e6f26c48e72"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(source, plugin_root, *, candidate="guarded", warmup_workload=False):
    log = json.loads(source.read_text())
    identity = log["controlled_identity"]
    assert log["status"] == "completed" and len(log["steps"]) == 6
    assert (identity["actor_batch"], identity["optimizer_batch"], identity["history"]) == (2, 4, 4)
    import legophys._native as native
    assert importlib.metadata.version("legophys") == "0.4.0"
    assert digest(native.__file__) == identity["native_sha256"]
    original_source = subprocess.check_output(["git", "show", f"{BASE}:src/so101/pathtrace_recordings.py"], cwd=ROOT, text=True)
    assert hashlib.sha256(original_source.encode()).hexdigest() == identity["source_sha256"]["src/so101/pathtrace_recordings.py"]
    baseline = ast.parse(original_source)
    current = ast.parse((ROOT / "src/so101/pathtrace_recordings.py").read_text())
    def method(tree, name):
        return next(n for c in tree.body if isinstance(c, ast.ClassDef) and c.name == "FrameRenderer"
                    for n in c.body if isinstance(n, ast.FunctionDef) and n.name == name)
    # The transform producer and image operator remain the exact original AST.
    for name in ("_cache_mesh", "_update_scene", "_pixels"):
        assert ast.dump(method(baseline, name)) == ast.dump(method(current, name)), name
    # The render method has only an explicit sensor selector and invalidation key.
    reference_render = method(baseline, "render")
    candidate_render = method(current, "render")
    class Normalize(ast.NodeTransformer):
        def visit_Attribute(self, node):
            if ast.unparse(node) == "self.sensor_plugin":
                return ast.Constant(value="perspective")
            return self.generic_visit(node)
    candidate_render = Normalize().visit(candidate_render)
    config = next(n for n in candidate_render.body if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "configuration")
    assert isinstance(config.value.elts[0], ast.Constant) and config.value.elts[0].value == "perspective"
    config.value.elts.pop(0)
    assert ast.dump(reference_render) == ast.dump(candidate_render)
    fixture = log["worker_fixtures"][0]
    assert log["worker_fixtures"][1]["xml"] == fixture["xml"]
    assert digest(fixture["xml"]) == fixture["xml_sha256"]
    xml = ET.parse(fixture["xml"])
    xml.find("compiler").set("meshdir", fixture["assets"])
    model = mj.MjModel.from_xml_string(ET.tostring(xml.getroot(), encoding="unicode"))
    model.vis.quality.offsamples = 0
    names = log["worker_ready"][0]["value"]["mapping"]["body_names"]
    sim = BeamSimulation(model=model, render=False, object_names=tuple(names), distractor_names=())
    geometry = {name: hashlib.sha256(getattr(model, name).tobytes()).hexdigest() for name in identity["geometry_sha256"]}
    assert geometry == identity["geometry_sha256"]
    records = log["steps"][-1]["render_records"]
    assert log["steps"][-1]["sample_order"] == [[10, 0], [10, 1], [11, 0], [11, 1]]
    assert len(records) == 16 and sum(not r["reused_in_batch"] for r in records) == 10
    requests = []
    for r in records:
        row = log["episodes"][r["env_id"]]["observations"][r["frame_index"]]
        assert row["state_id"] == r["state_id"]
        restore_pose(model, sim.data, row)
        qhash = hashlib.sha256(sim.data.qpos.tobytes()).hexdigest()
        camera = hashlib.sha256(sim.data.cam_xpos.tobytes() + sim.data.cam_xmat.tobytes()).hexdigest()
        assert (qhash, camera) == (r["qpos_sha256"], r["camera_sha256"])
        requests.append(dict(env_id=r["env_id"], frame_index=r["frame_index"],
                             reused_in_batch=r["reused_in_batch"], state_id=r["state_id"],
                             qpos_sha256=qhash, camera_sha256=camera, row=row))
    cpu = json.loads((plugin_root / "cpu_camera_checks.json").read_text())
    assert cpu["status"] == "completed" and cpu["variant"] == "scalar_rgb" and len(cpu["cases"]) == 26
    profile = identity["renderer_profile"]
    assert (profile["width"], profile["height"], profile["samples"]) == (320, 240, 64)
    preflight = dict(status="completed", source=str(source), source_sha256=digest(source),
                     baseline_commit=BASE, baseline_renderer_sha256=identity["source_sha256"]["src/so101/pathtrace_recordings.py"],
                     original_transform_pixel_AST_exact=True, only_render_operator_change="Explicit sensor plugin and corresponding scene invalidation key",
                     native_version="0.4.0", native_sha256=digest(native.__file__),
                     geometry_sha256=geometry, renderer_profile=profile, requests=requests,
                     cpu_camera_checks_sha256=digest(plugin_root / "cpu_camera_checks.json"),
                     build_identity_sha256=digest(plugin_root / "build_identity.json"), candidate=candidate,
                     warmup_workload=warmup_workload,
                     fresh_image_budget=72 if warmup_workload else 48,
                     warmup_predeclared="If enabled, BEFORE ABBA warm BOTH arms with2prime+same10fresh requests each; retain all24images and cold-render costs separately. Unchanged16request workload/pass and8per-pass primes; never trim measured firstimages.",
                     backend=identities(), source_files={str(p.relative_to(ROOT)): digest(p) for p in
                         [Path(__file__), ROOT / "scripts/check_guarded_perspective.py", ROOT / "src/so101/pathtrace_recordings.py",
                          ROOT / "src/so101/control_model/live_rust_input.py", ROOT / "src/so101/control_model/rust_online.py",
                          ROOT / "src/so101/native" / f"{candidate}_perspective.cpp"]},
                     acceptance_predeclared={"rays": "Exact typed/raw same-host installed/reference/selected-candidate rays, differential, projection, response, device world/inverse and scalar bbox BEFORE images.",
                         "input": "All original16 requests/10fresh/6cachehits, exact original qpos/camera/geometry/profile. Fresh tensor hashes checked at stacked dataset consumer boundary.",
                         "images": "Exact uint8 and dataset tensor pair identity reported; any difference prevents exact-input acceptance. No tolerance relaxation or model-action parity claim.",
                         "performance": "Descriptive ABBA two passes per arm; seek >=5% median fullrender AND consumed-tensor pipeline improvement, not callback movement alone.",
                         "scope": "No historical gate changes or training acceptance; no policy/optimizer/steps."})
    return log, sim, requests, preflight


class TimedRenderer(FrameRenderer):
    def _update_scene(self, data):
        started = time.perf_counter()
        result = super()._update_scene(data)
        self.update_wall_s.append(time.perf_counter() - started)
        return result


def run(args, log, sim, requests, preflight):
    import mitsuba as mi
    from PIL import Image
    job_started = time.perf_counter()
    result = dict(kind="isolated camera render-only ABBA", status="starting", steps=[],
                  optimizer_updates=0, native_steps=0, policy_calls=0, preflight=preflight, passes=[], priming=[])
    path = args.output / "live_input_training.json"
    atomic_json(path, result)
    # This gate may use Metal but emits no images. A failed gate stops the job.
    result["metal_camera_check"] = camera_check(args.plugin_root, variant="metal_ad_rgb", candidate=args.candidate)
    atomic_json(args.output / "metal_camera_checks.json", result["metal_camera_check"])
    mi.file_resolver().prepend(str(args.plugin_root.resolve()))
    renderers = {}
    result["renderer_construction_s"] = {}
    for mode, plugin in (("baseline", "perspective"), ("candidate", f"so101_perspective_{args.candidate}")):
        started = time.perf_counter()
        renderers[mode] = TimedRenderer(sim.model, dict(preflight["renderer_profile"]),
                                        variant="metal_ad_rgb", reuse_meshes=True, sensor_plugin=plugin)
        result["renderer_construction_s"][mode] = time.perf_counter() - started
    originals, first_tensors = {}, None
    prime = log["episodes"][1]["observations"][12]
    result["cold_warmup"] = []
    if args.warmup_workload:
        for mode, renderer in renderers.items():
            renderer.update_wall_s = []
            rows = [("prime0", prime), ("prime1", prime)] + [
                (f"env{r['env_id']}-frame{r['frame_index']}", r["row"])
                for r in requests if not r["reused_in_batch"]]
            for label, row in rows:
                restore_pose(sim.model, sim.data, row)
                started = time.perf_counter()
                pixels = renderer.render(sim.data, row["index"])
                wall = time.perf_counter() - started
                filename = f"cold-warmup-{mode}-{label}.png"
                Image.fromarray(pixels).save(args.output / filename)
                result["cold_warmup"].append(dict(mode=mode, label=label, render_wall_s=wall,
                                                  file=filename, rgb_sha256=hashlib.sha256(pixels.tobytes()).hexdigest()))
        atomic_json(path, result)
    for ordinal, mode in enumerate(("baseline", "candidate", "candidate", "baseline")):
        renderer = renderers[mode]
        renderer.update_wall_s = []
        for n in range(2):
            restore_pose(sim.model, sim.data, prime)
            started = time.perf_counter()
            pixels = renderer.render(sim.data, 12)
            prime_wall = time.perf_counter() - started
            filename = f"pass{ordinal}-{mode}-prime{n}.png"
            Image.fromarray(pixels).save(args.output / filename)
            result["priming"].append(dict(mode=mode, render_wall_s=prime_wall, file=filename, rgb_sha256=hashlib.sha256(pixels.tobytes()).hexdigest()))
        datasets = []
        for env in range(2):
            rows = [dict(row, action=log["episodes"][env]["transitions"][i]["executed_action"])
                    for i, row in enumerate(log["episodes"][env]["observations"][:-1])]
            dataset = OnlineTeacherDataset(rows, renderer, sim.model, mj.MjData(sim.model), 50,
                                           log["normalization"], rows[0]["state"])
            dataset.begin_batch(reuse_history=True)
            datasets.append(dataset)
        record = dict(ordinal=ordinal, mode=mode, renders=[], requests=[], consumer_records=[])
        probe = BackendUpdateProbe()
        api_walls, render_walls, pending_pngs = [], [], []
        renderer.update_wall_s = []
        original_render = renderer.render
        current = {}
        def observed(data, frame):
            before = time.perf_counter()
            pixels = original_render(data, frame)
            wall = time.perf_counter() - before
            render_walls.append(wall)
            key = (current["env_id"], frame)
            if key not in originals:
                assert ordinal == 0
                originals[key] = pixels.copy()
            delta = pixels.astype(np.int16) - originals[key].astype(np.int16)
            item = dict(env_id=key[0], frame_index=frame, render_wall_s=wall,
                        rgb_sha256=hashlib.sha256(pixels.tobytes()).hexdigest(),
                        file=f"pass{ordinal}-{mode}-env{key[0]}-frame{frame}.png",
                        comparison_to_first_baseline=dict(bitexact=bool(np.array_equal(pixels, originals[key])),
                            changed_channels=int(np.count_nonzero(delta)), max_abs_uint8=int(np.abs(delta).max())))
            record["renders"].append(item)
            pending_pngs.append((args.output / item["file"], pixels))
            return pixels
        renderer.render = observed
        tensors, ordered_records = [], []
        try:
            with probe.apply(renderer.scene_parameters) as proof:
                instrumented_api = renderer.scene_parameters.update
                def timed_api(*values, **kwargs):
                    started = time.perf_counter()
                    answer = instrumented_api(*values, **kwargs)
                    api_walls.append(time.perf_counter() - started)
                    return answer
                renderer.scene_parameters.update = timed_api
                try:
                    start = time.perf_counter()
                    for request in requests:
                        current.update(request)
                        dataset = datasets[request["env_id"]]
                        before = len(dataset.render_records)
                        image = dataset._image(Path("LIVE_RUST_NO_STORED_RGB"), request["row"])
                        added = dataset.render_records[before:]
                        assert len(added) == 1 and added[0]["reused_in_batch"] == request["reused_in_batch"]
                        ordered_records.append(added[0])
                        tensors.append(image)
                        record["requests"].append(dict(env_id=request["env_id"], frame_index=request["frame_index"],
                                                       reused_in_batch=added[0]["reused_in_batch"], tensor_sha256=tensor_hash(image)))
                    # Production tensor layout, B4 x history4 x C x H x W.
                    consumed = torch.stack(tensors).reshape(4, 4, 3, 240, 320)
                    hashes = verify_consumed_images({"images": consumed}, ordered_records)
                    record["consumed_tensor_pipeline_s"] = time.perf_counter() - start
                    record["consumer_tensor_sha256"] = hashes
                    if first_tensors is None:
                        first_tensors = hashes
                    record["consumer_exact_first_baseline"] = hashes == first_tensors
                finally:
                    renderer.scene_parameters.update = instrumented_api
            record["backend_AST_proof"] = proof
        finally:
            renderer.render = original_render
        assert len(record["renders"]) == 10 and len(api_walls) == 10
        record.update(full_render_s=sum(render_walls), parameters_update_api_s=sum(api_walls),
                      scene_update_s=sum(renderer.update_wall_s), backend_update_probe=probe.snapshot(),
                      consumer_records=ordered_records)
        # Image persistence is outside the measured render/consumer pipeline.
        for destination, pixels in pending_pngs:
            Image.fromarray(pixels).save(destination)
        result["passes"].append(record)
        atomic_json(path, result)
        print(json.dumps({k: record[k] for k in ("ordinal", "mode", "full_render_s", "parameters_update_api_s", "consumed_tensor_pipeline_s", "consumer_exact_first_baseline")}), flush=True)
    result["timing_summary"] = {}
    for field in ("full_render_s", "parameters_update_api_s", "scene_update_s", "consumed_tensor_pipeline_s"):
        medians = {mode: statistics.median(p[field] for p in result["passes"] if p["mode"] == mode)
                   for mode in ("baseline", "candidate")}
        result["timing_summary"][field] = dict(**medians, improvement_fraction=1 - medians["candidate"] / medians["baseline"])
    result["cold_plus_warm_core_s"] = {mode: result["renderer_construction_s"][mode] +
        sum(p["render_wall_s"] for p in result["cold_warmup"] + result["priming"] if p["mode"] == mode) +
        sum(p["consumed_tensor_pipeline_s"] for p in result["passes"] if p["mode"] == mode)
        for mode in ("baseline", "candidate")}
    result["cold_plus_warm_scope"] = "Disjoint constructor +all coldwarmup/perpass-prime renders +both measured tensor pipelines perarm; excludes PNG persistence, ray controls, dataset construction, JSON serialization. Whole job wall separately includes those."
    result["exact_input_acceptance"] = all(p["consumer_exact_first_baseline"] for p in result["passes"])
    result["backend_identities_after"] = identities()
    assert result["backend_identities_after"] == preflight["backend"]
    result.update(status="completed", whole_job_s=time.perf_counter() - job_started,
                  fresh_image_count=40 + len(result["priming"]) + len(result["cold_warmup"]),
                  scope="40 fresh measured workload images +8 per-pass priming images +explicit frozen optional cold warmup;64 history requests with24 original bounded cachehits. Actual live tensor assembly consumption only, zero policy calls, native steps or optimizer updates. Historical cross-host gate remains blocked.")
    assert result["fresh_image_count"] == preflight["fresh_image_budget"]
    atomic_json(path, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--plugin-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--preflight", type=Path)
    parser.add_argument("--candidate", choices=("guarded", "packed"), default="guarded")
    parser.add_argument("--warmup-workload", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    log, sim, requests, preflight = prepare(args.source, args.plugin_root, candidate=args.candidate, warmup_workload=args.warmup_workload)
    if args.cpu_only:
        atomic_json(args.output / "cpu_preflight.json", preflight)
        print(json.dumps({"status": "completed", "requests": len(requests), "native_steps": 0, "renders": 0}))
        return
    assert args.preflight and json.loads(args.preflight.read_text()) == preflight, "Frozen CPU preflight mismatch"
    run(args, log, sim, requests, preflight)


if __name__ == "__main__":
    main()
