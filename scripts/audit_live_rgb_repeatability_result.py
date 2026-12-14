"""CPU-only independent artifact arithmetic audit; never rerenders or adopts."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics(a, b, bounds, roi=None):
    if roi:
        x0, y0, x1, y1 = roi
        a, b = a[y0:y1, x0:x1], b[y0:y1, x0:x1]
    delta = b.astype(np.int16)-a.astype(np.int16)
    changed, n = int(np.count_nonzero(delta)), int(delta.size)
    maximum = int(np.abs(delta).max())
    # Independent integer sum of squared uint8 differences; no image tolerance.
    squared_sum = int(np.sum(delta.astype(np.int64)**2))
    mse = squared_sum/(65025*n)
    return dict(channels=n, changed_channels=changed, changed_channel_fraction=changed/n,
                max_abs_uint8=maximum, integer_squared_sum=squared_sum, exact_normalized_mse=mse,
                exact_bytes=a.tobytes() == b.tobytes(),
                within_experimental_ceiling=(maximum <= bounds["max_abs_uint8"] and changed/n <= bounds["changed_channel_fraction"] and mse <= bounds["normalized_mse"]))


def audit(root):
    runtime = root/"runtime-output"
    result_path = runtime/"live_input_training.json"
    result = json.loads(result_path.read_text())
    protocol = json.loads((root/"frozen_protocol.json").read_text())
    assert result["protocol"] == protocol and result["status"] == "completed"
    assert result["adoption"] is False and result["historical_gates_changed"] is False
    assert result["policy_calls"] == result["optimizer_updates"] == result["native_steps"] == 0
    assert len(result["renders"]) == protocol["fresh_pathtrace_image_budget"] == 27
    images, tensors = {}, {}
    for record in result["renders"]:
        path = runtime/record["file"]
        image = np.asarray(Image.open(path).convert("RGB"))
        assert image.shape == (240, 320, 3) and image.dtype == np.uint8
        assert hashlib.sha256(image.tobytes()).hexdigest() == record["rgb_sha256"]
        tensor = np.ascontiguousarray(image.transpose(2, 0, 1).astype(np.float32)/np.float32(255))
        tensor_sha = hashlib.sha256(tensor.tobytes()).hexdigest()
        assert tensor_sha == record["tensor_sha256"]
        assert record["seed"] == 1108+record["frame_index"]
        images[record["label"]], tensors[record["label"]] = image, tensor_sha
    assert [p["label"] for p in result["passes"]] == protocol["order"]
    controls, material_values = [], 0
    for p in result["passes"]:
        assert p["consumed_slot_sha256"] == [tensors[f"{p['label']}-state{i}"] for i in range(3)]
        for control in p["controls"]:
            state = protocol["states"][control["state_index"]]
            for expected, actual in zip(state["primary_rays"], control["primary"]["rays"], strict=True):
                assert actual["actual_geom"] == expected["geom_id"] and actual["actual_body"] == expected["body_id"]
                direction = max(abs(a-b) for a, b in zip(actual["actual_direction"], expected["direction"]))
                origin = max(abs(a-b) for a, b in zip(actual["actual_origin"], expected["near_origin"]))
                hit = None if expected["world_hit"] is None else float(np.sqrt(np.sum((np.array(actual["actual_hit"])-expected["world_hit"])**2)))
                assert direction == actual["direction_max_abs_error"] and origin == actual["near_origin_max_abs_error_m"]
                assert hit == actual["world_hit_error_m"]
                assert direction <= protocol["primary_rule"]["direction_max_abs"]
                assert origin <= protocol["primary_rule"]["near_origin_max_abs_m"]
                assert hit is None or hit <= protocol["primary_rule"]["world_hit_max_error_m"]
                controls.append(dict(direction=direction, origin=origin, hit=hit))
            for material in control["materials"]["records"]:
                expected = np.asarray(material["expected"], dtype=np.float32)
                actual = np.asarray(material["actual"], dtype=np.float32)
                assert expected.tobytes() == actual.tobytes() and material["typed_raw_equal"]
                material_values += 1
    pairs = []
    for pair in result["comparisons"]:
        index = pair["state_index"]
        a, b = images[f"{pair['reference']}-state{index}"], images[f"{pair['candidate']}-state{index}"]
        recomputed = {}
        for name, roi in (("full", None), ("target", protocol["states"][index]["target_roi"]["xyxy"])):
            record = metrics(a, b, protocol["experimental_ceiling"], roi)
            for key in ("channels", "changed_channels", "changed_channel_fraction", "max_abs_uint8", "exact_bytes", "within_experimental_ceiling"):
                assert record[key] == pair[name][key], (name, key)
            # Printed floating mean may round differently than exact integer/n.
            # Store both; acceptance booleans are recomputed from exact integers.
            record["recorded_mse"] = pair[name]["normalized_mse"]
            recomputed[name] = record
        pairs.append(dict(reference=pair["reference"], candidate=pair["candidate"], state_index=index, **recomputed))
    assert len(pairs) == 12 and len(controls) == 216 and material_values == 1296
    assert all(p[k]["within_experimental_ceiling"] for p in pairs for k in ("full", "target"))
    status = json.loads((root/"managed/remote_status.json").read_text())
    assert status["state"] == "completed" and status["returncode"] == 0
    log = (root/"managed/trainer.log").read_text()
    return dict(status="artifact arithmetic and declared positive populations verified", result_sha256=digest(result_path),
                protocol_sha256=digest(root/"frozen_protocol.json"), source_sha256=digest(Path(__file__)),
                png_pixels_verified=27, fresh_CHWfloat32_div255_hashes_verified=27, positive_stacked_slots_verified=12,
                normal_primary_controls_verified=len(controls), normal_material_float32_value_checks_verified=material_values,
                comparisons=pairs, maximum_primary_errors={key:max(r[key] for r in controls if r[key] is not None) for key in ("direction", "origin", "hit")},
                camera_receipt_variant=result["camera_raw_controls"]["variant"],
                LLVM_initialization_warning_retained="jitc_llvm_init(): LLVM API initialization failed" in log,
                adoption=False, historical_gates_changed=False,
                limits=["No GPU rerender or native-kernel trace; executed-source variant assertion is separate evidence.",
                        "JSON material numbers roundtrip to float32 exactly; actual dtype assertion is in executed source, not a JSON dtype field.",
                        "Primary/material controls cover12 measured normal images, not warmup/prime images.",
                        "Negative outcomes are retained in original result; this auditor independently rechecks positive pixels/metrics/primary/material/consumption only."])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    result = audit(args.root)
    args.output.write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k != "comparisons"}, indent=2))
