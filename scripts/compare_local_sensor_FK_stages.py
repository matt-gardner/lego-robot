"""CPU28: NEW FK-only adapter vs preserved/full-forward diagnostic evidence.

No old rows are rewritten, no private state becomes actor input. NEW captures
run with explicit non-FK public-stage tripwires. A SEPARATE diagnostic baseline
uses full mj_forward, clearly counted, to compare all eight arrays directly.
"""
from __future__ import annotations

import argparse
import ast
from contextlib import ExitStack, contextmanager
import hashlib
import json
from pathlib import Path
import subprocess
import time
from unittest.mock import patch
import warnings

import mujoco as mj

from so101.cloud_checkpoint import atomic_json
from so101.live_wrist_controls import controls
from so101.live_wrist_sensor import BoundaryUncertainty, LiveWristSensor, data_binding
from validate_live_wrist_sensor import canonical, digest, load_populations

ROOT = Path(__file__).resolve().parents[1]
BINDINGS = ("qpos", "xpos", "xquat", "xipos", "cam_xpos", "cam_xmat", "geom_xpos", "geom_xmat")
FORBIDDEN = ("mj_forward", "mj_forwardSkip", "mj_step", "mj_step1", "mj_step2", "mj_fwdVelocity",
             "mj_fwdActuation", "mj_fwdAcceleration", "mj_fwdConstraint")


def verify_narrow_source_change():
    previous = subprocess.check_output(["git", "show", "96fa6ab:src/so101/live_wrist_sensor.py"], cwd=ROOT, text=True)
    current = (ROOT/"src/so101/live_wrist_sensor.py").read_text()
    old, new = ast.parse(previous), ast.parse(current)
    old_function = next(n for n in old.body if isinstance(n, ast.FunctionDef) and n.name == "apply_portable_state")
    new_function = next(n for n in new.body if isinstance(n, ast.FunctionDef) and n.name == "apply_portable_state")
    old_index = next(i for i, n in enumerate(old_function.body) if ast.unparse(n) == "mj.mj_forward(model, data)")
    new_index = next(i for i, n in enumerate(new_function.body) if ast.unparse(n) == "mj.mj_kinematics(model, data)")
    assert ast.unparse(new_function.body[new_index+1]) == "mj.mj_fwdPosition(model, data)"
    new_function.body[new_index:new_index+2] = [old_function.body[old_index]]
    assert ast.dump(old) == ast.dump(new), "Unrelated producer/arithmetic change in FK-only comparison"
    return dict(preserved_source_sha256=hashlib.sha256(previous.encode()).hexdigest(),
                current_source_sha256=hashlib.sha256(current.encode()).hexdigest(),
                only_public_stage_change=["mj_forward", "->", "mj_kinematics", "mj_fwdPosition"],
                all_other_module_AST_exact=True)


@contextmanager
def fk_guards(counts):
    with ExitStack() as stack:
        for name in FORBIDDEN:
            def forbidden(*args, _name=name, **kwargs):
                counts[_name] += 1
                raise AssertionError("Forbidden NEW portable-capture stage: "+_name)
            stack.enter_context(patch.object(mj, name, forbidden))
        for name in ("mj_kinematics", "mj_fwdPosition"):
            original = getattr(mj, name)
            def allowed(*args, _name=name, _original=original, **kwargs):
                counts[_name] += 1
                return _original(*args, **kwargs)
            stack.enter_context(patch.object(mj, name, allowed))
        yield


def encode_array(array):
    raw = array.tobytes()
    return dict(dtype=str(array.dtype), shape=list(array.shape), raw_hex=raw.hex(), sha256=hashlib.sha256(raw).hexdigest())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--helper", type=Path, required=True)
    p.add_argument("--helper-receipt", type=Path, required=True)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--baseline-rows-sha256", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    baseline_validation = json.loads((args.baseline/"validation.json").read_text())
    baseline_file = args.baseline/"NEW-local-R3-sensor-rows.jsonl"
    assert digest(baseline_file) == args.baseline_rows_sha256
    assert baseline_validation["status"] == "completed" and baseline_validation["expected_population_size"] == 28
    assert baseline_validation["helper_sha256"] == digest(args.helper), "This is SAME-host/helper comparison, not foreign baseline forcing"
    old_lines = baseline_file.read_text().splitlines()
    old_rows = [json.loads(line) for line in old_lines]
    assert len(old_rows) == 28
    annotation = old_rows[0]["uncertainty_annotation"]
    uncertainty = BoundaryUncertainty(annotation["depth_abs_m"], annotation["pixel_abs_px"], annotation["provenance"])
    proof = verify_narrow_source_change()
    assert proof["preserved_source_sha256"] == baseline_validation["source_sha256"]["src/so101/live_wrist_sensor.py"]
    for item in baseline_validation["pins"]:
        assert digest(Path(item["path"])) == item["sha256"], item["path"]
    cases, pins = load_populations(args.data, include_push=True)
    folder = args.output/"explicit-analytic-controls"
    folder.mkdir()
    for control in controls():
        xml = folder/(control["name"]+".xml")
        xml.write_text(control["xml"])
        cases.append(dict(task="analytic:"+control["name"], xml=xml, assets={}, mapping=control["mapping"],
            states=[dict(state=control["state"], frame_identity=dict(control=control["name"], source_kind=control["source_kind"],
                frame_index=control["frame_index"], seed=control["seed"], analytic_XML_sha256=digest(xml))) ]))
    stage_counts = {name: 0 for name in FORBIDDEN+("mj_kinematics", "mj_fwdPosition")}
    result = dict(schema="experimental-local-R3-FK-only-stage-comparison-v1", status="running", source_proof=proof,
                  baseline_rows_sha256=digest(baseline_file), NEW_public_stage_calls=stage_counts,
                  separate_diagnostic_full_forward_calls=0, rows=[], differences=[], native_steps=0, renders=0,
                  model_optimizer_calls=0, privacy_scope="private renderer/qualification metadata only, NOT learned actor features",
                  historical_rows_rewritten=False, historical_gate_cleared=False, admitted=False)
    index = 0
    try:
        with (args.output/"NEW-FK-only-local-R3-rows.jsonl").open("x") as row_stream, (args.output/"private-eight-array-evidence.jsonl").open("x") as raw_stream:
            for case in cases:
                model = mj.MjModel.from_xml_string(case["xml"].read_text(), assets=case["assets"])
                data = mj.MjData(model)
                sensor = LiveWristSensor.from_owned_helper(model, case["mapping"]["body_names"][0], helper=args.helper,
                                                           build_receipt=args.helper_receipt, uncertainty=uncertainty)
                for state in case["states"]:
                    with fk_guards(stage_counts), warnings.catch_warnings():
                        warnings.simplefilter("error", RuntimeWarning)
                        started = time.perf_counter()
                        row = sensor.capture_portable_state(data, state["state"], case["mapping"], frame_identity=state["frame_identity"])
                        wall = time.perf_counter()-started
                    encoded = canonical(row)
                    row_stream.write(encoded+"\n")
                    new_arrays = {name:getattr(data, name).copy() for name in BINDINGS}
                    # Intentionally SEPARATE full-forward diagnostic baseline.
                    # Its qpos operands come from the same original portable
                    # state, never from NEW or foreign derived FK arrays.
                    full = mj.MjData(model)
                    full.qpos[:6] = state["state"]["joint_positions_rad"]
                    for name, address, pose in zip(case["mapping"]["body_names"], case["mapping"]["qpos_offsets"], state["state"]["body_poses_xyz_wxyz"], strict=True):
                        full.qpos[address:address+7] = pose
                    with warnings.catch_warnings():
                        warnings.simplefilter("error", RuntimeWarning)
                        mj.mj_forward(model, full)
                        result["separate_diagnostic_full_forward_calls"] += 1
                        full_row = sensor.capture(full, frame_identity=state["frame_identity"], expected_binding=data_binding(full))
                    evidence = {}
                    for name in BINDINGS:
                        new_array, old_array = new_arrays[name], getattr(full, name)
                        equal = new_array.dtype == old_array.dtype and new_array.shape == old_array.shape and new_array.tobytes() == old_array.tobytes()
                        record = dict(NEW=encode_array(new_array), separate_full_forward=encode_array(old_array), direct_raw_bytes_equal=equal,
                                      preserved_full_forward_binding_sha_equal=row["actual_local_fk_binding"][name] == old_rows[index]["actual_local_fk_binding"][name])
                        evidence[name] = record
                        if not equal or not record["preserved_full_forward_binding_sha_equal"]:
                            result["differences"].append(dict(index=index, task=case["task"], array=name, direct_raw_equal=equal,
                                                             preserved_binding_equal=record["preserved_full_forward_binding_sha_equal"]))
                    full_encoded = canonical(full_row)
                    same_old, same_new_full = encoded == old_lines[index], encoded == full_encoded
                    if not same_old or not same_new_full:
                        result["differences"].append(dict(index=index, task=case["task"], row_bytes_equal_preserved=same_old,
                                                         row_bytes_equal_fresh_full_forward=same_new_full))
                    raw_stream.write(canonical(dict(index=index, frame_identity=state["frame_identity"], private_evidence=evidence))+"\n")
                    result["rows"].append(dict(index=index, task=case["task"], frame_identity=state["frame_identity"],
                        NEW_chain_s=wall, row_sha256=hashlib.sha256(encoded.encode()).hexdigest(),
                        preserved_row_bytes_equal=same_old, fresh_full_forward_row_bytes_equal=same_new_full,
                        all_eight_direct_raw_equal=all(v["direct_raw_bytes_equal"] for v in evidence.values())))
                    index += 1
        assert index == 28 and stage_counts["mj_kinematics"] == stage_counts["mj_fwdPosition"] == 28
        assert all(stage_counts[name] == 0 for name in FORBIDDEN)
        assert result["separate_diagnostic_full_forward_calls"] == 28
        for item in pins:
            assert digest(Path(item["path"])) == item["sha256"]
        result.update(status="MATCH" if not result["differences"] else "DIFFERENCES_RETAINED",
                      NEW_rows_sha256=digest(args.output/"NEW-FK-only-local-R3-rows.jsonl"),
                      all_private_raw_array_evidence_sha256=digest(args.output/"private-eight-array-evidence.jsonl"),
                      RuntimeWarnings_as_errors=True, runtime_warning_events=0,
                      source_sha256={str(Path(__file__)):digest(__file__), "sensor":digest(ROOT/"src/so101/live_wrist_sensor.py")})
    except BaseException as error:
        result.update(status="failed", error_type=type(error).__name__, error=str(error))
        atomic_json(args.output/"comparison.json", result)
        raise
    atomic_json(args.output/"comparison.json", result)
    print(json.dumps({k:v for k,v in result.items() if k != "rows"}, indent=2))
    if result["differences"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
