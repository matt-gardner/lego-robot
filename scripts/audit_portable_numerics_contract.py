"""Summarize PRESERVED cross-host captures, without new FK/label/render calls.

This characterizes errors for a proposed future contract. It does not relax a
gate, repair captured values, substitute operands, or certify warning safety.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def flat(value):
    return [v for child in value for v in flat(child)] if isinstance(value, list) else [value]


def validate(array):
    assert array["dtype_str"] == "<f8"
    values = flat(array["values"])
    raw = struct.pack("<" + "d" * len(values), *values)
    assert raw.hex() == array["raw_bytes_hex"]
    assert hashlib.sha256(raw).hexdigest() == array["raw_sha256"]
    assert [v.hex() for v in values] == array["float64_hex"]
    return values


def audit(data):
    paths = {"Mac": data / "outputs/actual-lm-Mac-ord10-FK-stage-v1/receipt.json",
             "Linux": data / "outputs/rust-demonstrations-v1/linux-ord10-fk-stage-receipt-v1/receipt.json",
             "derived13": data / "outputs/actual-lm-Mac-numerics-v1/all13_derived_field_comparison.json"}
    pins = {"Mac": "8bc3f255e185f9e8b63b983ad8d79efc6b14cc15473c463e409f0dd57e4991a6",
            "Linux": "8361177b7ae13176b633eccfe4a417d0a60fa31983390f1b7e1a676a5a105188"}
    for key, expected in pins.items():
        assert digest(paths[key]) == expected
    captures = {key: json.loads(path.read_text()) for key, path in paths.items()}
    linux, mac = captures["Linux"], captures["Mac"]
    assert validate(linux["assigned_qpos"]) == validate(mac["assigned_qpos"])
    stages = {}
    for stage in linux["stages"]:
        arrays = {}
        for name, array in linux["stages"][stage]["arrays"].items():
            other = mac["stages"][stage]["arrays"][name]
            assert (array["shape"], array["strides"]) == (other["shape"], other["strides"])
            lv, mv = validate(array), validate(other)
            arrays[name] = dict(scalars=len(lv), different_raw_scalars=sum(a.hex() != b.hex() for a, b in zip(lv, mv)),
                                max_abs_error=max((abs(a - b) for a, b in zip(lv, mv)), default=0.))
        stages[stage] = arrays
    categories = {}
    def category(path):
        if path.startswith(".camera.position_m"): return "camera_position_m"
        if path.startswith(".camera."): return "camera_basis_dimensionless"
        if path.startswith(".target_camera_xyz_m"): return "target_camera_xyz_m"
        if path.startswith(".center_uv_normalized"): return "center_uv_normalized"
        if path.startswith(".center_uv_px") or "bbox_xyxy_px" in path: return "projected_pixels"
        if path == ".depth_m": return "depth_m"
        return "residual_or_other:" + path
    for state in captures["derived13"]["states"]:
        for difference in state["differences"]:
            key = category(difference["path"])
            record = categories.setdefault(key, dict(differing_leaves=0, maximum_abs_error=0., maximum_record=None))
            record["differing_leaves"] += 1
            if difference["absolute_delta"] > record["maximum_abs_error"]:
                record["maximum_abs_error"] = difference["absolute_delta"]
                record["maximum_record"] = dict(ordinal=state["ordinal"], **difference)
    return dict(status="preserved-capture characterization only", inputs={k: dict(path=str(v), sha256=digest(v)) for k, v in paths.items()},
                source_sha256=digest(Path(__file__)), raw_ord10_stages=stages,
                preserved13_states=len(captures["derived13"]["states"]),
                preserved13_exact_states=captures["derived13"]["exact_states"],
                preserved13_all_visible_values_finite=captures["derived13"]["all_finite"],
                derived_difference_categories=categories, historical_gate_cleared=False,
                new_fk_label_operator_render_or_native_step_calls=0,
                limitations=["One ordinal10 raw FK population, thirteen old derived-label states only, no extrapolated full-corpus bound.",
                             "Small finite visible differences do not certify internal warnings harmless.",
                             "Original exact typed gate remains failed; no replacement contract is adopted here."])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
