"""CPU-only informational domain coverage, NOT admission or validation retuning."""
from __future__ import annotations

import numpy as np


def _matrix(rows, key):
    value = np.asarray([row[key] for row in rows], dtype=np.float32)
    if value.ndim != 2 or value.shape[1:] != (6,) or not len(value) or not np.isfinite(value).all():
        raise ValueError(f"Expected nonempty finite six-joint encoded {key} rows")
    return value


def fit_train_normalization(valid_train_rows):
    """Same production float32 mean/std and unit floor, on valid TRAIN rows only."""
    result = {}
    for key in ("state", "action"):
        values = _matrix(valid_train_rows, key)
        result[key+"_mean"] = values.mean(0).tolist()
        result[key+"_std"] = np.maximum(values.std(0), 1).tolist()
    return result


def domain_report(valid_train_rows, valid_validation_rows, normalization, *, joint_names):
    """Describe held-out support gap without changing scaling, scope or thresholds.

    Encoder units must already be degrees for arm joints and gripper percentage.
    Caller supplies hash-validated physical rows and independently compiled limits.
    Terminal post-only observations are NOT valid command rows and must be omitted.
    """
    if len(joint_names) != 6 or len(set(joint_names)) != 6:
        raise ValueError("Explicit unique six-joint names required")
    fitted = fit_train_normalization(valid_train_rows)
    for key, expected in fitted.items():
        recorded = np.asarray(normalization[key], dtype=np.float32)
        if recorded.shape != (6,) or not np.isfinite(recorded).all() or not np.array_equal(recorded, expected):
            raise ValueError(f"Recorded normalization is not the exact TRAIN-only fit: {key}")
    report = {"kind": "informational-joint-domain-audit", "joint_names": list(joint_names),
              "encoded_units": ["degree"]*5+["gripper_percent"],
              "normalization_exact_train_only": True, "normalization": fitted,
              "valid_transition_counts": {"train": len(valid_train_rows), "validation": len(valid_validation_rows)},
              "changes_to_normalization_or_training": False, "admission_or_readiness_gate": False,
              "model_loss_comparison": "Mean-action baseline is descriptive target error, NOT flow-matching policy loss",
              "domains": {}}
    for key in ("state", "action"):
        train, val = _matrix(valid_train_rows, key), _matrix(valid_validation_rows, key)
        low, high = train.min(0), train.max(0)
        mean = np.asarray(fitted[key+"_mean"], dtype=np.float32)
        std = np.asarray(fitted[key+"_std"], dtype=np.float32)
        normalized = (val-mean)/std
        report["domains"][key] = {"train_min": low.tolist(), "train_max": high.tolist(),
            "train_raw_std": train.std(0).tolist(), "train_std_floor_applied": (train.std(0)<1).tolist(),
            "train_constant_columns": (low == high).tolist(),
            "validation_min": val.min(0).tolist(), "validation_max": val.max(0).tolist(),
            "validation_outside_train_range_fraction": ((val<low) | (val>high)).mean(0).tolist(),
            "validation_normalized_mean": normalized.mean(0).tolist(),
            "validation_normalized_min": normalized.min(0).tolist(),
            "validation_normalized_max": normalized.max(0).tolist(),
            "validation_max_abs_z": np.abs(normalized).max(0).tolist(),
            "validation_train_mean_baseline_rmse_encoded": np.sqrt(np.mean((val-mean).astype(np.float64)**2, axis=0)).tolist()}
    return report


def source_rows(corpus, data_root):
    """Compile declared joint limits only, verify scene/assets; never advance dynamics."""
    from so101.rust_state_dataset import digest
    from so101.rust_wrist_dataset import local_data_path, compile_visual
    from pathlib import Path
    import xml.etree.ElementTree as ET
    result, common_limits, names = {}, None, None
    for split in ("train", "validation"):
        result[split] = []
        for episode_id in corpus.positives[split]:
            episode = corpus._positive(episode_id)
            scene = episode["scene"]
            xml = local_data_path(scene["xml_path"], data_root)
            if digest(xml) != scene["xml_sha256"]:
                raise ValueError("Actual source XML changed during domain audit")
            pinned = set()
            for asset in scene["assets"]:
                path = local_data_path(asset["path"], data_root)
                if digest(path) != asset["sha256"]:
                    raise ValueError("Actual source asset changed during domain audit")
                pinned.add(path)
            tree = ET.parse(xml)
            meshdir = Path(tree.find("compiler").get("meshdir", "."))
            meshdir = local_data_path(meshdir if meshdir.is_absolute() else xml.parent/meshdir, data_root)
            for element in tree.findall(".//asset/*"):
                if element.get("file") and (meshdir/element.get("file")).resolve() not in pinned:
                    raise ValueError("Unpinned compiled source asset")
            model = compile_visual(xml, meshdir)
            joint_names = [model.joint(i).name for i in range(6)]
            if joint_names != episode["mapping"]["joint_names"]:
                raise ValueError("Compiled source joint name mapping mismatch")
            limits = model.jnt_range[:6].copy()
            if not np.isfinite(limits).all() or np.any(limits[:, 1] <= limits[:, 0]):
                raise ValueError("Invalid compiled canonical joint limits")
            if common_limits is None:
                common_limits, names = limits, joint_names
            elif not np.array_equal(limits, common_limits) or names != joint_names:
                raise ValueError("Mixed joint limits/names cannot share one encoded normalization")
            def encode(radians):
                radians = np.asarray(radians, dtype=np.float64)
                encoded = np.rad2deg(radians).astype(np.float32)
                low, high = limits[-1]
                encoded[-1] = 100*(radians[-1]-low)/(high-low)
                return encoded.tolist()
            for row in corpus.rows[episode_id]:
                result[split].append({"state": encode(row["pre"]["joint_positions_rad"]),
                                      "action": encode(row["action"]["joint_targets_rad"])})
    return result, names, common_limits
