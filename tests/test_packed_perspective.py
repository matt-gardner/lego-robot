"""Explicit native CPU controls; no implicit image or GPU execution."""
import importlib.util
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not os.environ.get("SO101_TEST_PACKED_PLUGIN_ROOT"), reason="requires explicit owned packed plugin, scalar CPU only")
def test_packed_cpu_camera_and_scalar_mirror_are_typed_raw_exact():
    spec = importlib.util.spec_from_file_location("check_packed", ROOT / "scripts/check_guarded_perspective.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result = module.check(Path(os.environ["SO101_TEST_PACKED_PLUGIN_ROOT"]), candidate="packed")
    assert result["variant"] == "scalar_rgb"
    assert len(result["cases"]) == 26
    assert all(c["typed_raw_triple_equal"] and c["exact_fields"] == 29 for c in result["cases"])
    assert result["scaled_camera_rejected"] == 3


def test_packed_candidate_keeps_base_notifications_and_intrinsic_work():
    source = (ROOT / "src/so101/native/packed_perspective.cpp").read_text()
    assert 'ProjectiveCamera<Float, Spectrum>::parameters_changed(keys);' in source
    assert 'this->update_camera_transforms();' in source
    assert 'this->m_to_world.value().update()' in source
    assert 'this->m_to_world.value() = updated;' in source
    assert 'm_projection_warmed' not in source
    assert 'if constexpr (dr::is_jit_v<Float>)' not in source  # scalar CPU really executes the pack
