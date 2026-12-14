import json
import xml.etree.ElementTree as ET

import pytest

pytest.importorskip("shapely")

from so101.solid_collision_catalog import _convert_one, build


def test_catalog_preserves_source_and_marks_missing_templates_without_fallback(tmp_path):
    root = ET.fromstring("""<mujoco><asset>
      <mesh name="visual_0" vertex="0 0 0 .002 0 0 0 .002 0 0 0 .002"
            face="0 2 1 0 1 3 0 3 2 1 2 3"/>
      <mesh name="collision_0" vertex="0 0 0 .002 0 0 0 .002 0 0 0 .002"/>
    </asset><worldbody><body name="piece"><freejoint/>
      <inertial pos=".0005 .0005 .0005" mass=".002" diaginertia="1e-8 2e-8 2e-8"/>
      <geom type="mesh" mesh="visual_0" contype="0" conaffinity="0"/>
      <geom type="mesh" mesh="collision_0" group="3"/>
    </body></worldbody></mujoco>""")
    ET.ElementTree(root).write(tmp_path / "source.xml", encoding="unicode")
    entry = {"part_id": "test", "description": "Closed tetrahedron", "status": "verified",
             "mjcf": "source.xml", "geometry": {"visual_triangles": 4}, "physics": {"mass_kg": .002}}
    catalog = tmp_path / "source-catalog.json"
    catalog.write_text(json.dumps({"source": {"url": "local test fixture"}, "parts": [
        entry, {"part_id": "missing", "description": "Source only", "status": "imported"}]}))
    original = catalog.read_bytes()
    result = build(catalog, tmp_path / "variant")
    assert catalog.read_bytes() == original
    records = {record["part_id"]: record for record in result["parts"]}
    assert records["test"]["status"] == "converted-approximate"
    assert (tmp_path / "variant" / records["test"]["mjcf"]).exists()
    assert records["missing"]["status"] == "unsupported"
    assert "mjcf" not in records["missing"]
    assert "No converted source" in records["missing"]["reason"]
    assert records["test"]["sections"]["fidelity"]["relative_volume_error"] < .01
    assert build(catalog, tmp_path / "variant", resume=True)["counts"] == result["counts"]


def test_oversized_source_is_reported_without_trying_to_open_it(tmp_path):
    (tmp_path / "source.xml").write_text("not parsed because the triangle budget is exceeded")
    entry = {"part_id": "large", "description": "Too large", "status": "verified",
             "mjcf": "source.xml", "geometry": {"visual_triangles": 101}, "physics": {}}
    result = _convert_one((str(tmp_path), str(tmp_path / "output"), entry,
                           {"triangles": 100}))
    assert result["status"] == "unsupported"
    assert "triangle budget" in result["reason"]
    assert not (tmp_path / "output").exists()
