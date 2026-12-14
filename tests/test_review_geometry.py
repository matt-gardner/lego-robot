import numpy as np

from so101.review_geometry import body_meshes, section_segments

MODEL = """<mujoco><size nuser_geom="1"/><worldbody><body name="object_00000"><freejoint/>
<geom type="box" size="0.016 0.008 0.0016" pos="0 0 0.0096" group="3" user="0"/>
<geom type="cylinder" size="0.0024 0.00085" pos="0.004 0 0.0121" group="3" user="0"/>
<geom type="cylinder" size="0.0032 0.004" pos="0 0 0.004" group="3" user="0.0024"/>
</body></worldbody></mujoco>"""


def test_primitives_tessellate_with_open_tube_bore(tmp_path):
    path = tmp_path / "model.xml"
    path.write_text(MODEL)
    box, stud, tube = body_meshes(path, "object_00000", 3)
    assert len(box) == 12
    assert np.allclose(box.reshape(-1, 3).max(0), [16, 8, 11.2])
    stud_radii = np.concatenate([np.linalg.norm(s, axis=1) for s in section_segments([stud - [4, 0, 0]], 12.1)])
    assert stud_radii.min() > 2.39 and stud_radii.max() <= 2.4 + 1e-9
    tube_radii = np.concatenate([np.linalg.norm(s, axis=1) for s in section_segments([tube], 4.0)])
    assert tube_radii.min() < 2.41 and tube_radii.max() > 3.19
    assert not np.any((tube_radii > 2.41) & (tube_radii < 3.19))
