import mujoco
import numpy as np

from so101.pile_wall_repair import refit_world_bvh, world_bvh_is_stale


def test_refit_makes_post_compile_moved_wall_collide_without_other_changes():
    model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
      <geom name="table" type="plane" size="1 1 .1"/>
      <body name="jaw" pos=".22 .05 .04"><freejoint/><geom type="box" size=".01 .01 .01"/></body>
      <geom name="pile_view_obstruction_0" type="box" size=".035 .006 .045" pos=".22 0 -10"/>
      <geom name="pile_view_obstruction_1" type="box" size=".035 .006 .045" pos=".22 0 -11"/>
    </worldbody></mujoco>""")
    wall = model.geom("pile_view_obstruction_1").id
    model.geom_pos[wall] = [.22, .05, .045]
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert world_bvh_is_stale(model)
    assert not any(wall in (c.geom1, c.geom2) for c in data.contact)
    before = {name: getattr(model, name).copy() for name in ("geom_pos", "body_pos", "bvh_child")}
    assert refit_world_bvh(model) > 0
    assert not world_bvh_is_stale(model)
    mujoco.mj_forward(model, data)
    assert any(wall in (c.geom1, c.geom2) for c in data.contact)
    for name, value in before.items():
        np.testing.assert_array_equal(getattr(model, name), value)
