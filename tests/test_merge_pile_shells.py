import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest

from so101.merge_pile_shells import merge_shells


def ring_xml():
    root = ET.fromstring("""<mujoco><compiler angle="radian"/>
    <option timestep=".001"/><asset/><worldbody>
    <body name="ring"/>
    <body name="probe" pos="0 0 .025"><freejoint/>
    <geom name="probe_geom" type="sphere" size=".003" mass=".001"/></body>
    </worldbody></mujoco>""")
    asset = root.find("asset")
    body = root.find(".//body[@name='ring']")
    for low, high in (([-.03, -.03], [-.01, .03]), ([.01, -.03], [.03, .03]),
                      ([-.01, -.03], [.01, -.01]), ([-.01, .01], [.01, .03])):
        a = [low[0], low[1], 0]
        b = [high[0], low[1], 0]
        c = [high[0], high[1], 0]
        d = [low[0], high[1], 0]
        for triangle in ((a, b, c), (a, c, d)):
            name = f"collision_{len(body)}"
            vertices = np.asarray(triangle)
            shell = np.concatenate((vertices + [0, 0, .00002], vertices - [0, 0, .00002]))
            ET.SubElement(asset, "mesh", name=name,
                          vertex=" ".join(map(str, shell.flat)))
            ET.SubElement(body, "geom", name=name, type="mesh", mesh=name,
                          solref=".002 1", solimp=".99 .999 .0001 .5 2")
    return root


@pytest.mark.parametrize("x,rests", [(0., False), (.02, True)])
def test_merged_ring_keeps_cavity_open_and_supports_rest(x, rests):
    root = ring_xml()
    receipt = merge_shells(root)
    assert receipt["shell_geoms_before"] == 8
    assert receipt["shell_geoms_after"] == 4
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)
    data.qpos[0] = x
    mujoco.mj_step(model, data, nstep=1000)
    if rests:
        assert .0028 < data.qpos[2] < .0032
        assert np.linalg.norm(data.qvel) < .001
    else:
        assert data.qpos[2] < -1


def test_merge_updates_explicit_contact_pairs_without_duplicates():
    root = ring_xml()
    contact = ET.SubElement(root, "contact")
    for geom in root.findall(".//body[@name='ring']/geom"):
        ET.SubElement(contact, "pair", geom1="probe_geom", geom2=geom.get("name"),
                      friction="1 1 .005 .0001 .0001")
    merge_shells(root)
    assert len(contact) == 4
    mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
