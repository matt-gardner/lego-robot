"""ONLY private CPU compilation + position/FK tests. No full-forward/render/World.

Actual fixtures use recorded states but independent SAME-HOST qpos/FK reference,
never foreign derived operands. Tripwires cover public Python APIs, not every
internal compiler/kernel call. MJB guards are same-context serialized static only.
"""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import struct
import time

import mujoco as mj
import numpy as np
import pytest

from so101.behavior_live_input import package_sample
from so101.private_position_fk import ARRAYS, NON_FK_STAGES, PrivatePositionFKContext, PositionFKError, source_identity


def sha(raw): return hashlib.sha256(raw).hexdigest()


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


@pytest.fixture(autouse=True)
def non_fk_tripwires(monkeypatch):
    counts = {name:0 for name in NON_FK_STAGES}
    for name in NON_FK_STAGES:
        def forbidden(*args,_name=name,**kwargs):
            counts[_name] += 1
            raise AssertionError("Forbidden public non-FK stage: "+_name)
        monkeypatch.setattr(mj,name,forbidden)
    yield counts
    assert counts == {name:0 for name in NON_FK_STAGES}


def mapping():
    return dict(body_names=["target"],body_ids=[12345],joint_names=[f"j{i}" for i in range(6)],
                link_names=[f"arm{i}" for i in range(6)],qpos_offsets=[6],static_body_id=0)


def xml(meshdir="",mesh=False):
    arm = ''.join(f'<body name="arm{i}" pos="0 0 .02"><joint name="j{i}"/><geom type="sphere" size=".005" mass=".1"/>' for i in range(6))+'</body>'*6
    asset = '<asset><mesh name="solid" file="solid.stl"/></asset>' if mesh else ''
    geometry = '<geom type="mesh" mesh="solid" mass=".1"/>' if mesh else '<geom type="box" size=".01 .02 .03" mass=".1"/>'
    return (f'<mujoco><compiler angle="radian" meshdir="{meshdir}"/>'+asset+'<worldbody><camera name="wrist_cam" pos="0 0 .3"/>'+arm+
        '<body name="target" pos=".2 0 .03"><freejoint/>'+geometry+'</body></worldbody></mujoco>').encode()


def state(index=1):
    return dict(tick=index*200,time_s=index*.1,joint_positions_rad=[-.0,.01,.02,.03,.04,.05],
        joint_velocities_rad_s=[111.]*6,body_poses_xyz_wxyz=[[.2,.03,.04,1.,0.,0.,0.]],
        body_velocities_m_s_rad_s=[[222.]*6],arm_poses_xyz_wxyz=[[333.,0.,0.,1.,0.,0.,0.] for _ in range(6)],
        arm_velocities_m_s_rad_s=[[444.]*6 for _ in range(6)])


def stl():
    points = [(0.,0.,0.),(.01,0.,0.),(0.,.01,0.),(0.,0.,.01)]
    faces = [(0,2,1),(0,1,3),(0,3,2),(1,2,3)]
    return struct.pack('<80sI',b'owned synthetic tetrahedron',4)+b''.join(
        struct.pack('<12fH',0.,0.,0.,*(v for i in face for v in points[i]),0) for face in faces)


def context(xml_bytes=None,assets=None,map_value=None):
    raw = xml() if xml_bytes is None else xml_bytes
    assets = {} if assets is None else assets
    map_bytes = canonical(mapping() if map_value is None else map_value)
    identity = source_identity(raw,assets,map_bytes)
    return PrivatePositionFKContext.from_source(xml_bytes=raw,assets=assets,mapping_json_bytes=map_bytes,
                                               expected_source_identity=identity)


def apply(ctx,value=None,identity=None):
    value = state() if value is None else value
    return ctx.apply_portable_state(value,expected_source_identity=ctx.source_binding if identity is None else identity,
                                    expected_state_sha256=sha(canonical(value)))


def reference(model,mapping_value,value):
    """Independent local named-address assembly, not bridge/foreign qpos copy."""
    data = mj.MjData(model)
    q = np.empty(model.nq,dtype=data.qpos.dtype)
    covered = set()
    for name,position in zip(mapping_value["joint_names"],value["joint_positions_rad"],strict=True):
        address = int(model.jnt_qposadr[model.joint(name).id])
        q[address] = position
        covered.add(address)
    for name,pose in zip(mapping_value["body_names"],value["body_poses_xyz_wxyz"],strict=True):
        body = model.body(name).id
        address = int(model.jnt_qposadr[int(model.body_jntadr[body])])
        q[address:address+7] = pose
        covered.update(range(address,address+7))
    assert covered == set(range(model.nq))
    data.qpos[:] = q
    expected = q.tobytes()
    mj.mj_kinematics(model,data)
    mj.mj_fwdPosition(model,data)
    assert data.qpos.tobytes() == expected
    return data


def assert_reference(ctx,binding,expected):
    assert set(binding["local_FK_binding"]) == set(ARRAYS)
    for name in ARRAYS:
        actual,other = getattr(ctx.data,name),getattr(expected,name)
        assert actual.dtype == other.dtype and actual.shape == other.shape
        assert actual.tobytes() == other.tobytes(),name
        assert binding["local_FK_binding"][name] == dict(dtype=str(other.dtype),shape=list(other.shape),sha256=sha(other.tobytes()))


def test_actual_local_named_qpos_eight_arrays_static_guard_and_position_only_scope(non_fk_tripwires):
    ctx = context()
    value = state()
    before_state = deepcopy(value)
    qpos0 = ctx.model.qpos0.tobytes()
    ctx.data.qvel[:] = np.arange(ctx.model.nv)+17.
    ctx.data.qfrc_applied[:] = np.arange(ctx.model.nv)+31.
    ctx.data.time = 9.875
    old_vel,old_force = ctx.data.qvel.tobytes(),ctx.data.qfrc_applied.tobytes()
    result = apply(ctx,value)
    independent_model = mj.MjModel.from_xml_string(xml().decode(),assets={})
    assert_reference(ctx,result,reference(independent_model,mapping(),value))
    assert value == before_state and ctx.model.qpos0.tobytes() == qpos0
    assert ctx.data.qvel.tobytes() == old_vel and ctx.data.qfrc_applied.tobytes() == old_force
    assert ctx.data.time == 9.875  # Not falsely replaced/certified as recorded source time.
    assert ctx.model.body("target").id != mapping()["body_ids"][0]
    assert result["PRIVATE"] is True
    for flag in ("source_authenticated","velocity_or_forces_certified","arm_relative_pose_parity_certified",
                 "calibration_certified","rendering_verified","native_replay_verified","admitted"):
        assert result[flag] is False
    assert result["serialized_static_model"]["mjb_bytes"] > 0
    assert result["cost"]["before_static_guard"]["sha256"] == result["cost"]["after_static_guard"]["sha256"] == ctx.static_binding["sha256"]
    assert result["public_position_stage_counts"] == {"mj_kinematics":1,"mj_fwdPosition":1}
    assert non_fk_tripwires == {name:0 for name in NON_FK_STAGES}
    assert set(result["installed_API_file_provenance"]["installed_files"]) == {
        "bridge_source","package_source","functions_binding","structs_binding","core_file"}
    assert "target_body_origin_world_m" not in result and "RGB" not in result and "visibility" not in result


@pytest.mark.parametrize("kind",["hinge","slide"])
def test_scalar_joint_mapping_uses_exact_decoded_public_enum_values(kind):
    raw = xml()
    if kind == "slide":
        for i in range(6):
            raw = raw.replace(f'<joint name="j{i}"/>'.encode(),f'<joint name="j{i}" type="slide"/>'.encode())
    ctx = context(xml_bytes=raw)
    expected = int(mj.mjtJoint.mjJNT_HINGE if kind == "hinge" else mj.mjtJoint.mjJNT_SLIDE)
    assert [int(value) for value in ctx.model.jnt_type[:6]] == [expected]*6
    assert apply(ctx)["PRIVATE"] is True


def test_quaternion_shape_only_and_negative_zero_exact_qpos_bits_no_repair():
    ctx = context()
    value = state()
    value["body_poses_xyz_wxyz"][0][3:] = [2.,0.,0.,0.]  # Deliberately nonunit, no new norm gate.
    result = apply(ctx,value)
    assert ctx.data.qpos[6:].tobytes() == np.asarray(value["body_poses_xyz_wxyz"][0],dtype=ctx.data.qpos.dtype).tobytes()
    assert ctx.data.qpos[:6].tobytes() == np.asarray(value["joint_positions_rad"],dtype=ctx.data.qpos.dtype).tobytes()
    assert_reference(ctx,result,reference(mj.MjModel.from_xml_string(xml().decode()),mapping(),value))


def test_ignored_recorded_velocity_force_arm_parity_not_certified_or_used_as_reference():
    ctx = context()
    one = apply(ctx)
    other = state()
    other["joint_velocities_rad_s"] = [-555.]*6
    other["arm_poses_xyz_wxyz"][0][0] = -999.
    other["body_velocities_m_s_rad_s"][0][0] = -777.
    two = apply(ctx,other)
    assert one["local_FK_binding"] == two["local_FK_binding"]
    assert one["recorded_fullstate_canonical_sha256"] != two["recorded_fullstate_canonical_sha256"]
    assert two["arm_relative_pose_parity_certified"] is False


@pytest.mark.parametrize("change",["jointshape","pose_shape","bodypopulation","bool","nonfinite","unknown","jointvelshape","armshape"])
def test_bad_fullstate_rejected_before_data_mutation(change):
    ctx = context()
    value = state()
    if change == "jointshape": value["joint_positions_rad"].pop()
    elif change == "pose_shape": value["body_poses_xyz_wxyz"][0].pop()
    elif change == "bodypopulation":
        value["body_poses_xyz_wxyz"].append(value["body_poses_xyz_wxyz"][0][:])
        value["body_velocities_m_s_rad_s"].append([0.]*6)
    elif change == "bool": value["joint_positions_rad"][0] = True
    elif change == "nonfinite": value["body_poses_xyz_wxyz"][0][0] = float('nan')
    elif change == "unknown": value["body_origin_oracle"] = [1.,2.,3.]
    elif change == "jointvelshape": value["joint_velocities_rad_s"].pop()
    elif change == "armshape": value["arm_poses_xyz_wxyz"].pop()
    before = {name:getattr(ctx.data,name).tobytes() for name in ARRAYS}
    with pytest.raises(ValueError):
        ctx.apply_portable_state(value,expected_source_identity=ctx.source_binding,expected_state_sha256="0"*64)
    assert {name:getattr(ctx.data,name).tobytes() for name in ARRAYS} == before


def test_stale_scene_state_or_mapping_identity_rejected_before_apply():
    ctx = context()
    original = ctx.data.qpos.tobytes()
    for key in ("xml_sha256","mapping_bytes_sha256"):
        identity = ctx.source_binding
        identity[key] = "0"*64
        with pytest.raises(ValueError): apply(ctx,identity=identity)
    with pytest.raises(PositionFKError,match="state content identity"):
        ctx.apply_portable_state(state(),expected_source_identity=ctx.source_binding,expected_state_sha256="0"*64)
    assert ctx.data.qpos.tobytes() == original


@pytest.mark.parametrize("change",["body_name","joint_name","link_name","offset","missingbody","duplicatejoint","nativeIDtype","staticID","unknown"])
def test_mapping_names_population_offsets_types_rejected(change):
    m = mapping()
    if change == "body_name": m["body_names"] = ["missing"]
    elif change == "joint_name": m["joint_names"][0] = "missing"
    elif change == "link_name": m["link_names"][0] = "missing"
    elif change == "offset": m["qpos_offsets"] = [7]
    elif change == "missingbody": m["body_names"] = []
    elif change == "duplicatejoint": m["joint_names"][1] = m["joint_names"][0]
    elif change == "nativeIDtype": m["body_ids"] = [True]
    elif change == "staticID": m["static_body_id"] = 1
    elif change == "unknown": m["default_missing_bodies"] = True
    with pytest.raises(ValueError): context(map_value=m)


@pytest.mark.parametrize("change",["missingfree","extrafree","extrajoint","ballarm"])
def test_actual_model_complete_free_joint_coverage_no_hidden_filling(change):
    raw = xml()
    if change == "missingfree": raw = raw.replace(b'<freejoint/>',b'')
    elif change == "extrafree": raw = raw.replace(b'</worldbody>',b'<body name="hidden"><freejoint/><geom type="sphere" size=".01" mass=".1"/></body></worldbody>')
    elif change == "extrajoint": raw = raw.replace(b'</worldbody>',b'<body name="hidden"><joint/><geom type="sphere" size=".01" mass=".1"/></body></worldbody>')
    elif change == "ballarm": raw = raw.replace(b'<joint name="j0"/>',b'<joint name="j0" type="ball"/>')
    with pytest.raises(ValueError): context(xml_bytes=raw)


def test_raw_mapping_bytes_bound_not_just_parsed_values_and_duplicate_keys_reject():
    raw,assets,map_bytes = xml(),{},canonical(mapping())
    expected = source_identity(raw,assets,map_bytes)
    with pytest.raises(ValueError,match="identity"):
        PrivatePositionFKContext.from_source(xml_bytes=raw,assets=assets,mapping_json_bytes=map_bytes+b' ',expected_source_identity=expected)
    duplicate = b'{"static_body_id":0,"static_body_id":0}'
    with pytest.raises(ValueError,match="Duplicate"):
        PrivatePositionFKContext.from_source(xml_bytes=raw,assets=assets,mapping_json_bytes=duplicate,
                                            expected_source_identity=source_identity(raw,assets,duplicate))


@pytest.mark.parametrize("change",["include","plugin","path","traversal","nonstl","DTD","unreferenced","missing","casealias"])
def test_unsupported_or_unpinned_resource_contract_fails_closed(change):
    raw,assets = xml(mesh=True),{"solid.stl":stl()}
    if change == "include": raw = raw.replace(b'<worldbody>',b'<include file="foreign.xml"/><worldbody>')
    elif change == "plugin": raw = raw.replace(b'<worldbody>',b'<extension><plugin plugin="anything"/></extension><worldbody>')
    elif change == "path": raw = raw.replace(b'file="solid.stl"',b'file="dir/solid.stl"')
    elif change == "traversal": assets = {"../solid.stl":stl()}
    elif change == "nonstl": raw,assets = raw.replace(b'solid.stl',b'solid.obj'),{"solid.obj":b'not supported'}
    elif change == "DTD": raw = b'<!DOCTYPE mujoco []>'+raw
    elif change == "unreferenced": assets["unknown.stl"] = stl()
    elif change == "missing": assets = {}
    elif change == "casealias": assets["SOLID.STL"] = stl()
    with pytest.raises(ValueError): context(xml_bytes=raw,assets=assets)


def test_vfs_precedence_and_no_disk_fallback_preserves_original_xml(tmp_path):
    disk = tmp_path/"solid.stl"
    disk.write_bytes(b'INVALID DISK BYTES MUST NOT BE READ AS ASSET')
    raw = xml(mesh=True,meshdir=str(tmp_path))
    ctx = context(xml_bytes=raw,assets={"solid.stl":stl()})
    assert ctx.source_binding["xml_sha256"] == sha(raw)
    apply(ctx)
    disk.write_bytes(stl())
    # Correct on-disk bytes must NOT rescue incorrect provided VFS bytes.
    with pytest.raises(ValueError): context(xml_bytes=raw,assets={"solid.stl":b'INVALID PROVIDED VFS STL'})
    absent = xml(mesh=True,meshdir=str(tmp_path/"does-not-exist"))
    assert apply(context(xml_bytes=absent,assets={"solid.stl":stl()}))["PRIVATE"] is True


@pytest.mark.parametrize("change",["gravity","material","camera","qpos0","bodypose"])
def test_full_mjb_mutation_guard_before_qpos_and_preserved_poison_no_repair(change):
    ctx = context()
    before = ctx.data.qpos.tobytes()
    if change == "gravity": ctx.model.opt.gravity[2] += .1
    elif change == "material": ctx.model.geom_rgba[0,0] += .1
    elif change == "camera": ctx.model.cam_fovy[0] += .1
    elif change == "qpos0": ctx.model.qpos0[0] += .1
    elif change == "bodypose": ctx.model.body_pos[1,0] += .1
    with pytest.raises(PositionFKError,match="serialized static model changed"):
        apply(ctx)
    assert ctx.data.qpos.tobytes() == before
    assert ctx.failure_evidence["expected"] != ctx.failure_evidence["actual"]
    print(json.dumps(dict(expected_negative_mutation=change,guard_failure_preserved=ctx.failure_evidence),sort_keys=True))
    with pytest.raises(PositionFKError,match="remains poisoned"):
        apply(ctx)


def test_replaced_public_api_rejected_before_apply_and_poison_persists(monkeypatch):
    ctx = context()
    before = ctx.data.qpos.tobytes()
    original = mj.mj_kinematics
    monkeypatch.setattr(mj,"mj_kinematics",lambda *args:None)
    with pytest.raises(PositionFKError,match="API replaced"):
        apply(ctx)
    assert ctx.data.qpos.tobytes() == before
    print(json.dumps(dict(expected_negative_mutation="public_API",guard_failure_preserved=ctx.failure_evidence),sort_keys=True))
    monkeypatch.setattr(mj,"mj_kinematics",original)
    with pytest.raises(PositionFKError,match="remains poisoned"):
        apply(ctx)


@pytest.mark.parametrize("failure", ["serializer_exception", "missing_public_API"])
def test_pre_apply_guard_exception_preserves_failure_and_cannot_be_repaired(monkeypatch, failure):
    ctx = context()
    before = {name:getattr(ctx.data,name).tobytes() for name in ARRAYS}

    def unavailable_serializer():
        raise RuntimeError("simulated serialization failure, not an actual allocation or native failure")

    with monkeypatch.context() as temporary:
        if failure == "serializer_exception":
            temporary.setattr(ctx,"_serialize_model",unavailable_serializer)
        else:
            temporary.delattr(mj,"mj_sizeModel")
        with pytest.raises(PositionFKError,match="poisoned"):
            apply(ctx)
    assert {name:getattr(ctx.data,name).tobytes() for name in ARRAYS} == before
    assert ctx.failure_evidence["reason"] == "pre-apply guard failure"
    assert ctx.failure_evidence["error_type"] == ("RuntimeError" if failure == "serializer_exception" else "AttributeError")
    # Restoring the failed API/serializer cannot silently rehabilitate a context.
    with pytest.raises(PositionFKError,match="remains poisoned"):
        apply(ctx)


def test_installed_file_identity_failure_preserved_without_editing_real_files(monkeypatch):
    ctx = context()
    read = Path.read_bytes
    own_source = Path(__file__).resolve().parents[1]/"src/so101/private_position_fk.py"
    def changed(path): return b'simulated changed source bytes' if path == own_source else read(path)
    monkeypatch.setattr(Path,"read_bytes",changed)
    with pytest.raises(PositionFKError,match="identity file changed"):
        apply(ctx)
    assert ctx.failure_evidence["file"] == "bridge_source"
    print(json.dumps(dict(expected_negative_mutation="simulated_file_bytes",guard_failure_preserved=ctx.failure_evidence),sort_keys=True))


def test_stat_cache_skips_unchanged_files_but_full_rehash_at_join_detects_content_change(monkeypatch):
    ctx = context()
    apply(ctx)  # First guard performs a full rehash and fills the (inode,size,mtime_ns) cache.
    read = Path.read_bytes
    own_source = Path(__file__).resolve().parents[1]/"src/so101/private_position_fk.py"
    monkeypatch.setattr(Path,"read_bytes",lambda path: b'simulated changed source bytes' if path == own_source else read(path))
    apply(ctx)  # Same stat key: documented, approved trade-off — not rehashed within a join.
    ctx.request_full_rehash()  # Join boundary.
    with pytest.raises(PositionFKError,match="identity file changed"):
        apply(ctx)
    assert ctx.failure_evidence["file"] == "bridge_source"


def test_stat_key_change_triggers_rehash_and_detection(monkeypatch):
    ctx = context()
    apply(ctx)
    read, stat = Path.read_bytes, Path.stat
    own_source = Path(__file__).resolve().parents[1]/"src/so101/private_position_fk.py"
    monkeypatch.setattr(Path,"read_bytes",lambda path: b'changed' if path == own_source else read(path))
    class S:
        def __init__(self,s): self.st_ino,self.st_size,self.st_mtime_ns = s.st_ino,s.st_size,s.st_mtime_ns+1
    monkeypatch.setattr(Path,"stat",lambda path,*a,**k: S(stat(path)) if path == own_source else stat(path,*a,**k))
    with pytest.raises(PositionFKError,match="identity file changed"):
        apply(ctx)


def test_skip_preapply_guard_honoured_only_directly_after_verified_guard(monkeypatch):
    ctx = context()
    calls = []
    guard = ctx._guard
    monkeypatch.setattr(ctx,"_guard",lambda: calls.append(1) or guard())
    value = state(); digest = sha(canonical(value))
    binding = ctx.apply_portable_state(value,expected_source_identity=ctx.source_binding,
                                       expected_state_sha256=digest,skip_preapply_guard=True)
    assert len(calls) == 2  # Ignored: no preceding verified guard -> full pre-apply guard ran.
    ctx.verify_private_binding(binding); calls.clear()
    ctx.apply_portable_state(value,expected_source_identity=ctx.source_binding,
                             expected_state_sha256=digest,skip_preapply_guard=True)
    assert len(calls) == 1  # Honoured: only the post-FK guard.
    calls.clear()
    ctx.apply_portable_state(value,expected_source_identity=ctx.source_binding,
                             expected_state_sha256=digest,skip_preapply_guard=True)
    assert len(calls) == 2  # Previous op was apply, not verify -> ignored again.


@pytest.mark.parametrize("change",["gravity","material","camera","qpos0","bodypose"])
def test_split_static_mode_still_catches_nonbulk_mutation_on_every_guard(change):
    ctx = context(); ctx.enable_join_static_split()
    apply(ctx)
    if change == "gravity": ctx.model.opt.gravity[2] += .1
    elif change == "material": ctx.model.geom_rgba[0,0] += .1
    elif change == "camera": ctx.model.cam_fovy[0] += .1
    elif change == "qpos0": ctx.model.qpos0[0] += .1
    elif change == "bodypose": ctx.model.body_pos[1,0] += .1
    with pytest.raises(PositionFKError,match="non-bulk static model fields changed"):
        apply(ctx)
    with pytest.raises(PositionFKError,match="remains poisoned"):
        apply(ctx)


def mesh_context():
    raw = xml(mesh=True)
    assets = {"solid.stl": stl()}
    return context(raw, assets)


def test_split_static_mesh_mutation_passes_per_guard_but_full_join_check_poisons():
    try:
        ctx = mesh_context()
    except Exception as error:
        pytest.skip(f"mesh fixture unavailable: {error}")
    if ctx.model.nmesh == 0: pytest.skip("fixture has no mesh")
    ctx.enable_join_static_split()
    binding = apply(ctx)
    ctx.model.mesh_vert[0, 0] += 1e-3            # bulk mesh data mutated mid-join
    binding = apply(ctx)                           # per-guard non-bulk check does not see it
    ctx.request_full_static_check()               # join boundary
    with pytest.raises(PositionFKError,match="serialized static model changed"):
        ctx.verify_private_binding(binding)
    with pytest.raises(PositionFKError,match="remains poisoned"):
        apply(ctx)


def test_split_static_full_check_passes_when_unchanged_and_default_mode_unchanged():
    ctx = context(); ctx.enable_join_static_split()
    binding = apply(ctx); ctx.request_full_static_check()
    assert ctx.verify_private_binding(binding)["static_guard_cost"]["full_static"] is True
    plain = context(); b = apply(plain)
    assert plain.verify_private_binding(b)["static_guard_cost"]["full_static"] is True  # default: every guard full


@pytest.mark.parametrize("task,world,folder,packet_rel,packet_sha,contract_sha,expected",[
    ("VIEW","seed-101","command-001","render-repeatability-audit-v1","5554fdcb338ab6e52630fb5028dfe77a7febac48ca5afdca9f8c69d466fe94d0","b2ecb83ca061f7b4a993ae4e787783ad898f872d57f98ebb629d2283931b56ac",7),
    ("GRASP","seed-102","command-002","render-audit-grasp-v1","748b8bb01a7f7ca67e4257e91b40063a0c275bf0ef8e066b31930f6343bd1fff","973b9c2b43c7e20db7bb9d3370a3486518d0084b4b086c99944721048ec5f88a",61),
    ("PLACE","seed-102","command-003","render-audit-place-v1","e173b67308ad330397a2aebdd99c87c750959cc49dccdd848fb46bb9d5499d28","2ba11bef735a44115ba91bb871b222b7badb2006e7855a435f736cfac8ceaa32",2),
    ("PUSH","seed-102-segment003","command-001","render-audit-push-v1","77a0b50b7bde2bc2df0b7b8ece7e5d4871bdbd5059a5f644e5665f95727af206","b915946c12685bdaf0dcff69eb18074d7ef087677f89b9a3ed36794a9219114a",3),
])
def test_all_immutable_export_history_states_real_cpu_FK_samehost_reference(task,world,folder,packet_rel,packet_sha,contract_sha,expected,non_fk_tripwires):
    data = Path(os.environ.get("BEHAVIOR_LIVE_FIXTURE_DATA","/Library/MgardnerWeb/private/data/lego-robot-data"))
    root = data/"outputs/rust-lm-behavior-v2"/world
    path = root/folder/"consumer-contract-v1/contract.json"
    if not path.is_file(): pytest.skip("Optional immutable fixture absent; no download/native replay")
    observed = {}
    def pinned(file,sha256):
        raw = file.read_bytes()
        assert sha(raw) == sha256,str(file)
        observed[file] = sha256
        return raw
    def local(recorded):
        prefix = "/mnt/dockyard/lego-robot-data/"
        assert recorded.startswith(prefix)
        result = (data/recorded[len(prefix):]).resolve()
        assert result.is_relative_to(data.resolve())
        return result
    contract = json.loads(pinned(path,contract_sha))
    qualification = json.loads(pinned(root/folder/"qualification.json",contract["qualification"]["sha256"]))
    record = json.loads(pinned(root/folder/"command.json",contract["command"]["sha256"]))
    scene = json.loads(pinned(root/"scene.json",contract["source_scene"]["sha256"]))
    packet = json.loads(pinned(root/packet_rel/"inputs.json",packet_sha))
    raw_xml = pinned(local(packet["source_geometry_xml"]["path"]),packet["source_geometry_xml"]["sha256"])
    assets = {}
    for info in packet["immutable_source_references"]:
        if info["path"].endswith(".stl"):
            file = local(info["path"])
            assert file.name not in assets
            assets[file.name] = pinned(file,info["sha256"])
    # Mapping is an embedded field in the pinned packet. These exact supplied
    # canonical JSON bytes are bound; NOT claimed to be a raw source-file slice.
    map_bytes = canonical(packet["mapping"])
    samples = [json.loads(line) for line in pinned(path.parent/"state-target-contract.jsonl",contract["samples"]["sha256"]).splitlines()]
    source = []
    for info in qualification["source_frames"]:
        file = (root/info["path"]).resolve()
        assert file.is_relative_to(root.resolve()) and file.name == "frames.jsonl"
        source.extend(json.loads(line) for line in pinned(file,info["sha256"]).splitlines())
    assert len(samples) == expected and contract["admitted"] is False and contract["training_ready_starts"] == 0
    identity = source_identity(raw_xml,assets,map_bytes)
    ctx = PrivatePositionFKContext.from_source(xml_bytes=raw_xml,assets=assets,mapping_json_bytes=map_bytes,expected_source_identity=identity)
    reference_model = mj.MjModel.from_xml_string(raw_xml.decode(),assets=assets)
    report = dict(task=task,kind="PRIVATE CPU FK ONLY, NOT renders/native replay",status="running",
                  source_identity=identity,mapping_byte_origin="canonical JSON of pinned packet mapping field",
                  static_model=ctx.static_binding,cases=[],public_non_FK_tripwires=non_fk_tripwires,
                  source_file_pins={str(file):value for file,value in observed.items()},
                  reference_pipeline="separate SAME-HOST named qpos + mj_kinematics/mj_fwdPosition only, no full-forward")
    try:
        for sample_index,value in enumerate(samples):
            package = package_sample(value,source,frozen_command=record["command"],family_id=scene["family_id"],split=scene["frozen_family_split"])
            for slot,request in enumerate(package["private_render_requests"]):
                actual = request["state"]
                state_sha = sha(canonical(actual))
                result = ctx.apply_portable_state(actual,expected_source_identity=identity,expected_state_sha256=state_sha)
                if "installed_API_file_provenance" not in report:
                    report["installed_API_file_provenance"] = deepcopy(result["installed_API_file_provenance"])
                independent = reference(reference_model,packet["mapping"],actual)
                assert_reference(ctx,result,independent)
                report["cases"].append(dict(sample=sample_index,slot=slot,source_row=request["source_row"],state_sha256=state_sha,
                    actual8array_binding=result["local_FK_binding"],all8_samehost_dtype_shape_raw_equal=True,cost=result["cost"]))
        assert len(report["cases"]) == expected*4
        assert result["public_position_stage_counts"] == {"mj_kinematics":expected*4,"mj_fwdPosition":expected*4}
        for file,expected_sha in observed.items(): assert sha(file.read_bytes()) == expected_sha
        report.update(status="MATCH",bridge_FK_applications=len(report["cases"]),separate_reference_FK_applications=len(report["cases"]),
                      unique_recorded_states=len({case["state_sha256"] for case in report["cases"]}),source_files_rehashed_unchanged=True)
    except Exception as error:
        report.update(status="FAILED_PRESERVED",error_type=type(error).__name__,error=str(error),guard_failure=ctx.failure_evidence)
        raise
    finally:
        report["timing_totals_s"] = {key:sum(case["cost"][phase][key] for case in report["cases"] for phase in ("before_static_guard","after_static_guard"))
                                      for key in ("serialization_copy_s","hash_s","installed_file_rehash_s")}
        report["timing_totals_s"]["position_stages_s"] = sum(case["cost"]["position_stages_s"] for case in report["cases"])
        destination = os.environ.get("POSITION_FK_AUDIT_OUTPUT")
        if destination:
            output = Path(destination)/(task+"-private-FK-evidence.json")
            with output.open("x") as stream: json.dump(report,stream,indent=2,allow_nan=False)
        print(json.dumps({key:value for key,value in report.items() if key not in ("cases","source_identity","source_file_pins","installed_API_file_provenance")},sort_keys=True))
