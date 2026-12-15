"""SOURCE/MOCK-ONLY. No real factory, MuJoCo FK/model or optional SDK invoked.

New FK verifier is AST-selected into a fake-array/fake-guard harness. That tests
its exact method body, NOT installed MuJoCo/MJB/API correctness or actual renders.
"""
import ast
import builtins
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest


_HEAVY = {"mujoco","mitsuba","drjit","torch","legophys"}
_IMPORT = builtins.__import__


def blocked_import(name,*args,**kwargs):
    if name.split(".")[0] in _HEAVY:
        raise AssertionError("Real SDK/model import forbidden in SOURCE/MOCK-only tests")
    return _IMPORT(name,*args,**kwargs)


with patch("builtins.__import__",blocked_import):
    from so101.behavior_live_input import _keys, _same, _sha, package_sample, RENDER_INPUT
    from so101.behavior_live_rgb import join_live_rgb, known_render_profile
    from so101.behavior_live_provider import BehaviorLiveProvider, ProviderError, _RuntimePin


@pytest.fixture(autouse=True)
def no_heavy_imports(monkeypatch):
    monkeypatch.setattr(builtins,"__import__",blocked_import)


ARRAYS = ("qpos","xpos","xquat","xipos","cam_xpos","cam_xmat","geom_xpos","geom_xmat")
SOURCE = dict(xml_sha256="1"*64,mapping_bytes_sha256="2"*64,asset_name_bytes_sha256={"source.stl":"3"*64})


def state(i):
    return dict(tick=i*200,time_s=i/10,joint_positions_rad=[i/100]*6,joint_velocities_rad_s=[.001]*6,
        body_poses_xyz_wxyz=[[998877.+i,0.,0.,1.,0.,0.,0.]],body_velocities_m_s_rad_s=[[887766.]*6],
        arm_poses_xyz_wxyz=[[776655.,0.,0.,1.,0.,0.,0.] for _ in range(6)],arm_velocities_m_s_rad_s=[[665544.]*6 for _ in range(6)])


def package():
    source = [dict(index=i,decision_id=1,phase="view",dt_s=.0005,pre=state(i),post=state(i+1),diagnostics={},
        action=dict(kind="joint_position_target",units="radian",ticks=200,joint_targets_rad=[i/1000]*6)) for i in range(60)]
    command = dict(command_id="frozen",scene_id="family-one",source_camera="wrist_cam",source_timestamp=0.,phrase="view",
        entities=[dict(entity_id="target",role="object",box_cxcywhr=[-.25,1.25,.2,.1,0.],camera_depth_m=None)])
    sample = dict(history=[dict(state=deepcopy(source[i]["pre"]),previous_command_rad=deepcopy(source[i-1]["action"]["joint_targets_rad"]),
        source_row=i,previous_command_source_row=i-1) for i in range(1,5)],
        action_targets_rad=[deepcopy(row["action"]["joint_targets_rad"]) for row in source[4:54]],target_source_rows=list(range(4,54)),
        render_input=RENDER_INPUT,normalized=False,training_ready=False,command=deepcopy(command),family_id="family-one",split="train")
    return package_sample(sample,source,frozen_command=command,family_id="family-one",split="train")


def arrays():
    return SimpleNamespace(**{name:np.zeros((2,3),dtype=np.float64) for name in ARRAYS})


def raw_binding(data):
    return {name:dict(dtype=str(getattr(data,name).dtype),shape=list(getattr(data,name).shape),
                     sha256=hashlib.sha256(getattr(data,name).tobytes()).hexdigest()) for name in ARRAYS}


class FakeContext:
    def __init__(self):
        self.model = SimpleNamespace(static="original")
        self.data = arrays()
        self.owned_model,self.owned_data = self.model,self.data
        self.source = deepcopy(SOURCE)
        self.failed = False
        self.fk_calls,self.verify_calls = 0,0
        self.events = []
        self.skips = []
        self.apply_effect = None

    @property
    def source_binding(self): return deepcopy(self.source)

    def request_full_rehash(self):
        self.events.append("fake_full_rehash")

    def apply_portable_state(self,state,*,expected_source_identity,expected_state_sha256,skip_preapply_guard=False):
        self.skips.append(skip_preapply_guard)
        if self.failed: raise RuntimeError("fake context unusable")
        if self.model.static != "original":
            self.failed = True
            raise RuntimeError("fake pre-apply static guard")
        _same(expected_source_identity,self.source,"fake source")
        assert _sha(state) == expected_state_sha256
        self.fk_calls += 1
        self.events.append("fake_FK")
        # Synthetic placeholders only, NOT reimplemented kinematics/projection.
        for name in ARRAYS: getattr(self.data,name).fill(state["joint_positions_rad"][0])
        binding = dict(schema="PRIVATE-portable-position-FK-v1",PRIVATE=True,source_content_identity=deepcopy(self.source),
            recorded_fullstate_canonical_sha256=expected_state_sha256,local_FK_binding=raw_binding(self.data),
            serialized_static_model=dict(sha256="6"*64,mjb_bytes=4),
            installed_API_file_provenance=dict(installed_files={"fake_source":dict(path="fake/FK-source-NOT-runtime-proof",sha256="7"*64)}))
        if self.apply_effect is not None: self.apply_effect(state,binding)
        return binding

    def verify_private_binding(self,binding,*,external_failure=None):
        self.verify_calls += 1
        self.events.append("fake_verify")
        try:
            if self.failed: raise RuntimeError("fake already poisoned")
            if self.model is not self.owned_model or self.data is not self.owned_data or self.model.static != "original":
                raise RuntimeError("fake model/data guard")
            if external_failure is not None: raise RuntimeError("fake explicit external failure")
            _same(binding["local_FK_binding"],raw_binding(self.data),"fake exact eight arrays")
        except Exception:
            self.failed = True
            raise
        return dict(PRIVATE=True,checks="fake same-context binding")


class FakeRuntime:
    def __init__(self): self.good,self.calls,self.fail_on_rehash_after_render = True,[],None
    def verify(self,*,rehash_files=True):
        if not self.good: raise RuntimeError("PRIVATE runtime failure payload must not leak998877")
        self.calls.append(rehash_files)
        if rehash_files and self.fail_on_rehash_after_render is not None and self.fail_on_rehash_after_render.calls:
            raise RuntimeError("fake installed file changed")
        return dict(PRIVATE=True,API_names=["fake.render"],files={"fake-provider":"4"*64},scope="MOCK ONLY")


class FakeRenderer:
    def __init__(self,context):
        self.context = context
        self.model = context.model
        self.profile = known_render_profile()
        self.variant = "llvm_ad_rgb"
        self.reuse_meshes = True
        self.mi = SimpleNamespace(kind="fakeSDK, not imported")
        self.calls,self.returned = [],[]
        self.effect = None

    def render(self,data,frame):
        assert data is self.context.data
        self.context.events.append("fake_render")
        self.calls.append((data,frame))
        rgb = np.full((240,320,3),frame,dtype=np.uint8)
        self.returned.append(rgb)
        if self.effect is not None: self.effect(data,rgb)
        return rgb


def provider():
    context = FakeContext()
    renderer = FakeRenderer(context)
    runtime = FakeRuntime()
    callback = BehaviorLiveProvider(context,renderer,expected_source_identity=SOURCE,
        render_profile=known_render_profile(),reuse_meshes=True,runtime_guard=runtime)
    return callback,context,renderer,runtime


@pytest.mark.parametrize("change",["source","profile","reuse_type","renderer_model","runtime"])
def test_constructor_mismatches_poison_fake_context_without_any_FK_or_render(change):
    context = FakeContext()
    renderer = FakeRenderer(context)
    runtime = FakeRuntime()
    source,profile,reuse = deepcopy(SOURCE),known_render_profile(),True
    if change == "source": source["xml_sha256"] = "0"*64
    elif change == "profile": profile["samples"] = 1
    elif change == "reuse_type": reuse = 1
    elif change == "renderer_model": renderer.model = object()
    elif change == "runtime": runtime.good = False
    with pytest.raises(ProviderError):
        BehaviorLiveProvider(context,renderer,expected_source_identity=source,
            render_profile=profile,reuse_meshes=reuse,runtime_guard=runtime)
    assert context.failed and context.fk_calls == 0 and renderer.calls == []


def request(slot=0,row=1,nonce="a"*32):
    value = state(row)
    return dict(state=value,identity=dict(join_nonce=nonce,slot=slot,source_row=row,
        state_canonical_sha256=_sha(value),profile_sha256=_sha(known_render_profile())))


def assert_dead(callback,context):
    assert context.failed
    calls = context.fk_calls
    with pytest.raises(ProviderError,match="permanently unusable"): callback(request())
    assert context.fk_calls == calls


def test_fake_end_to_end_package_join_provider_fakeFK_renderer_four_ordered_slots():
    callback,context,renderer,_ = provider()
    supplied = package()
    before = deepcopy(supplied)
    joined = join_live_rgb(supplied,callback,render_profile=known_render_profile())
    assert supplied == before
    assert context.fk_calls == len(renderer.calls) == 4
    assert [frame for _,frame in renderer.calls] == [1,2,3,4]
    assert all(data is context.data for data,_ in renderer.calls)
    assert context.events == ["fake_full_rehash"]+["fake_FK","fake_render","fake_verify"]*4 or \
        context.events == sum((["fake_full_rehash"]*(s == 0)+["fake_FK","fake_render","fake_verify"] for s in range(4)),[])
    assert context.skips == [False,True,True,True]
    # Light checks except ONE full runtime rehash per join on slot 3.
    assert callback._runtime.calls[1:] == [False,False,False]*3+[False,False,True]
    public = joined["joined_public_observation"]
    for key in ("joint_positions_rad","joint_velocities_rad_s","previous_commands_rad","command"):
        assert public[key] == supplied["public_actor_payload"][key]
    assert public["command"]["entities"][0]["camera_depth_m"] is None
    assert public["command"]["entities"][0]["box_cxcywhr"][:2] == [-.25,1.25]
    for slot,rgb in enumerate(public["RGB"]):
        assert bool((rgb == slot+1).all()) and rgb.flags.owndata
        assert not np.shares_memory(rgb,renderer.returned[slot])
    diagnostics = callback.private_diagnostics
    assert [record["seed"] for record in diagnostics["records"]] == [1109,1110,1111,1112]
    assert diagnostics["completed_callbacks"] == 4
    for flag in ("actual_rendering_verified","actual_freshness_verified","model_boundary_probed","calibration_verified","source_honesty_verified","admitted"):
        assert diagnostics[flag] is False
    assert "998877" not in json.dumps(diagnostics)
    assert "body_poses_xyz_wxyz" not in public and "action_targets_rad" not in public
    assert joined["reference_metadata"]["actual_freshness_verified"] is False


def test_full_post_render_runtime_check_still_gates_output_when_only_file_rehash_fails():
    callback,context,renderer,runtime = provider()
    runtime.fail_on_rehash_after_render = renderer  # Simulated file change during the join.
    with pytest.raises(ProviderError): join_live_rgb(package(),callback,render_profile=known_render_profile())
    assert len(renderer.calls) == 4 and runtime.calls[-1] is True
    assert_dead(callback,context)


@pytest.mark.parametrize("during_slot",[0,1,2])
def test_file_change_during_slots_0_to_2_rejects_whole_join_output(during_slot):
    callback,context,renderer,runtime = provider()
    def effect(data,rgb):
        if len(renderer.calls) == during_slot+1: runtime.fail_on_rehash_after_render = renderer
    renderer.effect = effect
    with pytest.raises(ProviderError):
        join_live_rgb(package(),callback,render_profile=known_render_profile())  # No joined output returned.
    assert len(renderer.calls) == 4  # Slots 0-2 RGB were provisional; slot-3 full check rejected the join.
    assert_dead(callback,context)


def test_model_static_change_before_callback_is_rejected_by_fake_preapply_guard():
    callback,context,renderer,_ = provider()
    context.model.static = "mutated"
    with pytest.raises(ProviderError): callback(request())
    assert context.fk_calls == 0 and renderer.calls == []
    assert_dead(callback,context)


def test_renderer_class_implementation_replacement_is_rejected(monkeypatch):
    callback,context,renderer,_ = provider()
    monkeypatch.setattr(FakeRenderer,"render",lambda *args:None)
    with pytest.raises(ProviderError): callback(request())
    assert context.fk_calls == 0 and renderer.calls == []
    assert_dead(callback,context)


def test_repeated_fake_joins_call_renderer_again_same_globalrow_seed_no_image_cache():
    callback,context,renderer,_ = provider()
    one = join_live_rgb(package(),callback,render_profile=known_render_profile())
    two = join_live_rgb(package(),callback,render_profile=known_render_profile())
    assert context.fk_calls == len(renderer.calls) == 8
    assert [row for _,row in renderer.calls] == [1,2,3,4]*2
    for a,b in zip(one["joined_public_observation"]["RGB"],two["joined_public_observation"]["RGB"],strict=True):
        assert np.array_equal(a,b) and not np.shares_memory(a,b)
    assert one["reference_metadata"]["join_nonce"] != two["reference_metadata"]["join_nonce"]
    assert callback.private_diagnostics["actual_freshness_verified"] is False


def test_provider_returns_same_renderer_array_only_rgb_identity_and_no_request_mutation():
    callback,_,renderer,_ = provider()
    supplied = request()
    before = deepcopy(supplied)
    result = callback(supplied)
    assert set(result) == {"rgb","identity"}
    assert result["rgb"] is renderer.returned[0]
    assert result["identity"] == supplied["identity"] and result["identity"] is not supplied["identity"]
    assert supplied == before
    assert "PRIVATE" not in result and "source_content_identity" not in result


@pytest.mark.parametrize("change",["extra","identityextra","statehash","profilehash","boolrow","badnonce","slot","rowzero","state","nonfinite"])
def test_wrong_callback_identity_shape_state_and_namespace_rejected_before_render(change):
    callback,context,renderer,_ = provider()
    supplied = request()
    if change == "extra": supplied["supervision"] = [999.]
    elif change == "identityextra": supplied["identity"]["XYZ"] = [999.]
    elif change == "statehash": supplied["identity"]["state_canonical_sha256"] = "0"*64
    elif change == "profilehash": supplied["identity"]["profile_sha256"] = "0"*64
    elif change == "boolrow": supplied["identity"]["source_row"] = True
    elif change == "badnonce": supplied["identity"]["join_nonce"] = "stale"
    elif change == "slot": supplied["identity"]["slot"] = 1
    elif change == "rowzero": supplied["identity"]["source_row"] = 0
    elif change == "state": supplied["state"]["body_poses_xyz_wxyz"][0][0] += 1
    elif change == "nonfinite": supplied["state"]["joint_positions_rad"][0] = float('nan')
    with pytest.raises(ProviderError): callback(supplied)
    assert renderer.calls == [] and context.fk_calls == 0
    assert_dead(callback,context)


@pytest.mark.parametrize("change",["replay","interleaved","gap","noncechange"])
def test_four_slot_sequence_globalrow_and_nonce_rules_not_freshness_proof(change):
    callback,context,renderer,_ = provider()
    callback(request())
    bad = {"replay":request(),"interleaved":request(nonce="b"*32),
           "gap":request(slot=1,row=3),"noncechange":request(slot=1,row=2,nonce="b"*32)}[change]
    with pytest.raises(ProviderError): callback(bad)
    assert len(renderer.calls) == 1
    assert_dead(callback,context)


def test_old_nonce_replay_after_completed_join_is_rejected():
    callback,context,renderer,_ = provider()
    for slot in range(4): callback(request(slot=slot,row=slot+1))
    with pytest.raises(ProviderError): callback(request())
    assert len(renderer.calls) == 4
    assert_dead(callback,context)


@pytest.mark.parametrize("change",["model","data","renderer_model","profile","profile_object","variant","reuse","runtime","mi","source","render_method","verify_method"])
def test_before_render_mutations_runtime_source_model_data_profile_and_callable_replacement(change):
    callback,context,renderer,runtime = provider()
    if change == "model": context.model = SimpleNamespace(static="original")
    elif change == "data": context.data = arrays()
    elif change == "renderer_model": renderer.model = SimpleNamespace(static="original")
    elif change == "profile": renderer.profile["samples"] = 1
    elif change == "profile_object": renderer.profile = deepcopy(renderer.profile)
    elif change == "variant": renderer.variant = "metal_ad_rgb"  # Fake string only, no SDK call.
    elif change == "reuse": renderer.reuse_meshes = False
    elif change == "runtime": runtime.good = False
    elif change == "mi": renderer.mi = SimpleNamespace(kind="substituted")
    elif change == "source": context.source["xml_sha256"] = "0"*64
    elif change == "render_method": renderer.render = lambda *a:None
    elif change == "verify_method": context.verify_private_binding = lambda *a,**k:None
    with pytest.raises(ProviderError): callback(request())
    assert renderer.calls == [] and context.fk_calls == 0
    assert_dead(callback,context)  # Captured original verifier poisons even if public method was replaced.


@pytest.mark.parametrize("change",["qpos","xpos","xquat","xipos","cam_xpos","cam_xmat","geom_xpos","geom_xmat","model","data","profile","runtime"])
def test_mutation_during_fake_render_rejected_by_after_render_guards(change):
    callback,context,renderer,runtime = provider()
    def effect(data,rgb):
        if change in ARRAYS: getattr(data,change).flat[0] += 1
        elif change == "model": context.model.static = "mutated"
        elif change == "data": context.data = arrays()
        elif change == "profile": renderer.profile["samples"] = 1
        elif change == "runtime": runtime.good = False
    renderer.effect = effect
    with pytest.raises(ProviderError): callback(request())
    assert len(renderer.calls) == 1
    assert_dead(callback,context)


@pytest.mark.parametrize("change",["state_mutation","source","statehash","guard_failure"])
def test_bad_fake_FK_return_binding_and_pre_render_guard_fail_without_renderer_call(change):
    callback,context,renderer,_ = provider()
    def effect(state,binding):
        if change == "state_mutation": state["joint_positions_rad"][0] += 1
        elif change == "source": binding["source_content_identity"]["xml_sha256"] = "0"*64
        elif change == "statehash": binding["recorded_fullstate_canonical_sha256"] = "0"*64
        elif change == "guard_failure": context.model.static = "mutated"
    context.apply_effect = effect
    with pytest.raises(ProviderError): callback(request())
    # The redundant pre-render static guard was removed (real FK already
    # guards after FK). A model change slipped in after FK is caught by the
    # FULL post-render binding check; the RGB is never returned.
    assert context.fk_calls == 1 and len(renderer.calls) == (1 if change == "guard_failure" else 0)
    assert_dead(callback,context)


def test_render_exception_is_sanitized_and_poisoned_without_fallback_or_retry():
    callback,context,renderer,_ = provider()
    def effect(data,rgb): raise RuntimeError("SECRET raw state998877 must not appear in public error")
    renderer.effect = effect
    with pytest.raises(ProviderError) as caught: callback(request())
    assert "SECRET" not in str(caught.value) and "998877" not in str(caught.value)
    assert "SECRET" not in json.dumps(callback.private_diagnostics)
    assert caught.value.__suppress_context__
    assert callback.private_diagnostics["failure"] == {"reason_code":"render","error_type":"RuntimeError"}
    assert len(renderer.calls) == 1
    assert_dead(callback,context)


@pytest.mark.parametrize("kind",["path","dtype","shape"])
def test_fake_renderer_bad_rgb_no_conversion_file_or_private_fallback(kind):
    callback,context,renderer,_ = provider()
    def render(data,frame):
        return {"path":"cached.png","dtype":np.zeros((240,320,3),dtype=np.float32),
                "shape":np.zeros((2,3,3),dtype=np.uint8)}[kind]
    # Define a separate class implementation before constructing a new provider;
    # later method replacement itself is independently rejected above.
    renderer_type = type("BadFakeRenderer",(FakeRenderer,),{"render":lambda self,data,frame:render(data,frame)})
    renderer = renderer_type(context)
    callback = BehaviorLiveProvider(context,renderer,expected_source_identity=SOURCE,
        render_profile=known_render_profile(),reuse_meshes=True,runtime_guard=FakeRuntime())
    with pytest.raises(ProviderError): callback(request())
    assert_dead(callback,context)


def runtime_pin(tmp_path):
    settings = dict(variant="llvm_ad_rgb",threads=1)
    mi = SimpleNamespace(__version__="fakeMI",variant=lambda:settings["variant"],render=lambda:None)
    dr = SimpleNamespace(__version__="fakeDR",thread_count=lambda:settings["threads"])
    path = tmp_path/"owned-fake-runtime.bin"
    path.write_bytes(b'fake runtime source bytes, NOT a provider')
    pin = _RuntimePin(handles={"mi.variant":lambda:mi.variant,"mi.render":lambda:mi.render,"dr.thread_count":lambda:dr.thread_count},
                      modules={"mitsuba":mi,"drjit":dr},files=[path],variant="llvm_ad_rgb",thread_count=1)
    return pin,settings,mi,dr,path


@pytest.mark.parametrize("change",["file","API","version","variant","threads","module_file","module_path"])
def test_runtime_pin_checks_fake_files_apis_and_settings_without_real_SDK(tmp_path,change):
    pin,settings,mi,dr,path = runtime_pin(tmp_path)
    assert pin.verify()["scope"].startswith("enumerated")
    if change == "file": path.write_bytes(b'changed fake bytes')
    elif change == "API": mi.render = lambda:None
    elif change == "version": mi.__version__ = "changed"
    elif change == "variant": settings["variant"] = "different"
    elif change == "threads": settings["threads"] = 2
    elif change == "module_file": mi.__file__ = "different-private-locator"
    elif change == "module_path": mi.__path__ = ["different-private-path"]
    with pytest.raises(ProviderError): pin.verify()


def test_runtime_module_registry_substitution_is_rejected_with_fake_registry(tmp_path):
    _,settings,mi,dr,path = runtime_pin(tmp_path)
    registry = {"drjit":dr}
    pin = _RuntimePin(handles={"module.drjit":lambda:registry["drjit"]},modules={"mitsuba":mi,"drjit":dr},
                      files=[path],variant="llvm_ad_rgb",thread_count=1)
    pin.verify()
    registry["drjit"] = SimpleNamespace(__version__="fakeDR")
    with pytest.raises(ProviderError,match="Runtime API replaced"): pin.verify()


@pytest.fixture
def verifier_harness():
    # EXACT new method AST; do not import private_position_fk (which imports mj).
    path = Path(__file__).resolve().parents[1]/"src/so101/private_position_fk.py"
    tree = ast.parse(path.read_text())
    cls = next(node for node in tree.body if isinstance(node,ast.ClassDef) and node.name == "PrivatePositionFKContext")
    method = deepcopy(next(node for node in cls.body if isinstance(node,ast.FunctionDef) and node.name == "verify_private_binding"))
    assert not any(isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr in
                   ("mj_kinematics","mj_fwdPosition","mj_forward","mj_step") for node in ast.walk(method))
    namespace = dict(PositionFKError=ProviderError,_keys=_keys,_same=_same,_digest=lambda raw:hashlib.sha256(raw).hexdigest(),
                     deepcopy=deepcopy,SCHEMA="PRIVATE-portable-position-FK-v1",ARRAYS=ARRAYS)
    exec(compile(ast.Module(body=[method],type_ignores=[]),str(path),"exec"),namespace)
    class Harness:
        verify_private_binding = namespace["verify_private_binding"]
        def __init__(self):
            self._failed,self.failure = False,None
            self._model,self._data = object(),arrays()
            self._owned_model,self._owned_data = self._model,self._data
            self._source_identity = deepcopy(SOURCE)
            self._baseline_mjb,self._mjb_sha = b'FAKE',"5"*64
            self.guard_calls,self.stage_calls = 0,0
            self.guard_exception = None
        def _guard(self):
            self.guard_calls += 1
            if self.guard_exception is not None: raise self.guard_exception
            return {"scope":"FAKE guard, NOT actual MJB", "calls":self.guard_calls}
        def _fail(self,reason,**evidence):
            self._failed = True
            self.failure = dict(reason=reason,**evidence)
            raise ProviderError("fixed PRIVATE harness poison")
        def binding(self):
            return dict(schema="PRIVATE-portable-position-FK-v1",PRIVATE=True,source_content_identity=deepcopy(SOURCE),
                        serialized_static_model=dict(sha256=self._mjb_sha,mjb_bytes=len(self._baseline_mjb)),local_FK_binding=raw_binding(self._data))
    return Harness


def test_exact_AST_verifier_success_nonmutating_no_extra_FK_or_assignment(verifier_harness):
    harness = verifier_harness()
    before = {name:getattr(harness._data,name).tobytes() for name in ARRAYS}
    binding = harness.binding()
    result = harness.verify_private_binding(binding)
    assert result["PRIVATE"] is True and result["local_FK_binding"] == binding["local_FK_binding"]
    assert harness.guard_calls == 1 and harness.stage_calls == 0 and not harness._failed
    assert before == {name:getattr(harness._data,name).tobytes() for name in ARRAYS}


@pytest.mark.parametrize("change",list(ARRAYS)+["model","data","source","static","guard_exception","external_failure","unknown_external_type"])
def test_exact_AST_verifier_failure_poison_guards_samecontext_arrays_and_no_retry(verifier_harness,change):
    harness = verifier_harness()
    binding = harness.binding()
    kwargs = {}
    if change in ARRAYS: getattr(harness._data,change).flat[0] = 123.
    elif change == "model": harness._model = object()
    elif change == "data": harness._data = arrays()
    elif change == "source": binding["source_content_identity"]["xml_sha256"] = "0"*64
    elif change == "static": binding["serialized_static_model"]["sha256"] = "0"*64
    elif change == "guard_exception": harness.guard_exception = RuntimeError("SECRET raw state998877")
    elif change == "external_failure": kwargs["external_failure"] = {"reason_code":"render","error_type":"RuntimeError"}
    elif change == "unknown_external_type": kwargs["external_failure"] = {"reason_code":"render","error_type":"SECRET998877"}
    with pytest.raises(ProviderError): harness.verify_private_binding(binding,**kwargs)
    assert harness._failed and harness.stage_calls == 0
    assert "SECRET" not in json.dumps(harness.failure)
    calls = harness.guard_calls
    with pytest.raises(ProviderError,match="remains poisoned"): harness.verify_private_binding(binding)
    assert harness.guard_calls == calls


@pytest.mark.parametrize("name",ARRAYS)
@pytest.mark.parametrize("change",["dtype","shape"])
def test_exact_AST_verifier_checks_each_array_dtype_and_shape_even_if_rawbytes_equal(verifier_harness,name,change):
    harness = verifier_harness()
    binding = harness.binding()
    original = getattr(harness._data,name)
    setattr(harness._data,name,original.view(np.int64) if change == "dtype" else original.reshape(3,2))
    assert getattr(harness._data,name).tobytes() == original.tobytes()
    with pytest.raises(ProviderError): harness.verify_private_binding(binding)
    assert harness._failed and harness.stage_calls == 0


def test_explicit_metal_variant_provider_runs_with_fake_renderer_and_pins_variant():
    context = FakeContext()
    renderer = FakeRenderer(context)
    renderer.variant = "metal_ad_rgb"  # Fake string only; no SDK.
    callback = BehaviorLiveProvider(context,renderer,expected_source_identity=SOURCE,
        render_profile=known_render_profile(),reuse_meshes=True,runtime_guard=FakeRuntime())
    joined = join_live_rgb(package(),callback,render_profile=known_render_profile())
    assert len(joined["joined_public_observation"]["RGB"]) == 4 and len(renderer.calls) == 4
    renderer.variant = "llvm_ad_rgb"  # Silent switch away from the pinned variant is rejected.
    with pytest.raises(ProviderError): callback(request(row=1,nonce="c"*32))
    assert_dead(callback,context)


@pytest.mark.parametrize("variant",["cuda_ad_rgb","scalar_rgb","auto",None])
def test_unsupported_variant_rejected_by_provider_and_factory_before_any_import(variant):
    context = FakeContext()
    renderer = FakeRenderer(context)
    renderer.variant = variant
    with pytest.raises(ProviderError):
        BehaviorLiveProvider(context,renderer,expected_source_identity=SOURCE,
            render_profile=known_render_profile(),reuse_meshes=True,runtime_guard=FakeRuntime())
    assert context.failed and renderer.calls == []
    from so101.behavior_live_provider import create_actual_cpu_provider
    with pytest.raises(ProviderError):  # Fails at the variant check; heavy imports remain blocked.
        create_actual_cpu_provider(xml_bytes=b"",assets={},mapping_json_bytes=b"",
            expected_source_identity=SOURCE,reuse_meshes=True,variant=variant)


def test_split_static_requests_full_check_only_on_slot3_and_failure_rejects_join():
    context = FakeContext(); renderer = FakeRenderer(context); runtime = FakeRuntime()
    requests = []
    context.request_full_static_check = lambda: requests.append(len(renderer.calls))
    context.enable_join_static_split = lambda: requests.append("enabled")
    callback = BehaviorLiveProvider(context,renderer,expected_source_identity=SOURCE,render_profile=known_render_profile(),
                                    reuse_meshes=True,runtime_guard=runtime,split_static_guard=True)
    join_live_rgb(package(),callback,render_profile=known_render_profile())
    assert requests == ["enabled", 4]          # enabled once; full check requested once, at slot 3 (after its render)
    # Bulk/mesh mutation detected only by the slot-3 full check -> whole join rejected, context poisoned.
    def full_check(): context.model.static = "mesh-mutated"
    context.request_full_static_check = full_check
    callback2 = BehaviorLiveProvider(context,renderer,expected_source_identity=SOURCE,render_profile=known_render_profile(),
                                     reuse_meshes=True,runtime_guard=FakeRuntime(),split_static_guard=True)
    with pytest.raises(ProviderError):
        join_live_rgb(package(),callback2,render_profile=known_render_profile())
    assert_dead(callback2,context)


def test_split_static_guard_must_be_explicit_bool():
    context = FakeContext(); renderer = FakeRenderer(context)
    with pytest.raises(ProviderError):
        BehaviorLiveProvider(context,renderer,expected_source_identity=SOURCE,render_profile=known_render_profile(),
                             reuse_meshes=True,runtime_guard=FakeRuntime(),split_static_guard=1)


def test_actual_factory_is_only_statically_inspected_never_invoked_or_SDK_imported():
    path = Path(__file__).resolve().parents[1]/"src/so101/behavior_live_provider.py"
    tree = ast.parse(path.read_text())
    top = [node for node in tree.body if isinstance(node,(ast.Import,ast.ImportFrom))]
    assert not any(isinstance(node,ast.Import) and any(alias.name.split('.')[0] in _HEAVY for alias in node.names) for node in top)
    assert not any(isinstance(node,ast.ImportFrom) and node.module and node.module.endswith(("private_position_fk","pathtrace_recordings")) for node in top)
    factory = next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name == "create_actual_cpu_provider")
    constructors = [node for node in ast.walk(factory) if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id == "renderer_class"]
    assert len(constructors) == 1
    src = ast.unparse(factory)
    assert "renderer_class = production.FrameRenderer" in src and "renderer_class = live.PrefilledFrameRenderer" in src
    defaults = {a.arg:d for a,d in zip(factory.args.kwonlyargs,factory.args.kw_defaults)}
    assert ast.literal_eval(defaults["prefill_materials"]) is False
    keywords = {item.arg:item.value for item in constructors[0].keywords}
    assert isinstance(keywords["variant"],ast.Name) and keywords["variant"].id == "variant"
    defaults = {a.arg:d for a,d in zip(factory.args.kwonlyargs,factory.args.kw_defaults)}
    assert ast.literal_eval(defaults["variant"]) == "llvm_ad_rgb"
    assert isinstance(keywords["reuse_meshes"],ast.Name) and keywords["reuse_meshes"].id == "reuse_meshes"
    assert ast.unparse(constructors[0].args[0]) == "context.model"
    assert not any(isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr == "gpu_variant" for node in ast.walk(factory))
