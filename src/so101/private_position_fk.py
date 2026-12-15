"""PRIVATE position-only portable-state bridge, not an actor/sensor/provider.

Minimal named qpos mapping derives from apply_portable_state at01d94aeaf69e0fe55065
cd7f4496e41fe354c7a3, without its R3/projection/provider imports. Compile exact
self-contained XML/STL VFS bytes, assign complete qpos, call ONLY public
mj_kinematics + mj_fwdPosition. Full portable state is structurally checked but
qvel, forces, arm-relative poses, time, calibration, rendering, native replay and
physical correctness are NOT certified/applied by this position-only adapter.

Full in-memory MJB bytes guard serialized model static state within THIS context;
not canonical/cross-host identity nor all unserialized/runtime/provider state.
Installed-file/API provenance is not proof of native kernel memory. Local object
'is' checks detect replaced API handles; no object addresses are serialized.
No automatic guard repair/retry/normalization. A guard/stage failure poisons the
context and preserves private hash evidence. Model/data are PRIVATE and mutable,
not a security sandbox. No renderer, native World, torch/model/GPU or labels.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time
import types
import warnings
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from so101.behavior_live_input import _integer, _keys, _same, _sha, _state, _text


SCHEMA = "PRIVATE-portable-position-FK-v1"
ARRAYS = ("qpos", "xpos", "xquat", "xipos", "cam_xpos", "cam_xmat", "geom_xpos", "geom_xmat")
NON_FK_STAGES = ("mj_forward", "mj_forwardSkip", "mj_step", "mj_step1", "mj_step2",
                 "mj_fwdVelocity", "mj_fwdActuation", "mj_fwdAcceleration", "mj_fwdConstraint")
_FUNCTIONS = ("mj_kinematics", "mj_fwdPosition", "mj_sizeModel", "mj_saveModel")
_MAPPING_KEYS = frozenset(("body_names", "body_ids", "joint_names", "link_names", "qpos_offsets", "static_body_id"))


class PositionFKError(ValueError):
    """Rejected source/state or preserved private guard failure."""


def _digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _bytes(value, name):
    if type(value) is not bytes or not value:
        raise PositionFKError(f"{name}: exact nonempty bytes required")


def _asset_name(name):
    if (type(name) is not str or not name or name in (".", "..")
            or any(c in name for c in ("/", "\\", ":", "\x00"))):
        raise PositionFKError("Literal unambiguous asset basename required; no paths/alias stripping")


def source_identity(xml_bytes, assets, mapping_json_bytes):
    """Hash exact PROVIDED content; callers must authenticate their own references."""
    _bytes(xml_bytes, "XML")
    _bytes(mapping_json_bytes, "mapping JSON")
    if type(assets) is not dict:
        raise PositionFKError("Explicit exact-name VFS assets dictionary required")
    seen = set()
    for name, raw in assets.items():
        _asset_name(name)
        if name.casefold() in seen:
            raise PositionFKError("Duplicate/ambiguous asset names")
        seen.add(name.casefold())
        _bytes(raw, "asset")
    return dict(xml_sha256=_digest(xml_bytes), mapping_bytes_sha256=_digest(mapping_json_bytes),
                asset_name_bytes_sha256={name:_digest(raw) for name,raw in sorted(assets.items())})


def _mapping(raw):
    def unique(pairs):
        result = {}
        for key,value in pairs:
            if key in result: raise PositionFKError("Duplicate mapping JSON key")
            result[key] = value
        return result
    try:
        mapping = json.loads(raw, object_pairs_hook=unique,
                             parse_constant=lambda value: (_ for _ in ()).throw(PositionFKError("Nonfinite mapping JSON")))
    except (ValueError, UnicodeError) as error:
        raise PositionFKError(f"Invalid exact mapping JSON: {error}") from error
    _keys(mapping, _MAPPING_KEYS, "position mapping")
    for key,count in (("joint_names",6),("link_names",6),("body_names",None)):
        names = mapping[key]
        if type(names) is not list or not names or (count is not None and len(names) != count):
            raise PositionFKError("Complete six joint/link and free-body mapping required")
        for name in names: _text(name, key)
        if len(set(names)) != len(names): raise PositionFKError("Duplicate mapping names")
    count = len(mapping["body_names"])
    for key,minimum in (("body_ids",1),("qpos_offsets",6)):
        if type(mapping[key]) is not list or len(mapping[key]) != count:
            raise PositionFKError("Complete body ID/offset population required")
        for value in mapping[key]: _integer(value,key,minimum)
        if len(set(mapping[key])) != count: raise PositionFKError("Duplicate source IDs/offsets")
    if type(mapping["static_body_id"]) is not int or mapping["static_body_id"] != 0:
        raise PositionFKError("Explicit source static body ID0 required")
    return mapping


def _xml(xml_bytes, assets):
    if b"<!DOCTYPE" in xml_bytes.upper() or b"<!ENTITY" in xml_bytes.upper():
        raise PositionFKError("Self-contained XML only; no DTD/entities")
    try:
        text = xml_bytes.decode("utf-8")
        root = ET.fromstring(text)
    except (ValueError, UnicodeError, ET.ParseError) as error:
        raise PositionFKError(f"Invalid XML: {error}") from error
    if root.tag != "mujoco": raise PositionFKError("Exact self-contained MJCF required")
    files = []
    for node in root.iter():
        if node.tag in ("include", "extension", "plugin", "attach"):
            raise PositionFKError("Includes/plugins/attachments unsupported; no unpinned resources")
        if "file" in node.attrib:
            name = node.attrib["file"]
            _asset_name(name)
            if node.tag != "mesh" or not name.endswith(".stl"):
                raise PositionFKError("Narrow VFS scope supports literal STL mesh files only")
            files.append(name)
    if len(files) != len(set(files)):
        raise PositionFKError("Duplicate XML asset file declarations unsupported")
    if set(files) != set(assets):
        raise PositionFKError("ALL and ONLY referenced exact VFS asset names/bytes required; no disk fallback")
    # Never rewrite XML, compiler meshdir, file attributes or mesh representation.
    return text


def _layout(model, mapping):
    if model.njnt < 6 or [model.joint(i).name for i in range(6)] != mapping["joint_names"]:
        raise PositionFKError("Local six joint-name mapping mismatch")
    covered = set()
    for i,name in enumerate(mapping["link_names"]):
        # Decode actual public enum values explicitly: pybind enum.__eq__ is
        # asymmetric with NumPy scalars when Python tuple membership calls it.
        if (int(model.jnt_type[i]) not in (int(mj.mjtJoint.mjJNT_HINGE),int(mj.mjtJoint.mjJNT_SLIDE))
                or int(model.jnt_qposadr[i]) != i or model.body(int(model.jnt_bodyid[i])).name != name):
            raise PositionFKError("Local scalar-joint/link/qpos mapping mismatch")
        covered.add(i)
    free = {model.body(int(model.jnt_bodyid[i])).name for i in range(model.njnt)
            if int(model.jnt_type[i]) == int(mj.mjtJoint.mjJNT_FREE)}
    if free != set(mapping["body_names"]) or model.njnt != 6+len(free):
        raise PositionFKError("Complete actual free-body/joint population required; no hidden missing bodies")
    result = []
    for name,address in zip(mapping["body_names"],mapping["qpos_offsets"],strict=True):
        body = model.body(name).id
        joint = int(model.body_jntadr[body])
        indices = set(range(address,address+7))
        if (joint < 0 or int(model.body_jntnum[body]) != 1 or int(model.jnt_type[joint]) != int(mj.mjtJoint.mjJNT_FREE)
                or int(model.jnt_qposadr[joint]) != address or address+7 > model.nq or covered & indices):
            raise PositionFKError("Local named free-joint/qpos offset mismatch")
        covered.update(indices)
        result.append((name,address))
    if covered != set(range(model.nq)):
        raise PositionFKError("Complete qpos coverage required")
    # Native mapping.body_ids are opaque source IDs, NOT local MuJoCo body IDs.
    return tuple(result)


def _runtime():
    refs = {name:getattr(mj,name) for name in _FUNCTIONS}
    for name,api in refs.items():
        if not isinstance(api,types.BuiltinFunctionType) or api is not getattr(mj._functions,name):
            raise PositionFKError("Unverified/replaced installed public MuJoCo function API")
    if (mj.MjModel is not mj._structs.MjModel or mj.MjData is not mj._structs.MjData
            or not isinstance(mj.MjModel.from_xml_string,types.BuiltinFunctionType)):
        raise PositionFKError("Unverified/replaced installed compile/data API")
    refs.update(MjModel=mj.MjModel,MjData=mj.MjData,from_xml_string=mj.MjModel.from_xml_string,
                functions_module=mj._functions,structs_module=mj._structs)
    root = Path(mj.__file__).resolve().parent
    core = {p.resolve() for p in root.glob("libmujoco*") if p.is_file()}
    if len(core) != 1: raise PositionFKError("One actual installed MuJoCo core file required; no guessed identity")
    paths = dict(bridge_source=Path(__file__).resolve(),package_source=Path(mj.__file__).resolve(),
                 functions_binding=Path(mj._functions.__file__).resolve(),structs_binding=Path(mj._structs.__file__).resolve(),
                 core_file=next(iter(core)))
    files = {key:dict(path=str(path),sha256=_digest(path.read_bytes())) for key,path in paths.items()}
    docs = {name:dict(module=getattr(api,"__module__",None),name=getattr(api,"__name__",None),
                     type=type(api).__name__,docstring=getattr(api,"__doc__",None))
            for name,api in refs.items() if not name.endswith("_module")}
    return refs,dict(mujoco_version=mj.__version__,installed_files=files,public_APIs=docs,
                     scope="scoped installed file/API provenance, NOT kernel-memory or complete provider identity")


class PrivatePositionFKContext:
    """Own PRIVATE local model/data; no actor features, RGB or geometric labels."""
    @classmethod
    def from_source(cls, *, xml_bytes, assets, mapping_json_bytes, expected_source_identity):
        actual = source_identity(xml_bytes,assets,mapping_json_bytes)
        _same(actual,expected_source_identity,"exact XML/ALL asset name-bytes/mapping-byte identity")
        mapping = _mapping(mapping_json_bytes)
        xml = _xml(xml_bytes,assets)
        refs,runtime = _runtime()
        model = refs["from_xml_string"](xml,assets=dict(assets))
        layout = _layout(model,mapping)
        self = cls.__new__(cls)
        self._model,self._data = model,refs["MjData"](model)
        self._owned_model,self._owned_data = self._model,self._data
        self._layout,self._mapping = layout,deepcopy(mapping)
        self._api,self._runtime_identity,self._source_identity = refs,runtime,deepcopy(actual)
        self._failed,self._failure = False,None
        self._file_stat_cache,self._full_rehash_pending,self._last_op_verified_guard = {},True,False
        self._split_static,self._full_static_pending,self._nonbulk_baseline = False,False,None
        self._baseline_mjb,self._initial_mjb_cost = self._serialize_model()
        self._mjb_sha = self._initial_mjb_cost["sha256"]
        self._counts = {name:0 for name in _FUNCTIONS[:2]}
        return self

    @property
    def model(self):
        """PRIVATE mutable local model, never a public actor payload."""
        return self._model

    @property
    def data(self):
        """PRIVATE local FK operands. qvel/time/forces are not recorded state."""
        return self._data

    @property
    def source_binding(self):
        return deepcopy(self._source_identity)

    @property
    def failure_evidence(self):
        return deepcopy(self._failure)

    @property
    def static_binding(self):
        return dict(mjb_bytes=len(self._baseline_mjb),sha256=self._mjb_sha,
                    initial_guard_cost=deepcopy(self._initial_mjb_cost),
                    scope="FULL same-context serialized static MJB only; not canonical/cross-host/provider identity")

    def _fail(self,reason,**evidence):
        self._failed = True
        self._failure = dict(reason=reason,**evidence)
        raise PositionFKError(f"PRIVATE FK context poisoned: {reason}; evidence retained")

    def _serialize_model(self):
        start = time.perf_counter()
        size = self._api["mj_sizeModel"](self._model)
        buffer = np.empty(size,dtype=np.uint8)
        self._api["mj_saveModel"](self._model,filename=None,buffer=buffer)
        raw = buffer.tobytes()
        serialized = time.perf_counter()
        sha = _digest(raw)
        end = time.perf_counter()
        return raw,dict(mjb_bytes=size,sha256=sha,serialization_copy_s=serialized-start,hash_s=end-serialized)

    def _guard(self):
        if self._failed: raise PositionFKError("PRIVATE context remains poisoned; no retry/repair")
        expected = self._api
        for name in _FUNCTIONS+("MjModel","MjData"):
            if getattr(mj,name) is not expected[name]: self._fail("public API replaced",API=name)
        if (mj.MjModel.from_xml_string is not expected["from_xml_string"]
                or mj._functions is not expected["functions_module"] or mj._structs is not expected["structs_module"]):
            self._fail("compile/binding API replaced")
        for name in _FUNCTIONS:
            if getattr(mj._functions,name) is not expected[name]: self._fail("underlying binding API replaced",API=name)
        if mj.__version__ != self._runtime_identity["mujoco_version"]: self._fail("installed version changed")
        file_start = time.perf_counter()
        full_rehash = self._full_rehash_pending
        for name,info in self._runtime_identity["installed_files"].items():
            path = Path(info["path"])
            try:
                stat = path.stat()
                key = (stat.st_ino,stat.st_size,stat.st_mtime_ns)
                # Unchanged (inode,size,mtime_ns) since a full rehash skips
                # rehashing; a full rehash is forced at every join boundary.
                if full_rehash or self._file_stat_cache.get(name) != key:
                    sha = _digest(path.read_bytes())
                    if sha != info["sha256"]: self._fail("installed identity file changed",file=name,expected=info["sha256"],actual=sha)
                    self._file_stat_cache[name] = key
            except OSError as error: self._fail("installed identity file unreadable",file=name,error=str(error))
        self._full_rehash_pending = False
        file_cost = time.perf_counter()-file_start
        if self._split_static and not self._full_static_pending:
            # Per-guard check of every NON-bulk model field (all scalar/struct fields
            # and every array except mesh/BVH/flex/skin/texture/hfield bulk blocks).
            start = time.perf_counter()
            digest = self._nonbulk_digest()
            if digest != self._nonbulk_baseline:
                self._fail("non-bulk static model fields changed", expected=self._nonbulk_baseline, actual=digest)
            cost = dict(nonbulk_sha256=digest, nonbulk_hash_s=time.perf_counter()-start, full_static=False)
        else:
            raw,cost = self._serialize_model()
            if raw != self._baseline_mjb:
                self._fail("serialized static model changed",expected=self._mjb_sha,actual=cost["sha256"],mjb_bytes=cost["mjb_bytes"])
            cost["full_static"] = True
            self._full_static_pending = False
        cost["installed_file_rehash_s"] = file_cost
        return cost

    _BULK_PREFIXES = ("mesh_", "bvh_", "oct_", "flex", "skin_", "tex_", "hfield_")

    def _nonbulk_digest(self):
        h = hashlib.sha256(); model = self._model
        for name in sorted(dir(model)):
            if name.startswith("_") or name.startswith(self._BULK_PREFIXES):
                continue
            value = getattr(model, name, None)
            if isinstance(value, np.ndarray):
                h.update(name.encode()); h.update(str((value.dtype, value.shape)).encode())
                h.update(np.ascontiguousarray(value).tobytes())
        for struct in ("opt", "stat"):
            obj = getattr(model, struct)
            for name in sorted(dir(obj)):
                if name.startswith("_"): continue
                value = getattr(obj, name)
                if isinstance(value, (int, float, np.ndarray)):
                    h.update(f"{struct}.{name}".encode()); h.update(np.asarray(value).tobytes())
        for group in ("global_", "quality", "headlight", "map", "scale", "rgba"):
            obj = getattr(model.vis, group)
            for name in sorted(dir(obj)):
                if name.startswith("_"): continue
                value = getattr(obj, name)
                if isinstance(value, (int, float, np.ndarray)):
                    h.update(f"vis.{group}.{name}".encode()); h.update(np.asarray(value).tobytes())
        return h.hexdigest()

    def enable_join_static_split(self):
        """Opt-in: per guard check only non-bulk fields; the FULL serialized-model
        comparison runs only when request_full_static_check() is pending (callers must
        request it at a join boundary so it gates that join's output)."""
        if self._failed: raise PositionFKError("PRIVATE context remains poisoned; no retry/repair")
        self._nonbulk_baseline = self._nonbulk_digest()
        self._split_static = True

    def request_full_static_check(self):
        """Force the next guard to compare the FULL serialized model (join boundary)."""
        self._full_static_pending = True

    def verify_private_binding(self,binding,*,external_failure=None):
        """Nonmutating same-context external-use check; NO FK/assignment/recovery.

        Guards and all eight raw-array bindings must still match. An allowlisted
        external failure permanently poisons even an otherwise unchanged context.
        Evidence remains PRIVATE; no raw request/state/exception text is exposed.
        """
        if self._failed: raise PositionFKError("PRIVATE context remains poisoned; no retry/repair")
        try:
            if self._model is not self._owned_model or self._data is not self._owned_data:
                self._fail("owned private model/data identity replaced")
            guard = self._guard()  # Preserve FULL MJB/API/file guard, including e924 failure behavior.
            if external_failure is not None:
                _keys(external_failure,frozenset(("reason_code","error_type")),"private external failure")
                if (external_failure["reason_code"] not in ("constructor","runtime","render","binding","protocol")
                        or external_failure["error_type"] not in ("Exception","RuntimeError","ValueError","TypeError",
                            "OSError","ImportError","MemoryError","AssertionError","ProviderError","PositionFKError")):
                    raise PositionFKError("Unsupported private external failure code/type")
                self._fail("external provider failure",reason_code=external_failure["reason_code"],
                           error_type=external_failure["error_type"])
            if type(binding) is not dict or binding.get("schema") != SCHEMA or binding.get("PRIVATE") is not True:
                raise PositionFKError("Exact PRIVATE binding required")
            _same(binding["source_content_identity"],self._source_identity,"private source identity")
            static = binding["serialized_static_model"]
            if static["sha256"] != self._mjb_sha or static["mjb_bytes"] != len(self._baseline_mjb):
                raise PositionFKError("Private serialized static identity mismatch")
            actual = {name:dict(dtype=str(getattr(self._data,name).dtype),shape=list(getattr(self._data,name).shape),
                        sha256=_digest(getattr(self._data,name).tobytes())) for name in ARRAYS}
            _same(actual,binding["local_FK_binding"],"same-context exact eight-array binding")
            self._last_op_verified_guard = True
            return dict(PRIVATE=True,source_content_identity=deepcopy(self._source_identity),
                        local_FK_binding=actual,serialized_static_sha256=self._mjb_sha,static_guard_cost=guard,
                        scope="same-context current binding only; no FK, cross-host canonical or provider proof")
        except Exception as error:
            if not self._failed:
                allowed = ("RuntimeError","ValueError","TypeError","OSError","ImportError","MemoryError","AssertionError","PositionFKError")
                kind = type(error).__name__ if type(error).__name__ in allowed else "Exception"
                self._fail("private binding verification failure",error_type=kind)
            raise

    def request_full_rehash(self):
        """Force the next guard to rehash every installed file (join boundary)."""
        self._full_rehash_pending = True

    def apply_portable_state(self,state,*,expected_source_identity,expected_state_sha256,skip_preapply_guard=False):
        """Assign complete qpos only; actual own local FK, no foreign operands.

        skip_preapply_guard is honoured ONLY when the last operation on
        this context was a successful verify_private_binding guard; otherwise the
        full pre-apply guard runs. The post-FK guard always runs.
        """
        if self._failed: raise PositionFKError("PRIVATE context remains poisoned; no retry/repair")
        skip = bool(skip_preapply_guard) and self._last_op_verified_guard
        self._last_op_verified_guard = False
        _same(self._source_identity,expected_source_identity,"context source identity")
        _state(state)  # Shape/finite only, including quaternion shape. No unit-norm gate/repair.
        if _sha(state) != expected_state_sha256: raise PositionFKError("Recorded fullstate content identity mismatch")
        if len(state["body_poses_xyz_wxyz"]) != len(self._layout): raise PositionFKError("Complete source body population required")
        staged = np.empty(self._model.nq,dtype=self._data.qpos.dtype)
        staged[:6] = state["joint_positions_rad"]
        for (_,address),pose in zip(self._layout,state["body_poses_xyz_wxyz"],strict=True):
            staged[address:address+7] = pose
        # All values/mapping/coverage/source checked BEFORE touching actual data.
        # Serialization/API failures before assignment must poison the context
        # just like guard failures after the position stages.
        try:
            before_cost = None if skip else self._guard()
        except Exception as error:
            if not self._failed:
                self._fail("pre-apply guard failure",error_type=type(error).__name__,error=str(error),
                           expected_static_mjb_sha256=self._mjb_sha)
            raise
        assigned = staged.tobytes()
        self._data.qpos[:] = staged
        start = time.perf_counter()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error",RuntimeWarning)
                self._api["mj_kinematics"](self._model,self._data)
                self._counts["mj_kinematics"] += 1
                self._api["mj_fwdPosition"](self._model,self._data)
                self._counts["mj_fwdPosition"] += 1
            stage_s = time.perf_counter()-start
            if self._data.qpos.tobytes() != assigned: self._fail("FK changed exact assigned qpos bits")
            after_cost = self._guard()
        except Exception as error:
            if not self._failed: self._fail("position-stage/guard failure",error_type=type(error).__name__,error=str(error))
            raise
        binding = {name:dict(dtype=str(getattr(self._data,name).dtype),shape=list(getattr(self._data,name).shape),
                    sha256=_digest(getattr(self._data,name).tobytes())) for name in ARRAYS}
        return dict(schema=SCHEMA,PRIVATE=True,source_content_identity=deepcopy(self._source_identity),
            recorded_fullstate_canonical_sha256=expected_state_sha256,local_FK_binding=binding,
            serialized_static_model=self.static_binding,installed_API_file_provenance=deepcopy(self._runtime_identity),
            public_position_stage_counts=deepcopy(self._counts),cost=dict(before_static_guard=before_cost,
                position_stages_s=stage_s,after_static_guard=after_cost),
            scope="POSITION ONLY: fullstate qvel/time/forces/arm-relative poses/calibration/rendering/native replay NOT applied/certified",
            source_authenticated=False,velocity_or_forces_certified=False,arm_relative_pose_parity_certified=False,
            calibration_certified=False,rendering_verified=False,native_replay_verified=False,admitted=False)
