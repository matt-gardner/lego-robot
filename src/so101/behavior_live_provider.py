"""SOURCE/MOCK-ONLY-qualified wiring for an actual CPU render callback provider.

The optional-heavy real factory is DEFERRED and was NOT invoked by this patch's
qualification. Mock callback/FK/renderer tests are not proof of actual rendering,
freshness, runtime correctness, source honesty, calibration, model use or speed.
No targets, private state or provenance fields are added to the RGB response.
No cache/files/image fallback, GPU selection, normalization or actor encoder.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
from pathlib import Path

from so101.behavior_live_input import _integer, _keys, _same, _sha, _state
from so101.behavior_live_rgb import IDENTITY_KEYS, _rgb_array, known_render_profile


SCHEMA = "PRIVATE-behavior-live-CPU-provider-v1"
# Explicit caller choice only; never auto-selected, no fallback between them.
ALLOWED_VARIANTS = ("llvm_ad_rgb","metal_ad_rgb")
_ALLOWED_ERRORS = frozenset(("RuntimeError","ValueError","TypeError","OSError","ImportError",
                            "MemoryError","AssertionError","ProviderError","PositionFKError"))
_LIVE_RENDERER_SHA256 = "5d5637138a8640a16662ee4d0b07d61de7be5dff888e71c769bf6cb67650744c"
_SOURCE_HASHES = {
    "pathtrace_recordings.py":"e21b5da17e249fd3dd55b223fecbe257f48b22d39b3a605a18ac44ca1f6f6af8",
    "pathtrace_pile.py":"94827a57b9293a587bd9663e0b1b4bb84caa1e6d8dae171ac4d442d4486a8d48",
    "behavior_live_rgb.py":"79461c63623bdfc41a20dbb15b3202b2a75faad30947e7634d405ad717122e41",
    "renderer_profiles/pile_pathtrace_v1.json":"0ec54982c6b94be11281a283018bac9394e27fc7ad070aefb263cd4d0f0fcc79",
}


class ProviderError(ValueError):
    """Fixed public failure; raw state/request/backend exception text is private."""


def _error_type(error):
    name = type(error).__name__
    return name if name in _ALLOWED_ERRORS else "Exception"


def _callable_key(value):
    # Python bound methods are newly wrapped on attribute access. These local
    # object references detect replacement; no addresses are serialized.
    return getattr(value,"__self__",None),getattr(value,"__func__",value)


def _same_callable(value,key):
    actual = _callable_key(value)
    return actual[0] is key[0] and actual[1] is key[1]


def _hex(value,size):
    return type(value) is str and len(value) == size and all(c in "0123456789abcdef" for c in value)


class _RuntimePin:
    """Scoped file/API/current-state guard, NOT native heap or complete provider proof.

    Actual instances are created only inside the deferred factory. Tests may use
    fake module getters and owned temporary files; they certify no installed SDK.
    """
    def __init__(self,*,handles,modules,files,variant,thread_count):
        self._getters = dict(handles)
        self._handles = {name:getter() for name,getter in handles.items()}
        self._modules = {name:dict(module=module,version=getattr(module,"__version__",None),
                            file=getattr(module,"__file__",None),path=tuple(getattr(module,"__path__",()) or ()))
                         for name,module in modules.items()}
        self._files = {str(Path(path).resolve()):hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in files}
        if not self._files: raise ProviderError("Runtime file coverage required")
        self._variant,self._threads = variant,thread_count
        self._check_state()

    def _check_state(self):
        if self._modules["mitsuba"]["module"].variant() != self._variant:
            raise ProviderError("CPU runtime variant mismatch")
        threads = self._modules["drjit"]["module"].thread_count()
        if type(threads) is not int or threads != self._threads:
            raise ProviderError("CPU runtime thread setting mismatch")

    def verify(self,*,rehash_files=True):
        """Full check; rehash_files=False keeps API/module/state checks only (cheap)."""
        for name,getter in self._getters.items():
            if getter() is not self._handles[name]: raise ProviderError("Runtime API replaced")
        for record in self._modules.values():
            module = record["module"]
            if (getattr(module,"__version__",None) != record["version"] or getattr(module,"__file__",None) != record["file"]
                    or tuple(getattr(module,"__path__",()) or ()) != record["path"]):
                raise ProviderError("Runtime module version/locator changed")
        self._check_state()
        if not rehash_files:
            return None
        for path,sha in self._files.items():
            if hashlib.sha256(Path(path).read_bytes()).hexdigest() != sha:
                raise ProviderError("Runtime source/binary file changed")
        return dict(PRIVATE=True,files=deepcopy(self._files),API_names=sorted(self._handles),
                    variant=self._variant,threads=self._threads,
                    scope="enumerated installed package/source file + selected API/current settings only; not kernel/scene heap/system dependencies or provider honesty")


def _package_files(module):
    root = Path(module.__file__).resolve().parent
    result = []
    for path in root.rglob("*"):
        if path.is_file() and (path.name.endswith((".py",".so",".dylib",".dll")) or ".so." in path.name):
            actual = path.resolve()
            if not actual.is_relative_to(root): raise ProviderError("Unsupported external runtime file alias")
            result.append(actual)
    if not result: raise ProviderError("Runtime package source/binary files unavailable")
    return result


class BehaviorLiveProvider:
    """Serial four-slot callback; production factory below owns the real context.

    Dependency injection supports MOCKED tests. Passing fakes is not an actual
    renderer/provider qualification. Do not share across concurrent/interleaved
    joins. Context/data/profile/callables and protected runtime observables are
    checked; legitimate renderer scene/mesh caches may evolve, not RGB caching.
    """
    def __init__(self,context,renderer,*,expected_source_identity,render_profile,reuse_meshes,runtime_guard,
                 split_static_guard=False):
        self._split_static = split_static_guard
        self._context,self._renderer = context,renderer
        self._failed,self._failure = False,None
        self._diagnostics,self._seen_nonces = [],set()
        self._next_slot,self._nonce,self._first_row = 0,None,None
        self._fk_attempts,self._render_attempts,self._completed = 0,0,0
        try:
            self._context_verifier = context.verify_private_binding
            if type(reuse_meshes) is not bool: raise ProviderError("Explicit reuse_meshes bool required")
            if renderer.variant not in ALLOWED_VARIANTS: raise ProviderError("Unsupported renderer variant")
            self._variant = renderer.variant
            _same(render_profile,known_render_profile(),"complete unchanged known PROFILE")
            _same(context.source_binding,expected_source_identity,"private source identity")
            self._source,self._profile = deepcopy(expected_source_identity),deepcopy(render_profile)
            self._owned_context,self._owned_renderer = context,renderer
            self._model,self._data = context.model,context.data
            self._profile_object = renderer.profile
            self._renderer_runtime = getattr(renderer,"mi",None)
            self._reuse,self._runtime = reuse_meshes,runtime_guard
            self._methods = {(kind,name):_callable_key(getattr(obj,name)) for kind,obj,names in (
                ("context",context,("apply_portable_state","verify_private_binding","request_full_rehash")),
                ("renderer",renderer,("render",)),("runtime",runtime_guard,("verify",))) for name in names}
            # Pin every renderer-class callable as well as an instance render override.
            self._renderer_class = type(renderer)
            self._class_calls = {(owner,name):value for owner in type(renderer).__mro__ for name,value in vars(owner).items()
                                 if callable(value) or isinstance(value,(staticmethod,classmethod))}
            self._runtime_binding = self._check_owned()
            if type(split_static_guard) is not bool: raise ProviderError("Explicit split_static_guard bool required")
            if split_static_guard:
                # Per guard: non-bulk model fields only. FULL serialized model is
                # compared at slot 3 (join boundary), gating the whole join's output.
                self._static_requester = context.request_full_static_check
                context.enable_join_static_split()
        except Exception as error:
            self._poison("constructor",error,None)

    @property
    def private_diagnostics(self):
        return dict(schema=SCHEMA,PRIVATE=True,fk_attempts=self._fk_attempts,render_attempts=self._render_attempts,
                    completed_callbacks=self._completed,records=deepcopy(self._diagnostics),failure=deepcopy(self._failure),
                    source_identity=deepcopy(getattr(self,"_source",None)),
                    runtime_binding=deepcopy(getattr(self,"_runtime_binding",None)),
                    FK_runtime_file_locators=deepcopy(getattr(self,"_fk_runtime_files",None)),
                    actual_rendering_verified=False,actual_freshness_verified=False,model_boundary_probed=False,
                    calibration_verified=False,source_honesty_verified=False,admitted=False,
                    scope="SOURCE/MOCK-only qualification; no real factory/FK/renderer execution implied")

    def _poison(self,phase,error,binding):
        if not self._failed:
            self._failed = True
            self._failure = dict(reason_code=phase,error_type=_error_type(error))
            try:
                self._context_verifier(binding,external_failure=self._failure)
            except Exception:
                pass  # Context must remain poisoned; never recover/retry or expose backend text.
        raise ProviderError("CPU provider permanently unusable; private failure recorded") from None

    def _check_owned(self,full=True):
        if self._context is not self._owned_context or self._renderer is not self._owned_renderer:
            raise ProviderError("Provider object substitution")
        if self._context.model is not self._model or self._context.data is not self._data or self._renderer.model is not self._model:
            raise ProviderError("Owned model/data substitution")
        _same(self._context.source_binding,self._source,"unchanged private source")
        if (self._renderer.profile is not self._profile_object or getattr(self._renderer,"mi",None) is not self._renderer_runtime
                or self._renderer.variant != self._variant
                or type(self._renderer.reuse_meshes) is not bool or self._renderer.reuse_meshes != self._reuse):
            raise ProviderError("Renderer profile/configuration substituted")
        _same(self._renderer.profile,self._profile,"unchanged renderer PROFILE")
        if type(self._renderer) is not self._renderer_class: raise ProviderError("Renderer class replaced")
        for (owner,name),value in self._class_calls.items():
            if vars(owner).get(name) is not value: raise ProviderError("Renderer implementation replaced")
        for (kind,name),key in self._methods.items():
            obj = {"context":self._context,"renderer":self._renderer,"runtime":self._runtime}[kind]
            if not _same_callable(getattr(obj,name),key): raise ProviderError("Provider callable replaced")
        return self._runtime.verify() if full else self._runtime.verify(rehash_files=False)

    def _request(self,request):
        _keys(request,frozenset(("state","identity")),"exact callback request")
        _state(request["state"])
        identity = request["identity"]
        _keys(identity,IDENTITY_KEYS,"exact callback identity")
        if not _hex(identity["join_nonce"],32) or not _hex(identity["state_canonical_sha256"],64):
            raise ProviderError("Invalid callback content identity")
        _integer(identity["source_row"],"global source row",1)
        _integer(identity["slot"],"slot")
        if identity["profile_sha256"] != _sha(self._profile) or identity["state_canonical_sha256"] != _sha(request["state"]):
            raise ProviderError("Wrong callback state/PROFILE")
        slot = identity["slot"]
        if slot == 0:
            if self._next_slot != 0 or identity["join_nonce"] in self._seen_nonces:
                raise ProviderError("Replayed/interleaved join identity")
        elif slot != self._next_slot or identity["join_nonce"] != self._nonce or identity["source_row"] != self._first_row+slot:
            raise ProviderError("Wrong callback order/global row")
        if slot not in range(4): raise ProviderError("Exactly four history slots required")
        return deepcopy(identity)

    def __call__(self,request):
        if self._failed: raise ProviderError("CPU provider remains permanently unusable") from None
        binding,phase = None,"protocol"
        try:
            identity = self._request(request)
            original = _sha(request)
            phase = "runtime"
            # Pre-use checks are LIGHT (no installed-file rehash). Every RGB is still
            # gated by the FULL post-render binding + runtime checks below, so no
            # output is returned without full verification.
            self._check_owned(full=False)
            state = deepcopy(request["state"])
            phase = "binding"
            self._fk_attempts += 1
            slot = identity["slot"]
            if slot == 0: self._context.request_full_rehash()  # Full FK file rehash at every join boundary.
            binding = self._context.apply_portable_state(state,expected_source_identity=deepcopy(self._source),
                                expected_state_sha256=identity["state_canonical_sha256"],
                                # Slots 1-3 follow this provider's own post-render guard.
                                skip_preapply_guard=slot != 0)
            if _sha(state) != identity["state_canonical_sha256"]: raise ProviderError("FK mutated supplied fullstate")
            _same(binding["source_content_identity"],self._source,"returned FK source")
            if binding["recorded_fullstate_canonical_sha256"] != identity["state_canonical_sha256"]:
                raise ProviderError("Returned FK recorded-state identity mismatch")
            # apply_portable_state already ran its full post-FK static guard; nothing
            # but in-memory checks ran since, so a second pre-render guard is redundant.
            phase = "runtime"
            self._check_owned(full=False)
            phase = "render"
            self._render_attempts += 1
            rgb = self._renderer.render(self._data,identity["source_row"])
            phase = "binding"
            if self._split_static and slot == 3:
                self._static_requester()
            self._context.verify_private_binding(binding)
            phase = "runtime"
            # FULL runtime file rehash once per join, on slot 3. Slots 0-2
            # RGB are PROVISIONAL: join_live_rgb returns nothing unless all four
            # callbacks (incl. this final full check) succeed, so a failure here
            # invalidates the whole join. Do not consume slot RGB outside a join.
            self._check_owned(full=slot == 3)
            phase = "protocol"
            if _sha(request) != original: raise ProviderError("Callback request changed during provider use")
            _rgb_array(rgb,owned=False)
            files = binding["installed_API_file_provenance"]["installed_files"]
            self._fk_runtime_files = {name:dict(path=info["path"],sha256=info["sha256"]) for name,info in files.items()}
            self._completed += 1
            self._diagnostics.append(dict(identity=deepcopy(identity),global_source_row_frame=identity["source_row"],
                seed=self._profile["seed"]+identity["source_row"],source_identity_sha256=_sha(self._source),
                mapped_arrays_binding_sha256=_sha(binding["local_FK_binding"]),
                serialized_static_MJB_sha256=binding["serialized_static_model"]["sha256"],
                FK_installed_provenance_sha256=_sha(binding["installed_API_file_provenance"]),
                provider_runtime_binding_sha256=_sha(self._runtime_binding),
                rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest()))
            if identity["slot"] == 0:
                self._seen_nonces.add(identity["join_nonce"])
                self._nonce,self._first_row = identity["join_nonce"],identity["source_row"]
            self._next_slot = (identity["slot"]+1)%4
            return dict(rgb=rgb,identity=deepcopy(identity))  # SAME actual renderer array, no image processing/copy.
        except Exception as error:
            self._poison(phase,error,binding)


def create_actual_cpu_provider(*,xml_bytes,assets,mapping_json_bytes,expected_source_identity,reuse_meshes,
                               variant="llvm_ad_rgb",prefill_materials=False,split_static_guard=False):
    """DEFERRED optional-heavy actual factory; UNEXECUTED in source/mock qualification.

    Variant is an EXPLICIT argument: llvm_ad_rgb (default) or metal_ad_rgb only;
    never gpu_variant() auto-selection or fallback. Process-local variant/thread setup is production
    FrameRenderer's own constructor, not CLI/global configuration or GPU fallback.
    No source/XML/model/profile rewriting or implicit runtime adoption.
    """
    context = None
    try:
        if type(reuse_meshes) is not bool: raise ProviderError("Explicit reuse config required")
        if variant not in ALLOWED_VARIANTS: raise ProviderError("Explicit supported variant required; no fallback")
        directory = Path(__file__).resolve().parent
        source_files = [Path(__file__).resolve()]
        for relative,expected in _SOURCE_HASHES.items():
            path = directory/relative
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ProviderError("Production renderer/profile/join source pin changed")
            source_files.append(path)
        # NEVER invoked by this allocation's tests, even with monkeypatched imports.
        from so101.private_position_fk import PrivatePositionFKContext
        context = PrivatePositionFKContext.from_source(xml_bytes=xml_bytes,assets=assets,
                    mapping_json_bytes=mapping_json_bytes,expected_source_identity=expected_source_identity)
        from so101 import pathtrace_recordings as production
        from so101 import pathtrace_pile as pile
        import mitsuba as mi
        import drjit as dr
        import sys
        profile = known_render_profile()
        if type(prefill_materials) is not bool: raise ProviderError("Explicit prefill_materials bool required")
        if prefill_materials:
            # Opt-in subclass in its own module; pathtrace_recordings.py stays pinned/unchanged.
            from so101 import live_frame_renderer as live
            path = Path(live.__file__).resolve()
            if hashlib.sha256(path.read_bytes()).hexdigest() != _LIVE_RENDERER_SHA256:
                raise ProviderError("Live renderer source pin changed")
            source_files.append(path)
            renderer_class = live.PrefilledFrameRenderer
        else:
            renderer_class = production.FrameRenderer
        renderer = renderer_class(context.model,profile,variant=variant,reuse_meshes=reuse_meshes)
        modules = {"mitsuba":mi,"drjit":dr}
        handles = {"module.mitsuba":lambda:sys.modules["mitsuba"],"module.drjit":lambda:sys.modules["drjit"]}
        for prefix,module,names in (
            ("mitsuba",mi,("render","Bitmap","load_dict","traverse","ScalarTransform4f","Transform4f",
                           "Point3f","Vector3f","Color3f","Properties","Mesh","set_variant","variant","Struct")),
            ("drjit",dr,("make_opaque","ravel","set_thread_count","thread_count")),
            ("production",production,("FrameRenderer","linear_rgb","near_clip","visible_geoms","np","mujoco")),
            ("pile",pile,("linear_rgb","np"))):
            for name in names:
                handles[prefix+"."+name] = lambda _module=module,_name=name:getattr(_module,_name)
        runtime = _RuntimePin(handles=handles,modules=modules,
                    files=source_files+_package_files(mi)+_package_files(dr),variant=variant,
                    # FrameRenderer sets threads only for llvm; GPU pins the current value as-is.
                    thread_count=profile["threads"] if variant == "llvm_ad_rgb" else dr.thread_count())
        return BehaviorLiveProvider(context,renderer,expected_source_identity=expected_source_identity,
                    render_profile=profile,reuse_meshes=reuse_meshes,runtime_guard=runtime,
                    split_static_guard=split_static_guard)
    except Exception as error:
        if context is not None:
            try:
                context.verify_private_binding(None,external_failure=dict(reason_code="constructor",error_type=_error_type(error)))
            except Exception:
                pass
        raise ProviderError("Actual CPU provider construction failed; no retry/fallback") from None
