"""Process-local diagnostic copy of installed SceneParameters.update, never a library edit."""
from __future__ import annotations
import ast
from collections import Counter
from contextlib import contextmanager
import copy
import hashlib
import importlib.metadata
import inspect
from pathlib import Path
import textwrap
import types
from unittest.mock import patch

from so101.control_model.scene_update_probe import SceneUpdateProbe,StripProbe,marker_call,timed,MARKER

PINNED_UTIL='2955eedb979d0a1063998a14e66898a82c9e8f11d4350cb1d2e924be17227cdc'


def identities():
    import mitsuba as mi
    import drjit as dr
    mi_root=Path(mi.__file__).parent
    dr_root=Path(dr.__file__).parent
    paths=[mi_root/'python/util.py',mi_root/'mitsuba_alias.cpython-312-darwin.so',
           mi_root/'mitsuba_ext.cpython-312-darwin.so',mi_root/'metal_ad_rgb.cpython-312-darwin.so',
           dr_root/'__init__.py',dr_root/'_drjit_ext.cpython-312-darwin.so']
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    assert hashes[str(paths[0])]==PINNED_UTIL
    assert importlib.metadata.version('mitsuba')=='3.9.1' and importlib.metadata.version('drjit')=='1.5.0'
    return dict(mitsuba_version=importlib.metadata.version('mitsuba'),
                drjit_version=importlib.metadata.version('drjit'),file_sha256=hashes)


def instrument_backend(original,probe,*,require_pin=True):
    if require_pin:
        assert hashlib.sha256(Path(inspect.getsourcefile(original)).read_bytes()).hexdigest()==PINNED_UTIL
    source=textwrap.dedent(inspect.getsource(original))
    # Compile inside an isolated copy of the ORIGINAL class-name context so
    # private __get_value retains Python's original _SceneParameters mangling.
    class_name=original.__qualname__.split('.')[-2]
    tree=ast.parse('class '+class_name+':\n'+textwrap.indent(source,'    '))
    expected=ast.dump(tree,include_attributes=False)
    node=tree.body[0].body[0]
    body=node.body
    if len(body)!=13 or not isinstance(body[1],ast.If) or not all(isinstance(body[i],ast.For) for i in (3,4,8)):
        raise ValueError('Installed backend update structure changed')
    if not isinstance(body[2],ast.Assign) or body[2].targets[0].id!='update_candidate_keys':
        raise ValueError('Candidate filtering changed')
    if not isinstance(body[11],ast.Expr) or ast.unparse(body[11])!='dr.eval()':
        raise ValueError('Expected final dr.eval')
    if ast.unparse(body[8].body[0])!='node.parameters_changed(list(keys))':
        raise ValueError('Expected exact callback and key-list arguments')
    body[3].body.insert(0,ast.Expr(value=marker_call('bump','candidate_key_visits')))
    body[4].body.insert(0,ast.Expr(value=marker_call('bump','scheduled_key_visits')))
    callback=body[8].body[0]
    # This is still the identical node.parameters_changed(list(keys)) statement.
    # Only the context receives node; no argument list is regenerated/forwarded.
    body[8].body[0]=ast.With(items=[ast.withitem(context_expr=ast.Call(
        func=ast.Attribute(value=ast.Name(id=MARKER,ctx=ast.Load()),attr='node_stage',ctx=ast.Load()),
        args=[ast.Name(id='node',ctx=ast.Load())],keywords=[]))],body=[callback])
    node.body=[body[0],timed('optional_mapping_writes',[body[1]]),
        timed('candidate_checks_and_dirty_filter',body[2:4]),
        timed('schedule_all_parameter_values',[body[4]]),
        timed('prepare_bottom_up_notifications',body[5:8]),
        timed('notify_nodes_bottom_up',[body[8]]),
        timed('clear_dirty_bookkeeping',body[9:11]),
        timed('final_dr_eval',[body[11]]),body[12]]
    stripped=StripProbe().visit(copy.deepcopy(tree))
    if ast.dump(stripped,include_attributes=False)!=expected:
        raise AssertionError('Backend instrumentation changed original ordering/arguments')
    ast.fix_missing_locations(tree)
    namespace=dict(original.__globals__)
    namespace[MARKER]=probe
    # The diagnostic global begins with '__' too and is mangled by the same
    # class context; provide its alias without touching any original name.
    namespace['_'+class_name.lstrip('_')+MARKER]=probe
    exec(compile(tree,inspect.getsourcefile(original),'exec'),namespace)
    function=getattr(namespace[class_name],node.name)
    return function,dict(original_function_sha256=hashlib.sha256(source.encode()).hexdigest(),
        original_class_context_AST_sha256=hashlib.sha256(expected.encode()).hexdigest(),
        stripped_instrumented_AST_exact=True,private_name_class_context=class_name)


class BackendUpdateProbe(SceneUpdateProbe):
    def __init__(self):
        super().__init__(lambda:None)
        self.node_counts=Counter()

    @contextmanager
    def node_stage(self,node):
        import time
        start=time.perf_counter()
        kind=type(node).__module__+'.'+type(node).__name__
        self.node_counts[kind]+=1
        self.observer_s+=time.perf_counter()-start
        with self.stage('callback:'+kind):yield

    @contextmanager
    def apply(self,parameters,*,require_pin=True):
        original=parameters.update
        function=getattr(original,'__func__',original)
        instrumented,proof=instrument_backend(function,self,require_pin=require_pin)
        # Instance attribute in this process only. patch.object restores/deletes
        # exactly the previous instance state even when a callback raises.
        with patch.object(parameters,'update',types.MethodType(instrumented,parameters)):
            yield proof

    def snapshot(self):
        result=super().snapshot()
        result.update(node_kind_counts=dict(self.node_counts),
            scope='Nested HOST API boundaries only. Callback kind is concrete Python type, not isolated native/GPU/BVH kernel attribution. Original filter/schedule/bottom-up notification/clear/eval ordering and arguments preserved.')
        return result
