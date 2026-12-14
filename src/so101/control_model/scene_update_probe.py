"""Diagnostic-only AST timing of unchanged FrameRenderer._update_scene statements."""
import ast
from collections import Counter
from contextlib import contextmanager
import copy
import hashlib
import inspect
import textwrap
import time
import types


MARKER = '__scene_update_probe'


def marker_call(name, *args):
    return ast.Call(func=ast.Attribute(value=ast.Name(id=MARKER, ctx=ast.Load()), attr=name, ctx=ast.Load()),
                    args=[ast.Constant(value=a) for a in args], keywords=[])


def timed(name, body):
    return ast.With(items=[ast.withitem(context_expr=marker_call('stage', name))], body=body)


class StripProbe(ast.NodeTransformer):
    def visit_With(self, node):
        expression=node.items[0].context_expr
        if isinstance(expression,ast.Call) and isinstance(expression.func,ast.Attribute) and isinstance(expression.func.value,ast.Name) and expression.func.value.id==MARKER:
            body=[]
            for child in node.body:
                value=self.visit(child)
                if isinstance(value,list): body.extend(value)
                elif value is not None: body.append(value)
            return body
        return self.generic_visit(node)

    def visit_Expr(self,node):
        expression=node.value
        if isinstance(expression,ast.Call) and isinstance(expression.func,ast.Attribute) and isinstance(expression.func.value,ast.Name) and expression.func.value.id==MARKER:
            return None
        return self.generic_visit(node)


def instrument_update(original, probe):
    source=textwrap.dedent(inspect.getsource(original))
    tree=ast.parse(source)
    expected=ast.dump(tree,include_attributes=False)
    node=tree.body[0]
    loops=[(i,n) for i,n in enumerate(node.body) if isinstance(n,ast.For) and
           isinstance(n.target,ast.Name) and n.target.id=='geom']
    if len(loops)!=1: raise ValueError('Expected exactly one visible-geometry loop')
    loop_index,loop=loops[0]
    first_names=[n.targets[0].id if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) else None for n in loop.body[:6]]
    if first_names!=['prefix','material','rgb','table','roughness','appearance']:
        raise ValueError('Renderer static metadata block changed; inspect before instrumenting')
    if not isinstance(loop.body[6],ast.If) or not isinstance(loop.body[8],ast.If):
        raise ValueError('Renderer material/pose structure changed')
    # Keep every original statement and expression in original order. Wrapping
    # continue inside with is exception-safe and does not change control flow.
    loop.body[6].body.insert(0,ast.Expr(value=marker_call('bump','material_dirty_geoms')))
    loop.body[8].body.insert(0,ast.Expr(value=marker_call('bump','unchanged_pose_geoms')))
    loop.body=[ast.Expr(value=marker_call('bump','visible_geom_visits')),
        timed('python_static_name_material_prefix',loop.body[:6]),
        timed('appearance_check_and_writes',[loop.body[6]]),
        timed('per_state_pose_compare',loop.body[7:9]),
        ast.Expr(value=marker_call('bump','changed_pose_geoms')),
        timed('per_state_transform_and_tensor_writes',loop.body[9:])]
    before=node.body[:loop_index]
    after=node.body[loop_index+1:]
    if len(after)!=1 or not isinstance(after[0],ast.Expr):
        raise ValueError('Expected one final parameters.update statement')
    node.body=[timed('setup_and_camera_transform_write',before),loop,
               timed('mitsuba_parameters_update',after),
               ast.Expr(value=marker_call('sync_after_update'))]
    stripped=StripProbe().visit(copy.deepcopy(tree))
    if ast.dump(stripped,include_attributes=False)!=expected:
        raise AssertionError('Instrumentation changed original AST semantics/order')
    ast.fix_missing_locations(tree)
    namespace=dict(original.__globals__)
    namespace[MARKER]=probe
    exec(compile(tree,inspect.getsourcefile(original),'exec'),namespace)
    return namespace[node.name], dict(original_function_sha256=hashlib.sha256(source.encode()).hexdigest(),
        original_AST_sha256=hashlib.sha256(expected.encode()).hexdigest(),
        stripped_instrumented_AST_exact=True)


class ParameterCounter:
    """Forward the original write objects in the original order; count keys only."""
    def __init__(self, parameters, probe):
        self.parameters,self.probe=parameters,probe

    def __getitem__(self,key): return self.parameters[key]

    def __setitem__(self,key,value):
        self.parameters[key]=value
        start=time.perf_counter()
        self.probe.counts['parameter_writes']+=1
        category=('vertex_positions' if key.endswith('.vertex_positions') else
                  'vertex_normals' if key.endswith('.vertex_normals') else
                  'material' if '.bsdf.' in key else 'transform_or_sensor')
        self.probe.counts['writes_'+category]+=1
        self.probe.observer_s+=time.perf_counter()-start

    def update(self,*args,**kwargs):
        self.probe.counts['parameters_update_calls']+=1
        return self.parameters.update(*args,**kwargs)


class SceneUpdateProbe:
    def __init__(self, sync):
        self.sync=sync
        self.events,self.stack=[],[]
        self.counts=Counter()
        self.observer_s=0.

    def bump(self,name):
        start=time.perf_counter()
        self.counts[name]+=1
        self.observer_s+=time.perf_counter()-start

    @contextmanager
    def stage(self,name):
        before=time.perf_counter()
        parent=self.stack[-1] if self.stack else None
        self.stack.append(name)
        start=time.perf_counter()
        self.observer_s+=start-before
        try: yield
        finally:
            end=time.perf_counter()
            self.stack.pop()
            self.events.append(dict(stage=name,parent=parent,wall_s=end-start))
            self.observer_s+=time.perf_counter()-end

    def sync_after_update(self):
        with self.stage('diagnostic_post_update_sync'):
            self.sync()

    @contextmanager
    def apply(self,renderer):
        original=renderer._update_scene
        function=getattr(original,'__func__',original)
        instrumented,proof=instrument_update(function,self)
        parameters=renderer.scene_parameters
        renderer._update_scene=types.MethodType(instrumented,renderer)
        renderer.scene_parameters=ParameterCounter(parameters,self)
        try: yield proof
        finally:
            renderer._update_scene=original
            renderer.scene_parameters=parameters

    def snapshot(self):
        names=sorted({e['stage'] for e in self.events})
        return dict(counts=dict(self.counts),observer_bookkeeping_s=self.observer_s,
            stages={name:dict(calls=sum(e['stage']==name for e in self.events),
                inclusive_s=sum(e['wall_s'] for e in self.events if e['stage']==name)) for name in names},
            events=self.events,
            scope='Nested HOST spans only. Added post-update sync measures pending current-thread work, not isolated BVH kernels; do not sum nested or compare trace spans causally across sync boundaries.')
