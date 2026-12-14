from types import SimpleNamespace
import pytest
from so101.control_model.backend_update_probe import BackendUpdateProbe

# Small CPU contract fixture. It deliberately preserves all update control-flow
# boundaries and private lookup syntax, without requiring an installed backend.
dr=None
_jit_id_hash=None


class SceneParameters:
    def update(self,values=None):
        """CPU ordering fixture."""
        if values is not None:
            for k,v in values.items():
                if k in self:self[k]=v
        update_candidate_keys=list(self.update_candidates.keys())
        for key in update_candidate_keys:
            if _jit_id_hash(self.__get_value(key))==self.update_candidates[key]:continue
            self.set_dirty(key)
        for key in self.keys():
            dr.schedule(self.__get_value(key))
        work_list=[(d,n,k) for (d,n),k in self.nodes_to_update.items()]
        work_list=reversed(sorted(work_list,key=lambda x:x[0]))
        out=[]
        for _,node,keys in work_list:
            node.parameters_changed(list(keys))
            out.append((node,keys))
        self.nodes_to_update.clear()
        self.update_candidates.clear()
        dr.eval()
        return out


class FakeParameters(SceneParameters):
    def __init__(self,trace,tokens,fail=False):
        self.trace=trace
        self.values=dict(zip(('a','b','c'),tokens))
        self.update_candidates={'a':0,'b':2}
        class Node:
            def __init__(self,name):self.name=name
            def parameters_changed(self,keys):
                assert type(keys) is list
                trace.append(('callback',self.name,tuple(keys)))
                keys.append('list-only-mutation')
                if fail:raise RuntimeError('sentinel')
        self.nodes=[Node('parent'),Node('leaf')]
        self.nodes_to_update={(0,self.nodes[0]):{'parent-key'},(1,self.nodes[1]):{'leaf-key'}}
    def __contains__(self,key):return key in self.values
    def __setitem__(self,key,value):self.trace.append(('write',key,value));self.values[key]=value
    def _SceneParameters__get_value(self,key):self.trace.append(('get',key));return self.values[key]
    def set_dirty(self,key):self.trace.append(('dirty',key))
    def keys(self):return self.values.keys()


def environment(monkeypatch,trace,tokens):
    import sys
    monkeypatch.setattr(sys.modules[__name__],'_jit_id_hash',lambda value:tokens.index(value)+1)
    monkeypatch.setattr(sys.modules[__name__],'dr',SimpleNamespace(
        schedule=lambda value:trace.append(('schedule',value)),eval=lambda:trace.append(('eval',))))


def test_original_candidate_schedule_bottom_up_eval_order_arguments_and_return(monkeypatch):
    tokens=[object(),object(),object()]
    baseline_trace=[]
    environment(monkeypatch,baseline_trace,tokens)
    baseline=FakeParameters(baseline_trace,tokens)
    result=baseline.update({'c':tokens[2],'ignored':tokens[0]})
    trace=[]
    environment(monkeypatch,trace,tokens)
    candidate=FakeParameters(trace,tokens)
    probe=BackendUpdateProbe()
    assert 'update' not in candidate.__dict__
    with probe.apply(candidate,require_pin=False) as proof:
        actual=candidate.update({'c':tokens[2],'ignored':tokens[0]})
        assert proof['stripped_instrumented_AST_exact']
        assert proof['private_name_class_context']=='SceneParameters'
    assert 'update' not in candidate.__dict__
    assert trace==baseline_trace
    assert [r[0].name for r in actual]==['leaf','parent']
    assert [r[1] for r in actual]==[r[1] for r in result]
    assert actual[0][0] is candidate.nodes[1]
    assert all('list-only-mutation' not in keys for node,keys in actual)
    assert candidate.update_candidates==candidate.nodes_to_update=={}
    stats=probe.snapshot()
    assert stats['counts']['candidate_key_visits']==2
    assert stats['counts']['scheduled_key_visits']==3
    assert sum(stats['node_kind_counts'].values())==2
    assert stats['stages']['final_dr_eval']['calls']==1


def test_internal_summary_does_not_double_count_callback_parent():
    import importlib.util
    from pathlib import Path
    path=Path(__file__).parents[1]/'scripts/summarize_scene_update_profile.py'
    spec=importlib.util.spec_from_file_location('summary_backend_test',path)
    summary=importlib.util.module_from_spec(spec);spec.loader.exec_module(summary)
    stages={'notify_nodes_bottom_up':{'calls':1,'inclusive_s':9.2},
            'callback:Mesh':{'calls':1,'inclusive_s':4.},
            'callback:Camera':{'calls':1,'inclusive_s':5.}}
    record=dict(backend_AST_proof={'stripped_instrumented_AST_exact':True},
        backend_update_probe=dict(stages=stages,node_kind_counts={'Mesh':1,'Camera':1},
            counts={'scheduled_key_visits':3},observer_bookkeeping_s=.01),
        scene_update_probe=dict(stages={'mitsuba_parameters_update':{'inclusive_s':10.}},observer_bookkeeping_s=.02))
    data=dict(passes=[{},record],backend_identities_after={'version':'pinned'},
        preflight={'backend':{'identities':{'version':'pinned'},'hypothesis_predeclared':'callbacks>=50%',
                             'callback_dominance_threshold_fraction':.5}})
    result=summary.summarize_backend(data)
    assert result['direct_callback_fraction']==.9
    assert result['disjoint_direct_callback_total_ms']==9000
    assert result['hypothesis_supported']
    data['backend_identities_after']={'version':'changed'}
    with pytest.raises(AssertionError):summary.summarize_backend(data)


def test_callback_failure_restores_instance_method_and_original_short_circuit(monkeypatch):
    trace=[];tokens=[object(),object(),object()]
    environment(monkeypatch,trace,tokens)
    parameters=FakeParameters(trace,tokens,fail=True)
    original=parameters.update
    parameters.update=original  # Existing instance override must also survive.
    probe=BackendUpdateProbe()
    with pytest.raises(RuntimeError,match='sentinel'):
        with probe.apply(parameters,require_pin=False):parameters.update()
    assert parameters.__dict__['update'] is original
    assert ('eval',) not in trace
    assert len(parameters.nodes_to_update)==2
    assert probe.stack==[]
