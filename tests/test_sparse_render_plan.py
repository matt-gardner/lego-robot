from so101.control_model.sparse_render_plan import plan_scene_groups


def test_exact_ids_order_restorable_and_single_resident_per_lane():
    residents=['a','b',None,None];keys=list('acfedbacgfdbhe');future=list('dehfc')
    lanes,opens,ends=plan_scene_groups(keys,residents,following=future)
    reconstructed=[None]*len(keys);actual=0
    for l,indices in enumerate(lanes):
        prev=residents[l]
        for i in indices:
            assert reconstructed[i] is None
            reconstructed[i]=keys[i];actual+=int(prev!=keys[i]);prev=keys[i]
        assert prev==ends[l]
    assert reconstructed==keys and opens==actual==len(set(keys))-2
    assert len(set(ends)&set(future))==4


def test_no_next_batch_required():
    plan,opens,ends=plan_scene_groups(['a','a','a'],['a',None]);assert (plan,opens,ends)==([[0,1,2],[]],0,['a',None])
