from types import SimpleNamespace
from so101.control_model.pile_window_schedule import WindowSchedule, OrderedRequests


def fixture():
    ds=SimpleNamespace(samples=[],episodes=[]);cat={'recordings':{},'train_segments':[],'validation_segments':['held']}
    for i in range(12):
        rows=[{'source_frame':j} for j in range((i%5)+2)]; path=str(i);p=str(i%8);ep={'recording_id':path,'recording_sha256':path,'task':'view' if i<8 else 'grasp','split':'train'};cat['recordings'][path]={'pile_sha256':p,'recording_sha256':path};cat['train_segments'].append(path);ds.episodes.append((path,ep,rows));ds.samples.extend((i,j) for j in range(len(rows)))
    return WindowSchedule(ds,cat,61000)


def test_rotation_without_replacement_at_most_four_and_cursor_restart():
    plan=fixture();assert plan.identity['multitask_piles']==4
    for e in range(2):
        order=[plan.draw(e*plan.size+j) for j in range(plan.size)];assert sorted(x.index for x in order)==list(range(plan.size));seen=set();slots={}
        for j,d in enumerate(order):
            if slots.get(d.slot)!=d.pile_id:
                if d.slot in slots:assert all(x.pile_id!=slots[d.slot] for x in order[j:])
                assert d.pile_id not in seen;seen.add(d.pile_id);slots[d.slot]=d.pile_id
        assert len(seen)==8
    restarted=fixture();assert [plan.draw(j) for j in range(17,70)]==[restarted.draw(j) for j in range(17,70)]


def test_ordered_queue_serial_parallel_and_discarded_prefetch_resume():
    class Pool:
        def __init__(self):self.pending={};self.peak=0
        def submit(self,slot,ordinal,index,pile_id,seed):
            assert slot not in self.pending;self.pending[slot]=dict(slot=slot,ordinal=ordinal,index=index,pile_id=pile_id,seed=seed);self.peak=max(self.peak,len(self.pending))
        def receive(self,slot,timeout):return self.pending.pop(slot)
    plan=fixture();out=[]
    for concurrent in [False,True]:
        pool=Pool();q=OrderedRequests(plan,pool,0,concurrent);result=[q.next()[0] for _ in range(17)];cursor=q.cursor;assert pool.peak==(4 if concurrent else 1);pool=Pool();q=OrderedRequests(plan,pool,cursor,concurrent);result.extend(q.next()[0] for _ in range(60));out.append(result)
    assert out[0]==out[1]
