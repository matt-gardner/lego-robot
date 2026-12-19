import importlib.util
from pathlib import Path
import numpy as np
import pytest

spec=importlib.util.spec_from_file_location('pause_index',Path(__file__).parents[1]/'scripts/overnight_pause_index.py')
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)


def test_unobserved_subframe_tail_is_opt_in_and_never_extends_segments(tmp_path):
    p=tmp_path/'episode.npz';ticks=np.arange(63)*17; q=np.zeros((63,6));q[:,0]=np.arange(63)*.01
    bodies=np.zeros((63,1,7));bodies[:,:,3]=1
    def generate(extra):
        n=ticks[-1]+extra
        np.savez(p,t=ticks*.002,q=q,bodies=bodies,cmd=np.zeros((n,6)),tick_phase=np.full(n,'push'))
    generate(8)
    with pytest.raises(AssertionError):mod.make_index(p)
    _,plan=mod.make_index(p,allow_short_unobserved_tail=True)
    assert plan['unobserved_tail_controls']==8 and plan['segments']==[[0,len(ticks)-1]]
    assert all(ticks[end]<=ticks[-1] for _,end in plan['segments'])
    generate(17)
    with pytest.raises(AssertionError):mod.make_index(p,allow_short_unobserved_tail=True)
    generate(0)
    assert mod.make_index(p)[1]['segments']==plan['segments']
