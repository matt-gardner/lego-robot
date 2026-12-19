"""Synthetic CPU-only gate unit tests; do not render or claim parity/performance."""
import contextlib
import copy
import importlib.util
import io
from pathlib import Path
import unittest
import numpy as np

spec=importlib.util.spec_from_file_location('graph_probe',Path(__file__).parents[1]/'scripts/test_wrist_graph_metal.py')
probe=importlib.util.module_from_spec(spec);spec.loader.exec_module(probe)


def records():
    out={}; rng=np.random.default_rng(42)
    for key,_,_,_,_ in probe.PROBES:
        m=np.zeros((240,320),dtype=bool)
        off=8 if key in ('place_objmove','target_after') else 0
        m[off:off+16,20:36]=True
        out[key]=dict(im=rng.integers(0,256,(240,320,3),dtype=np.uint8),masks=[m],jaw=m,labels={},poses=['test',key])
    return out


class TestControls(unittest.TestCase):
    def gate(self,b,a):
        with contextlib.redirect_stdout(io.StringIO()):return probe.compare(b,a,a)

    def test_exact(self):
        a=records(); self.assertEqual(self.gate(a,a),(True,True))

    def test_one_code_not_exact(self):
        a=records(); b=copy.deepcopy(a); p=b['view_next']['im'];p[0,0,0]^=np.uint8(1)
        self.assertEqual(self.gate(b,a),(True,False))

    def test_seed_and_as_stale_rejected(self):
        for old,new in [('view_move','view_seed'),('place_initial','place_objmove'),('place_restore','view_return')]:
            a=records(); b=copy.deepcopy(a); b[new]['im']=a[old]['im']; self.assertFalse(self.gate(b,a)[0])
