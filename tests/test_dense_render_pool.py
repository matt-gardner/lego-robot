"""CPU IPC lifecycle controls; dummy payloads do not qualify renderer throughput."""
import os
import time

import psutil
import pytest
from so101.control_model import dense_render_pool as ipc


def echo(conn,catalog):
    while True:
        msg=conn.recv()
        if msg is None: return
        ordinal,delay=msg;time.sleep(delay)
        conn.send((ordinal,True,dict(telemetry={'pid':os.getpid()})))


def test_slot_tokens_order_timeout_and_cleanup(monkeypatch):
    monkeypatch.setattr(ipc,'_worker',echo)
    with ipc.DenseRenderPool(nslots=4,reserve_bytes=0) as pool:
        pids=[p.pid for p in pool.procs]
        for slot,o in [(0,0),(1,4),(2,2),(3,3)]: pool.submit(slot,o,.05 if slot==0 else .001)
        with pytest.raises(RuntimeError): pool.submit(1,5,0)
        with pytest.raises(ValueError): pool.result(2,4)
        with pytest.raises(TimeoutError): pool.result(0,0,timeout=0)
        for slot,o in [(0,0),(2,2),(3,3),(1,4)]:
            t=pool.result(slot,o)['telemetry'];assert (t['pid'],t['ordinal'],t['slot'])==(pids[slot],o,slot)
        with pytest.raises(ValueError): pool.submit(1,4,0)
        pool.submit(0,5,0)
        with pytest.raises(ValueError): pool.submit(2,5,0)
        assert len(set(pids))==4 and pool.watch.data['samples']>0
    assert not any(psutil.pid_exists(pid) for pid in pids)


def test_native_worker_rejects_bad_catalog(monkeypatch):
    monkeypatch.setenv('PYTORCH_ENABLE_MPS_FALLBACK','0')
    with ipc.DenseRenderPool(1,catalog='/nonexistent/bad-catalog',reserve_bytes=0) as pool:
        pool.submit(0,0,{})
        with pytest.raises(RuntimeError,match='FileNotFoundError'): pool.result(0,0,30)
        assert pool.closed
