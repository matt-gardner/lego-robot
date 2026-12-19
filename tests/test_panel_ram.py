import multiprocessing as mp
from pathlib import Path
import tempfile,time
import pytest,torch
from so101.control_model.panel_ram import pack,unpack,exchange,serve,sha


def test_sealed_cpu_bytes_two_processes_no_prediction_or_tensor_files():
    with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
        d=Path(tmp);endpoint=d/'p.sock';stop=d/'STOP';b=dict(images=torch.randn(1,1,3,240,320),actions=torch.randn(1,50,6),history_state=torch.randn(1,4,6),task=['grasp']);blob,size=pack([(b,14)]);key='1'*64;proc=mp.get_context('spawn').Process(target=serve,args=(endpoint,30,stop,(key,blob)));proc.start()
        try:
            for _ in range(100):
                if endpoint.exists():break
                time.sleep(.05)
            result,r=exchange(endpoint,key);got,n=unpack(result,[dict(seed=14)]);assert r['owner_pid']==proc.pid and sha(result)==sha(blob) and size==n;assert all(torch.equal(v,got[0][0][k]) for k,v in b.items() if isinstance(v,torch.Tensor));assert got[0][0]['task']==b['task']
            with pytest.raises(RuntimeError):exchange(endpoint,'2'*64)
            with pytest.raises(RuntimeError):exchange(endpoint,key,b'changed')
            assert list(d.iterdir())==[endpoint]
        finally:stop.touch();proc.join(6);assert not proc.is_alive() and proc.exitcode==0
