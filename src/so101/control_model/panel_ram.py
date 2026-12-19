"""One fixed, CPU-only validation panel. Local AF_UNIX byte protocol; never pickle, write RGB, boxes, noise or predictions."""
import hashlib,json,os,socket,struct,time
from pathlib import Path

CAP=40*1024**2
HEADER=8192
EXPECTED='274d03a05a722178daae8473add4606e8997a7d570b5f3d1ad1f073427ed46f4'
FORMAT='cpu-collated-safetensors+strings-v1'


def encoded(v):return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(data):return hashlib.sha256(data).hexdigest()

def take(sock,n):
    out=bytearray(n);v=memoryview(out)
    while v:
        k=sock.recv_into(v)
        if k==0:raise EOFError('panel IPC truncated')
        v=v[k:]
    return bytes(out)

def head(sock):
    n,=struct.unpack('!I',take(sock,4));assert 0<n<=HEADER;return json.loads(take(sock,n))

def sendhead(sock,obj):
    h=encoded(obj);assert len(h)<=HEADER;sock.sendall(struct.pack('!I',len(h))+h)

def exchange(endpoint,key,payload=None):
    req=dict(key=key,pid=os.getpid(),op='get' if payload is None else 'put');begin=time.monotonic()
    if payload is not None:
        if not 0<len(payload)<=CAP:raise ValueError('panel exceeds RAM budget')
        req.update(size=len(payload),sha256=sha(payload))
    with socket.socket(socket.AF_UNIX) as s:
        s.settimeout(45);s.connect(str(endpoint));sendhead(s,req)
        if payload is not None:s.sendall(payload)
        r=head(s)
        if r['state']=='error':raise RuntimeError('panel RAM owner rejected request: '+r['reason'])
        if r['state']=='miss':return None,r
        assert r['key']==key and 0<r['size']<=CAP
        if payload is None:
            data=take(s,r['size']);assert sha(data)==r['sha256']
        else:data=None;assert sha(payload)==r['sha256']
    r['transfer_s']=time.monotonic()-begin;return data,r

def serve(endpoint,ttl,stop,initial=None):
    key=data=checksum=writer=None
    if initial is not None:
        key,data=initial;assert 0<len(data)<=CAP;checksum=sha(data);writer=os.getpid()
    end=time.monotonic()+ttl
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(str(endpoint));os.chmod(endpoint,0o600);listener.listen(2);listener.settimeout(2)
        try:
            while time.monotonic()<end and not stop.exists():
                try:s,_=listener.accept()
                except TimeoutError:continue
                with s:
                    s.settimeout(45)
                    try:
                        q=head(s);asked=q['key'];assert len(asked)==64 and all(c in '0123456789abcdef' for c in asked)
                        if key is not None and key!=asked:raise ValueError('identity differs from sealed job panel')
                        if q['op']=='put':
                            assert 0<q['size']<=CAP;incoming=take(s,q['size']);h=sha(incoming);assert h==q['sha256']
                            if data is not None and h!=checksum:raise ValueError('cannot replace sealed panel bytes')
                            if data is None:key,data,checksum,writer=asked,incoming,h,q['pid']
                            del incoming
                        elif q['op']!='get':raise ValueError('unknown panel operation')
                        if data is None:sendhead(s,{'state':'miss'});continue
                        sendhead(s,dict(state='sealed',key=key,size=len(data),sha256=checksum,owner_pid=os.getpid(),writer_pid=writer))
                        if q['op']=='get':s.sendall(data)
                    except (AssertionError,ValueError,KeyError,EOFError,OSError) as exc:
                        try:sendhead(s,dict(state='error',reason=type(exc).__name__+': '+str(exc)[:160]))
                        except OSError:pass
        finally:endpoint.unlink(missing_ok=True)

def pack(cache):
    import torch
    from safetensors.torch import save
    tensors={};schema=[];tensor_bytes=0
    for i,(b,seed) in enumerate(cache):
        strings={};names=[]
        for k,v in b.items():
            if isinstance(v,torch.Tensor):
                assert v.device.type=='cpu' and not v.requires_grad;v=v.contiguous();tensors[f'{i}.{k}']=v;names.append(k);tensor_bytes+=v.numel()*v.element_size()
            else:strings[k]=v
        schema.append(dict(seed=seed,names=sorted(names),strings=strings))
    assert tensor_bytes<=CAP;hdr=encoded(dict(format=FORMAT,schema=schema,tensor_bytes=tensor_bytes));blob=struct.pack('!I',len(hdr))+hdr+save(tensors);assert len(blob)<=CAP;return blob,tensor_bytes

def unpack(blob,members):
    from safetensors.torch import load
    n,=struct.unpack('!I',blob[:4]);assert 0<n<=1024**2;h=json.loads(blob[4:4+n]);assert h['format']==FORMAT and len(h['schema'])==len(members);t=load(blob[4+n:]);cache=[]
    for i,(r,m) in enumerate(zip(h['schema'],members,strict=True)):
        assert r['seed']==m['seed'];b=dict(r['strings']);b.update({k:t.pop(f'{i}.{k}') for k in r['names']});assert tuple(b['images'].shape)==(1,1,3,240,320) and tuple(b['actions'].shape)==(1,50,6) and tuple(b['history_state'].shape)==(1,4,6);cache.append((b,r['seed']))
    assert not t;return cache,h['tensor_bytes']
