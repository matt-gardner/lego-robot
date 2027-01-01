import torch
b=torch.load('mix-windows/0000.pt',weights_only=False)['corrections']; o=[]
for i in range(16):
    s={k:(v[i] if isinstance(v,torch.Tensor) else v[i] if k=='task' else [c[i] for c in v]) for k,v in b.items() if k!='noise_of'}
    o.append(dict(sample=s,id=f'x{i}',pile='pile_none',at_decision=True))
torch.save(o,'fresh-dry.pt'); print(len(o))
