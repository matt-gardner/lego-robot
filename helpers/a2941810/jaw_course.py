import pickle, numpy as np
r=[x for x in pickle.load(open('near-old.pkl','rb')) if x.get('wanted') is not None]
J=np.array([x['wanted'][:,5] for x in r]); a=np.array([x['applied'][5] for x in r])
print('last order, 10/50/90%',np.percentile(a,(10,50,90)).round(2),'| rows 0,5,10,14,20,24,30,40,49 median',np.median(J,0)[[0,5,10,14,20,24,30,40,49]].round(2)); print('lowest in plan 10/50/90',np.percentile(J.min(1),(10,50,90)).round(2))
turnoff=(J< a[:,None]-.1); f=np.where(turnoff.any(1),turnoff.argmax(1),99); print('first row where the jaw is 0.1 rad below the last order: 10/50/90',np.percentile(f,(10,50,90)),'never',(f==99).mean().round(2),'in rows 0-14',(f<15).mean().round(2))
for i in (0,1,2): print(J[i][::5].round(2).tolist())
from quick import Quick
_,way,drop=Quick()(np.array([x['wanted'] for x in r]),np.array([x['applied'] for x in r])); print('starts to close in rows 0-14 or drop>=6:',((f<15)|(drop>=6)).mean().round(2),'way<4 and not closing',((f>=15)&(way<4)).mean().round(2))
