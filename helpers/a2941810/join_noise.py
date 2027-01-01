import numpy as np, os
from pathlib import Path
P=Path(os.environ['LEGO_PLANNER'])/'results/r1-compare/plans-157-mix2-8noises.npz'; a,b=np.load('many-noise-mix2.npz'),np.load('many-noise-winner.npz')
assert (a['attempt']==b['attempt']).all() and (a['decision']==b['decision']).all()
np.savez_compressed(P,run=a['run'],attempt=a['attempt'],decision=a['decision'],applied=a['applied'],**{'plan mix2':a['plans'].transpose(1,0,2,3),'plan winner':b['plans'].transpose(1,0,2,3)}); print(P,np.load(P)['plan mix2'].shape)
