"""Append-only terminal contiguous rest measurement; the prefix may have its own earlier 'rest'."""
from collect import *
def measure(d):
 f=d/'terminal_rest_interval.json'
 if f.is_file():return json.loads(f.read_text())
 with np.load(d/'episode.npz') as z:
  phase=z['phase'];times=z['t'];T=int(z['target']);assert phase[-1]=='rest';idx=len(phase)-1
  while idx and phase[idx-1]=='rest':idx-=1
  poses=z['bodies'][idx:,T];dp=np.linalg.norm(np.diff(poses[:,:3],axis=0),axis=1)*1e3;q=poses[:,3:];dots=(q[:-1]*q[1:]).sum(axis=1)/np.linalg.norm(q[:-1],axis=1)/np.linalg.norm(q[1:],axis=1);rot=np.rad2deg(2*np.arccos(np.clip(abs(dots),0,1)));res=dict(first_s=float(times[idx]),last_s=float(times[-1]),frames=len(poses),terminal_path_mm=float(dp.sum()),terminal_rotation_path_deg=float(rot.sum()),earlier_disjoint_rest_frames=int((phase[:idx]=='rest').sum()),terminal_net_mm=float(np.linalg.norm(poses[-1,:3]-poses[0,:3])*1e3),note='Only observations after final withdrawal. Does not change original behavior, cold overlap, or energy verdict.');save(f,res);return res
if __name__=='__main__':print(measure(Path(sys.argv[1])))
