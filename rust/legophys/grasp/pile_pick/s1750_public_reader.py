"""Read one causal instant from a frozen public actor packet. No access to labels,
outcomes, manifests, simulator poses, or current/future actions. Clip arrays are
storage containers; only one state, a past control, and the most recent image leave at a time.
"""
from pathlib import Path
import json
import numpy as np
from PIL import Image

class CausalPublicExample:
    def __init__(self, public_dir):
        p=Path(public_dir);assert p.is_dir(); self.command=json.loads((p/'public_command.json').read_text());self.binding=json.loads((p/'source_binding.json').read_text());self.source=np.array(Image.open(p/'public_source.png').convert('RGB'))
        with np.load(p/'inputs.npz',allow_pickle=False) as d:
            assert set(d.files)=={'rgb_wrist','joints_rad','obs_time_s'};self.rgb=d['rgb_wrist'];self.obs_time=d['obs_time_s']
        with np.load(p/'native_causal.npz',allow_pickle=False) as d:
            assert set(d.files)=={'joint_q_rad','joint_qdot_rad_s','previous_applied_joint_setpoints_rad','has_previous_applied','previous_control_index','obs_to_tick','dt_s'}
            self.q=d['joint_q_rad'];self.dq=d['joint_qdot_rad_s'];self.prev=d['previous_applied_joint_setpoints_rad'];self.present=d['has_previous_applied'];self.ticks=d['obs_to_tick'];self.dt=float(d['dt_s']); assert np.array_equal(d['previous_control_index'],np.arange(len(self.q))-1)
    def at(self,k):
        if not isinstance(k,(int,np.integer)) or not 0<=k<len(self.q):raise IndexError(k)
        j=int(np.searchsorted(self.ticks,k,side='right')-1); assert j>=0 and self.ticks[j]<=k and (j+1==len(self.ticks) or self.ticks[j+1]>k)
        return {'wrist_rgb':self.rgb[j].copy(),'wrist_time_s':float(self.obs_time[j]),'joint_q_rad':self.q[k].copy(),'joint_qdot_rad_s':self.dq[k].copy(),'state_time_s':k*self.dt,'previous_applied_joint_setpoint_rad':self.prev[k].copy() if self.present[k] else None,'source_rgb':self.source.copy(),'public_command':self.command,'source_binding':self.binding}
