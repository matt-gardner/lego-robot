"""Frozen RESPONSE_SCALED_SOLVE_PLAN: ORIGINAL projected-NCP + response-energy TRF.

OFFLINE numeric oracle only. Never steps/injects a World, alters the physical
operator, adds compliance, seeds from a root or increases the256work contract.
"""
import argparse
import copy
import json
from pathlib import Path
import struct
import time
import numpy as np
import scipy
from scipy.optimize import least_squares
from analyze_mixed_transition import decode,constraint,cones
from mixed_projection_jacobian import original_map,jacobian

TOL=1e-6


def encoded(values):
    return ['f64:'+struct.pack('>d',float(v)).hex() for v in values]


class FrozenProblem:
    def __init__(self,packet):
        packet=decode(copy.deepcopy(packet))
        assert packet['matrix_storage']=='column_major' and packet['pile_rows']==0
        self.rows=packet['rows']
        assert self.rows and len({r['slot'][1] for r in self.rows})==1
        self.body_id=self.rows[0]['slot'][1]
        assert self.body_id>0 and all(r['slot'][0]>=4 for r in self.rows)
        # Cohort has no eligible original paired-squeeze direction: all actual
        # rows share a link (or there is just one). Native check remains final.
        assert len({r['slot'][0] for r in self.rows if r['approach_speed'][0]==0})<=1
        self.body=packet['bodies'][self.body_id]
        self.inertia=np.asarray(self.body['inverse_inertia']).reshape((3,3),order='F')
        self.full_h=[];self.full_b=[];hs=[];bs=[];old=[];self.offsets=[];offset=0
        for row in self.rows:
            h,b=constraint(row,self.body)
            self.full_h.append(h);self.full_b.append(b);self.offsets.append(offset)
            if row['approach_speed'][0]>0:
                d=np.r_[row['normal'],[0.,0.,0.]][:,None]
                hs.append(d.T@h);bs.append(b@d);old.append(row['normal']@row['impulse']);offset+=1
            else:
                hs.append(h);bs.append(b);old.extend(np.r_[row['impulse'],row['torque']]);offset+=6
        self.h=np.vstack(hs);self.b=np.column_stack(bs);self.a=self.h@self.b
        self.p0=np.asarray(old)
        self.u0=np.array(self.body['velocity']+self.body['spin']+packet['dq'])
        self.free=self.u0-self.b@self.p0
        self.free_relative=self.h@self.free

    def value(self,p):
        result=original_map(p,self.rows,self.offsets,self.a,self.free_relative,self.inertia)
        if not np.isfinite(result).all():raise ValueError('nonfinite original map; no replacement physics')
        return result

    def derivative(self,p):
        result=jacobian(p,self.rows,self.offsets,self.a,self.free_relative,self.inertia)
        if not np.isfinite(result).all():raise ValueError('nonfinite original Jacobian')
        return result

    def unpack(self,p):
        return [(row['normal']*p[offset],np.zeros(3)) if row['approach_speed'][0]>0 else
                (p[offset:offset+3],p[offset+3:offset+6]) for row,offset in zip(self.rows,self.offsets)]

    def raw_norm(self,f):
        norms=[]
        for row,offset in zip(self.rows,self.offsets):
            norms.extend([abs(f[offset])] if row['approach_speed'][0]>0 else
                [np.linalg.norm(f[offset:offset+3]),np.linalg.norm(f[offset+3:offset+6])])
        return float(max(norms))

    def cone_check(self,p):
        records=[];excess=0.;magnitude=0.
        for row,(impulse,torque) in zip(self.rows,self.unpack(p)):
            c=cones(row,np.r_[impulse,torque]);records.append(c)
            excess=max(excess,-c['load'],c['tangent_excess'],c['rolling_excess'],c['twisting_excess'])
            if row['approach_speed'][0]>0:
                excess=max(excess,np.linalg.norm(impulse-row['normal']*c['load']),np.linalg.norm(torque))
            magnitude+=np.linalg.norm(impulse)+np.linalg.norm(torque)
        return float(excess),float(64*np.finfo(float).eps*(1+magnitude)),records

    def sequential_sweep_norm(self,p):
        # Prediction ONLY; its updated state is never returned as an iterate.
        # Exactly the existing scalar-row update order, no repair sweeps.
        u=self.free+self.b@p
        impulses=[(a.copy(),b.copy()) for a,b in self.unpack(p)]
        maximum=0.
        for row,h,b,(impulse,torque) in zip(self.rows,self.full_h,self.full_b,impulses):
            n=row['normal'];v=(h@u)[:3];load=n@impulse;kn=n@row['k']@n
            next_load=max(0.,load-(n@v+row['approach_speed'][0])/kn)
            trial=impulse-(v+row['k']@n*(next_load-load))/(np.trace(row['k'])-kn)
            tangent=trial-n*(n@trial);length=np.linalg.norm(tangent)
            if row['approach_speed'][0]>0:tangent*=0
            elif length>next_load:tangent*=next_load/length
            dp=n*next_load+tangent-impulse
            u=u+b@np.r_[dp,np.zeros(3)];maximum=max(maximum,float(np.linalg.norm(dp)))
            if row['approach_speed'][0]==0:
                spin=(h@u)[3:]
                response=self.inertia+row['angular']@row['spin_response'].T
                trial=torque-spin/np.trace(response);axial=n@trial
                rolling=trial-n*axial;length=np.linalg.norm(rolling)
                if length>.5*next_load:rolling*=.5*next_load/length
                dt=n*np.clip(axial,-5*next_load,5*next_load)+rolling-torque
                u=u+b@np.r_[np.zeros(3),dt];maximum=max(maximum,float(np.linalg.norm(dt)))
        return maximum

    def basis(self):
        diagonal=np.diag(self.a)
        if not (np.isfinite(diagonal).all() and (diagonal>0).all()):
            raise ValueError('nonpositive/nonfinite original response diagonal')
        d=np.sqrt(diagonal);c=self.a/d[:,None]/d[None,:]
        symmetric=(c+c.T)*.5
        values,q=np.linalg.eigh(symmetric) # ONE response-basis factorization.
        tau=64*len(values)*np.finfo(float).eps*max(1.,float(np.max(np.abs(values))))
        if values.min() < -tau:raise ValueError('original response has significant negative spectrum')
        eta=np.ones_like(values);positive=values>tau;eta[positive]=1/np.sqrt(values[positive])
        t=(q*eta[None,:])/d[:,None]
        w=eta[:,None]*q.T*d[None,:]
        inverse=(q.T*d[None,:])/eta[:,None]
        y0=inverse@self.p0
        roundtrip=float(np.max(np.abs(t@y0-self.p0)))
        bound=512*np.finfo(float).eps*(1+float(np.max(np.abs(self.p0))))
        if roundtrip>bound:raise ValueError('response coordinate roundtrip lost current state')
        evidence=dict(eigenvalues=values.tolist(),rank_label_threshold=tau,
            positive_response_modes=int(positive.sum()),retained_coordinate_count=len(values),
            all_coordinates_retained=True,no_physical_operator_replacement=True,
            normalized_reciprocity_error=float(np.max(np.abs(c-c.T))),
            eigendecomposition_error=float(np.max(np.abs(symmetric-(q*values[None,:])@q.T))),
            inverse_coordinate_error=float(np.max(np.abs(inverse@t-np.eye(len(values))))),
            current_impulse_roundtrip_error=roundtrip,current_impulse_roundtrip_bound=bound)
        return t,w,y0,evidence


class WorkLimit(Exception):pass
class QualifiedRoot(Exception):
    def __init__(self,p,f,prediction):self.p=p.copy();self.f=f.copy();self.prediction=prediction


def solve(packet,output,source='numeric packet'):
    start=time.monotonic();problem=FrozenProblem(packet)
    counts=dict(input_map=1,response_basis=0,residual=0,jacobian=0,predicted_sweep=0,final_original_check=0,
                actual_native_first_sweep_reserved=1)
    def charge(kind):
        search=sum(counts[k] for k in ('residual','jacobian','predicted_sweep'))
        if search>=252:raise WorkLimit('frozen252 search units exhausted; no restart/fallback')
        counts[kind]+=1
    initial=problem.value(problem.p0);initial_norm=problem.raw_norm(initial)
    best=dict(p=problem.p0.copy(),f=initial.copy(),cost=float('inf'))
    found=None;basis_evidence=None;optimizer_message=None;status='unqualified'
    initial_excess,initial_roundoff,_=problem.cone_check(problem.p0)
    if initial_norm<=TOL and initial_excess<=initial_roundoff:
        charge('predicted_sweep');prediction=problem.sequential_sweep_norm(problem.p0)
        if prediction<=TOL:found=QualifiedRoot(problem.p0,initial,prediction);status='original_noop'
    if found is None:
        counts['response_basis']=1
        t,w,y0,basis_evidence=problem.basis()
        def residual(y):
            charge('residual');p=t@y;f=problem.value(p);r=w@f
            cost=float(r@r)
            if cost<best['cost']:best.update(p=p.copy(),f=f.copy(),cost=cost)
            if problem.raw_norm(f)<=TOL:
                excess,roundoff,_=problem.cone_check(p)
                if excess<=roundoff:
                    charge('predicted_sweep');prediction=problem.sequential_sweep_norm(p)
                    if prediction<=TOL:raise QualifiedRoot(p,f,prediction)
            return r
        def derivative(y):
            charge('jacobian');return w@problem.derivative(t@y)@t
        try:
            result=least_squares(residual,y0,jac=derivative,method='trf',tr_solver='exact',x_scale=1.,
                max_nfev=252,ftol=1e-14,xtol=1e-14,gtol=1e-14)
            optimizer_message=result.message;status='optimizer_stopped_without_qualified_root'
        except QualifiedRoot as root:
            found=root;status='qualified_original_candidate'
        except WorkLimit as error:
            optimizer_message=str(error);status='work_limit_rejected'
    chosen=found.p if found is not None else best['p']
    counts['final_original_check']=1
    final=problem.value(chosen);raw=problem.raw_norm(final)
    excess,roundoff,cone_rows=problem.cone_check(chosen)
    total=sum(counts.values());assert total<=256
    accepted=bool(found is not None and raw<=TOL and excess<=roundoff and found.prediction<=TOL)
    report=dict(schema='response-scaled-original-ncp-v1',source=source,status=status,
        scipy_version=scipy.__version__,numpy_version=np.__version__,current_state_only_start=True,
        initial_original_map_norm=initial_norm,final_raw_per_row_native_norm_max=raw,
        actual_row_update_norm_acceptance=bool(raw<=TOL),original_cone_excess=excess,cone_roundoff_bound=roundoff,
        original_cones=cone_rows,predicted_one_original_sweep=found.prediction if found else None,
        qualified_before_actual_native_check=accepted,native_first_sweep_checked=False,
        no_world_injection_or_task_success_claim=True,optimizer_message=optimizer_message,
        response_basis=basis_evidence,work_counts=counts,total_work_with_native_check_reserved=total,
        total_work_ceiling=256,trial_impulses=chosen.tolist(),
        trial_generalized_velocity=(problem.free+problem.b@chosen).tolist(),wall_s=time.monotonic()-start)
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    witness=None
    if accepted:
        witness=dict(schema='original-mixed-root-numeric-witness-v1',impulses=encoded(chosen),
            generalized_velocity=encoded(problem.free+problem.b@chosen),runtime_snapshot=False,
            native_first_sweep_verified=False,actual_native_check_must_pass=True)
        output.with_name(output.stem+'-witness.json').write_text(json.dumps(witness,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('trial_impulses','trial_generalized_velocity','original_cones')}),flush=True)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('packet',type=Path);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();solve(json.loads(a.packet.read_text()),a.output,str(a.packet))
