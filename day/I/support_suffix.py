"""Summarize only the last contiguous post-withdrawal rest from original per-tick signed native impulses."""
from collect import *
def measure(d):
 f=d/'terminal_rest_support.json';
 if f.is_file():return json.loads(f.read_text())
 led=json.loads((d/'target_release_support_ledger.json').read_text());m=json.loads((d/'manifest.json').read_text());assert led['bit_exact_reference_sha256']==m['recording_sha256']
 with np.load(d/'episode.npz') as z:ph=z['tick_phase'];N=len(ph);dt=m['result']['dt'];assert ph[-1]=='rest';start=max(i for i,v in enumerate(ph,1) if v!='rest')+1
 rows=[x for x in led['rows'] if x['tick']>=start];assert [s['tick'] for s in rows]==list(range(start,N+1)) and all(s['phase']=='rest' for s in rows);mg=led['target_weight_N'];v=np.array([s['vertical_impulses_Ns'].get('static',0.) for s in rows]);non=np.array([sum(abs(f) for k,f in s['vertical_impulses_Ns'].items() if k!='static') for s in rows]);partners={k:float(sum(s['partners'].get(k,0.) for s in rows)) for k in {x for s in rows for x in s['partners']}};out=dict(diagnostic_only=True,original_gates_unchanged=True,source_sha256=m['recording_sha256'],first_completed_tick=start,last_completed_tick=N,post_withdrawal_rest_ticks=len(rows),duration_s=len(rows)*dt,target_weight_N=mg,ticks_with_upward_static_impulse=int(np.sum(v>0)),mean_static_upward_force_N=float(v.mean()/dt),mean_static_fraction_of_weight=float(v.mean()/dt/mg),min_static_fraction_of_weight=float(v.min()/dt/mg),max_abs_nonstatic_force_N=float(non.max()/dt),integrated_vertical_impulse_by_partner_Ns=partners);save(f,out);return out
if __name__=='__main__':print(measure(Path(sys.argv[1])))
