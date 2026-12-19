"""Bounded Linux Rust side. JSON lines over standard IO; one world, no trajectory restore."""
import hashlib,json,math,os,sys
from pathlib import Path
import numpy as np


def digest(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def emit(v):print(json.dumps(v,allow_nan=False),flush=True)


def main():
    packet=Path('/packet'); m=json.loads((packet/'manifest.json').read_text()); assert digest(packet/'episode.npz')==m['recording_sha256']=='93f9854580e6a510bb5e7721dd3c4bd4bb25ed9942d6fe033edbae15b1ef19e3'
    with np.load(packet/'episode.npz') as z:
        result=json.loads(z['result'].item()); expected={k:z[k][0] for k in ('q','links','bodies')}
    for k,v in result['env'].items():
        if v is None:os.environ.pop(k,None)
        else:os.environ[k]=v
    os.environ.update(PILE=result['pile'],ROBOT_FILE=result['robot_file']);sys.path.insert(0,'/reset-helper');import legophys,pile_pick as pp
    assert digest(pp.__file__)=='34753efc9e37187600618ab5d2f5145a7ad0d43a874f2fb18980c3d223dd5cbf' and digest(legophys._native.__file__)==m['native_sha256']=='ca0b69a5dedae1eed54a321e10eb8c156321d976acf3bacc461544941538e042'; assert digest(pp.ROBOT)==m['robot_sha256'] and digest(pp.PILE/'pile.json')==m['pile_sha256'] and legophys.CONFIG==result['legophys_config']
    w,*_=pp.build(); assert w.dt==.002 and m['target']==131; q0=w.joints();np.testing.assert_array_equal(q0,expected['q']);np.testing.assert_array_equal(w.arm_poses(),expected['links']);np.testing.assert_array_equal(w.poses(),expected['bodies'])
    limits=np.array([j['range'] for j in json.loads(pp.ROBOT.read_text())['joints']]);tick=0;last=0;ap=list(q0);w.control(ap); hist=[];peak_arm=peak_body=peak_angle=0.
    def advance(stop):
        nonlocal tick,last,peak_arm,peak_body,peak_angle
        contacts=set(); last=tick
        while tick<stop:
            w.step(1);tick+=1; q=np.array(w.joints());b=np.array(w.poses());assert np.isfinite(q).all() and np.isfinite(b).all()
            contacts.update((int(c[0]),int(c[1])) for c in w.current_arm_contacts());peak_arm=max(peak_arm,float(np.max(abs(q-q0))));peak_body=max(peak_body,float(np.max(np.linalg.norm(b[:,:3]-expected['bodies'][:,:3],axis=1))));peak_angle=max(peak_angle,float(np.max(2*np.arccos(np.clip(abs(np.sum(b[:,3:]*expected['bodies'][:,3:],axis=1)),0,1)))))
        return {'tick':tick,'q':list(w.joints()),'previous_applied':list(ap),'previous_tick':tick-1,'contacts':sorted(contacts),'target_xyz':list(w.poses()[131][:3])}
    def observed(row):return dict(row,bodies=np.asarray(w.poses()).tolist(),links=np.asarray(w.arm_poses()).tolist())
    for n in range(1,16):hist.append(advance(math.ceil(50*n/3)))
    emit(dict(kind='startup',history=hist[-4:],current=observed(hist[-1]),startup_history=hist,peak_arm_joint_change_rad=peak_arm,peak_body_translation_m=peak_body,peak_body_rotation_rad=peak_angle))
    for i in range(50):
        req=json.loads(input());assert req['from_tick']==tick and req['i']==i;rad=np.asarray(req['request_rad']);assert rad.shape==(6,) and np.all(rad>=limits[:,0]) and np.all(rad<=limits[:,1]);ap=pp.ff(w,rad);w.control(ap);row=advance(math.ceil(50*(16+i)/3));emit(dict(kind='policy',i=i,from_tick=last,current=observed(row)))
if __name__=='__main__':main()
