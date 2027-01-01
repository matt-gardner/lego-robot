"""Pairs of like pieces that lie flush side by side, in piles and states that may be taught -> work/flush/pairs.jsonl. usage: flush_pairs.py [STATES_FOLDER ...]

Like: each of the three sizes within a quarter, the told one at least 1.5 times as long as wide or 20 mm long. Beside: long sides within 8 degrees, a gap of up to 3 mm across, overlapping along the told one's long side by 40%, and in height by half.
One row a told piece; ``other`` is the one beside it."""
import hashlib,json,math,multiprocessing,sys
from collections import Counter
from pathlib import Path
import numpy as np
from so101 import arm_planner as planner
from so101.pile_state import load_pile
E=Path('/mnt/data/lego-planner-takeover')
def boxes(scene):
    out=[]
    for part,pose in zip(scene.parts,scene.poses):
        p=planner.surface_points(part); lo,hi=p.min(0),p.max(0); R=planner.rotation(np.asarray(pose[3:],float))
        out.append((R,np.asarray(pose[:3],float)+R@((lo+hi)/2),hi-lo))
    return out
def pairs(scene,box=None,only=None):
    box=box or boxes(scene); C=np.array([c for _,c,_ in box]); rows=[]
    for a,(Ra,ca,sa) in enumerate(box):
        if only is not None and a!=only: continue
        up=int(np.argmax(np.abs(Ra[2]))); flat=sorted({0,1,2}-{up},key=lambda k:-sa[k]); long,side=flat
        if sa[long]<.0155 or sa[long]<1.5*sa[side] and sa[long]<.020 or sa[side]>.034 or abs(Ra[2,up])<math.cos(math.radians(50)): continue
        for b in np.flatnonzero(np.linalg.norm(C-ca,axis=1)<.09):
            if b==a: continue
            Rb,cb,sb=box[b]; M=np.abs(Ra.T@Rb); order=M.argmax(1)
            if len(set(order))<3 or M.max(1).min()<math.cos(math.radians(8)): continue
            s=sb[order]; ratio=s/sa
            if max(ratio[side],1/ratio[side],ratio[up],1/ratio[up],ratio[long],1/ratio[long])>1.26: continue
            d=Ra.T@(cb-ca); gap=abs(d[side])-(sa[side]+s[side])/2
            if not -.0008<gap<.003: continue
            if (sa[long]+s[long])/2-abs(d[long])<.4*sa[long] or (sa[up]+s[up])/2-abs(d[up])<.5*min(sa[up],s[up]): continue
            rows.append(dict(piece=int(a),other=int(b),size_mm=[round(1e3*float(sa[k]),1) for k in (long,side,up)],other_mm=[round(1e3*float(s[k]),1) for k in (long,side,up)],gap_mm=round(1e3*float(gap),2),along_mm=round(1e3*float(d[long]),1),tilt_deg=round(math.degrees(math.acos(min(1,abs(Ra[2,up])))))))
    return rows
def one(job):
    path,state=job
    try:
        name=path.name if state is None else state.name.split('-')[0]; pile=load_pile(E/'data/piles'/name); poses=pile.poses; told=None
        if state is not None:
            with np.load(state) as f: poses,told=f['poses'].astype(float),json.loads(str(f['info']))
        scene=planner.Scene(pile.part_bytes,poses,[])
        rows=pairs(scene)
        for r in rows: r.update(pile=name,state=state and state.name,covered=int(planner.covered(scene,r['piece'])),can=None if told is None else str(r['piece']) in told['grasps'],away_mm=None if told is None else round(1e3*float(np.hypot(*scene.centre(r['piece'])[:2]))))
        return rows
    except Exception as e: return [dict(pile=path.name,error=repr(e)[:200])]
if __name__=='__main__':
    ban=set(Path('/tmp/planner/banned-any-size.txt').read_text().split()); ok=lambda n:n not in ban and int(hashlib.sha256(n.encode()).hexdigest(),16)%5
    P=[(p,None) for p in sorted((E/'data/piles').glob('pile_*')) if ok(p.name)]+[(s,s) for d in sys.argv[1:] for s in sorted(Path(d).glob('*.npz')) if ok(s.name.split('-')[0])]
    (E/'work/flush').mkdir(exist_ok=True); R=[]
    with multiprocessing.Pool(2) as pool:
        for rows in pool.imap_unordered(one,P,chunksize=8): R+=rows
    bad=[r for r in R if 'error' in r]; R=[r for r in R if 'error' not in r]
    (E/'work/flush/pairs.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in R))
    print(len(P),'piles and states; told pieces',len(R),'errors',len(bad),bad[:1]); own=[r for r in R if r['state'] is None]
    print('ordinary piles',len(own),'covered by <=3:',sum(r['covered']<=3 for r in own),'long (2x):',sum(r['size_mm'][0]>=2*r['size_mm'][1] for r in own),'in states',len(R)-len(own),'graspable there',sum(bool(r['can']) for r in R))
    print(Counter(tuple(round(x) for x in r['size_mm']) for r in R if r['covered']<=3).most_common(12))
