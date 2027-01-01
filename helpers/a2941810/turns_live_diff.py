import turns_live as t, json, numpy as np, os
def main():
    s=json.loads((t.ROOT/'outputs/turn-mix-7/training/averaged/metadata.json').read_text())['normalization']
    every,keys,pic=t.rows(),json.loads((t.W/'mix-live/keys.json').read_text()),np.load(t.W/'mix-live/images.npy',mmap_mode='r')
    rng=np.random.default_rng(5); some=[]
    by={}
    for n in keys: by.setdefault((every[int(n)]['scene'].split(' ')[0],every[int(n)]['group'],'tick' in every[int(n)]),[]).append(int(n))
    for k,v in sorted(by.items()): some+=[(k,int(x)) for x in rng.permutation(v)[:8]]
    live=t.batches(s)
    try:
        out={}
        for (k,n),p in zip(some,live.packets([keys[str(n)] for _,n in some])):
            r,x=every[n],p['sample']; d=np.abs(np.asarray(x['images']).astype(int)-pic[n].astype(int)).mean()
            hs=np.abs(np.asarray(x['history_state'])-r['sample']['history_state']).max(1).round(2); ha=np.abs(np.asarray(x['history_action'])-r['sample']['history_action']).max(1).round(2)
            out.setdefault(k,[]).append((round(float(d),2),hs.tolist(),ha.tolist(),r['pile'],keys[str(n)].split(':')[1]))
    finally: live.close()
    for k,v in out.items(): print(k,len(by[k]),'pictures',[x[0] for x in v],'| worst',max(v)[1:])
if __name__ == '__main__':
    main()
