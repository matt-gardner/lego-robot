import json,sys
for l in open(sys.argv[1]):
    r=json.loads(l); o=r['ordinary']; h=r['hand right']; print(r['step'],f"{r['share']:.2f} lr {r['rate']:.0e} turn-loss {r['loss'].get('turn','-')} | ord {o['all']} g {o['grasp']} pl {o['place']} pu {o['push']} v {o['view']} | closes {h['closes']} roll {h['roll']} >10: {h['over10']} | unseen {r['unseen']['follows']} s {r['unseen']['slope']} r {r['unseen']['right']} | val {r['validation']['follows']} s {r['validation']['slope']} r {r['validation']['right']}")
