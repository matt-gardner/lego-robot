import json,sys
for l in open(sys.argv[1]):
    r=json.loads(l); print(r['step'],'action',r.get('action'))
    for g in [g for g in ('taught','apart','new','guard') if g in r]:
        x=r[g]; print('  ',g.ljust(7),'closes',x['closes_within_half_a_second'],'never',x['never_closes'],'early',x['too_early'],'| shift',list(x['shift_mm'].values())[:3],'| turn',list(x['turn_deg'].values())[:3])
