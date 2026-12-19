"""Read-only pre-action census of unopened H-continuous list26r2 reservations; no simulation."""
import collections,json
import continuous_h as h


def main():
    a, entries = h.selected_entries(); totals=collections.Counter(); blocks={}
    for f in sorted(h.c.OUT.glob('block-*.json')):
        b=h.read(f)
        if b['accepted_sha256'] != h.PIN: continue
        rows=[]
        for j,s in enumerate(b['seeds']):
            if any(h.c.OUT.glob(f'H-c{f.stem[-3:]}-{s}-*')): continue
            p=h.A.parent/entries[s]['pile']; periodic=j%5==4
            ranks=h.c.one(0,j,s,p,entries[s],h.PIN,'grasp','dryrun','upright',True)
            if ranks is None: raise RuntimeError('rank-only probe name collided')
            selected='scheduled_push' if periodic else ('grasp' if ranks else 'fallback_push'); totals[selected]+=1
            rec={'seed':s,'upright_target_count':len(ranks),'planned_first_command':selected}
            if ranks and not periodic:
                i=sorted(ranks)[0][1];rec.update(target_index=i,target_part=h.read(p/'pile.json')['plan'][i]['part_id'])
            rows.append(rec)
        blocks[f.stem]=rows
    print(json.dumps({'scope':'unopened reserved families, geometry forecast only; no physical success implied','counts':totals,'blocks':blocks},indent=2))

if __name__=='__main__':main()
