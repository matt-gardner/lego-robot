"""Read-only canonical inventory; never reserves a family or starts physics."""
import json,re
from pathlib import Path
import continuous_h as h


def main():
 root=h.c.D/'lego-canonical';used,evidence=h.excluded();ref=h.read(h.A)['gates'];rows=[];checked=[];target='piles-rust-v13-0615-list26'
 for f in sorted([*root.glob('*/batch_*/accepted.json'),*root.glob('*/accepted.json')]):
  a=h.read(f);seeds=[int(x['pile'].split('/')[0][5:]) for x in a['accepted']];same=a['gates']==ref
  r=dict(pool=f.relative_to(root).parts[0],batch=f.parent.name if f.parent.parent!=root else None,gate_definitions=a['gates'],accepted_numeric_ids=sorted(seeds),manifest=str(f),accepted_sha256=h.c.sha(f),accepted_count=len(seeds),gate_count=len(a['gates']),same_four_gate_definitions=same,source_native=a.get('post_accept_native_sha256'),range=[min(seeds),max(seeds)] if seeds else [],not_in_known_exclusions=sorted(set(seeds)-used));rows.append(r)
  if r['pool']==target and same:
   # verify_pile needs the candidate batch's directory; restore reference after read-only validation
   orig=h.A;h.A=f
   try:
    for x,s in zip(a['accepted'],seeds):
     if s not in used:checked.append(dict(h.verify_pile(s,x,a['post_accept_native_sha256']),family=f'list26:seed_{s:05d}'))
   finally:h.A=orig
 result=dict(recorded_utc=h.now(),kind='read_only_supply_inventory_not_a_reservation',ordinary_batch_roots_scanned=len(rows),reference_accepted_sha256=h.PIN,known_exclusion_inputs=len(evidence),inputs_checked='same numeric campaign manifests and reservations as continuous allocator; live ownership must be rechecked before claiming',exclude_new_canonical_producer=True,proposed_source=target,verified_available_candidate_count=len(checked),candidate_family_ids=[x['seed'] for x in checked],verified_candidates=checked,batches=rows)
 h.c.save(h.c.OUT/'future_supply_inventory_v2.json',result)
 print('batch manifests:',len(rows),'matching gate definitions:',sum(r['same_four_gate_definitions'] for r in rows),'fully verified dense candidate IDs:',result['candidate_family_ids'])
if __name__=='__main__':main()
