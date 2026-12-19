"""Stage only reviewed keyframes as planner inputs; unreviewed tracks are deliberately excluded."""
import argparse
from pathlib import Path
from so101.control_model.dense_tape import read,write,sha
from so101.control_model.simulation_dataset import EntityTrajectoryDataset


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('collection',type=Path);p.add_argument('out',type=Path);p.add_argument('--anchor',action='append',nargs=2,type=Path,required=True,metavar=('ANNOTATION','REVIEW'));a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    cat=read(a.collection/'collection.json');entries=[];ids=set()
    for ann,review in a.anchor:
        v=read(ann);r=read(review);rid=v['recording_id'];assert r['recording']==rid and r['source_frame']==v['source_frame'] and r['tick']==v['tick'] and r['annotation_sha256']==sha(ann) and r['geometry_known'] and r['visible']==v['visible'] and r['role']==v['role'];assert r['registration_receipt_sha256']==sha(review.parent/'receipt.json') and r['overlay_sha256']==sha(review.parent/'overlay.png')
        reg=read(review.parent/'receipt.json');assert reg['annotation_sha256']==sha(ann);md=cat['recordings'][rid];ids.add(rid)
        entries.append(dict(recording_sha256=md['recording_sha256'],source_frame=v['source_frame'],tick=v['tick'],latest_observation_tick=v['tick'],entities=[dict(role=v['role'],entity_id=v['entity_id'],geometry_known=True,visible=v['visible'],full_box_cxcywhr=v['full_box_cxcywhr'],evidence_sha256=sha(review),annotation_path=str(ann),review_path=str(review))]))
    snapshot=a.out/'planner-wrist.json';write(snapshot,dict(schema='causal-wrist-commands-v1',entries=entries));write(a.out/'collection.json',dict(**cat,planner_annotations_sha256=sha(snapshot),planner_source_catalog_sha256=sha(a.collection/'collection.json')))
    ds=EntityTrajectoryDataset(a.out,50,4,normalization=read(a.collection/'normalization.json'),excluded_sources=tuple(cat['validation_segments']),wrist_rgb_provider=object(),current_rgb_only=True);got=[(ds.episodes[e][1]['recording_id'],ds.episodes[e][2][f]['tick']) for e,f in ds.samples];assert len(got)==len(entries) and {rid for rid,_ in got}==ids
    write(a.out/'eligibility.json',dict(status='annotated actor-input subset only; not production admission',entries=got,source_eligible_starts=6733,distinct_recordings=len(ids),seed_families=len({ds.episodes[e][1]['scene_seed'] for e,f in ds.samples}),geometry_sha256=sha(snapshot)));print(got)
if __name__=='__main__':main()
