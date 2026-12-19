"""Pin a separately inspected actual live-film overlay; never infer review success from file presence."""
import argparse
from pathlib import Path
from so101.control_model.dense_tape import read,write,sha


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('annotation',type=Path);p.add_argument('registration',type=Path);p.add_argument('--assessment',required=True);a=p.parse_args();an=read(a.annotation);rp=a.registration/'receipt.json';reg=read(rp);assert reg['annotation_sha256']==sha(a.annotation) and reg['frame']==an['source_frame'] and reg['recording_id']==an['recording_id'];out=a.registration/'visual-review.json';assert not out.exists()
    write(out,dict(schema='causal-wrist-keyframe-visual-review-v1',annotation_sha256=sha(a.annotation),registration_receipt_sha256=sha(rp),overlay_sha256=sha(a.registration/'overlay.png'),reviewer='assistant visual review, not human signoff',geometry_known=True,visible=True,recording=an['recording_id'],source_frame=an['source_frame'],tick=an['tick'],role=an['role'],assessment=a.assessment,production_admission=False))
if __name__=='__main__':main()
