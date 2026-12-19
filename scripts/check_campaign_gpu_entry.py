"""Read-only qualification check. Never makes a new use decision or changes a trainer/renderer admission pin."""
import argparse
from pathlib import Path
from so101.control_model.dense_render_request import Admission
from so101.control_model.dense_tape import read,sha,write
from so101.episode_storage import require_training_admission,EpisodeNotAdmitted


def main():
    p=argparse.ArgumentParser();p.add_argument('catalog',type=Path);p.add_argument('parent',type=Path);p.add_argument('out',type=Path);a=p.parse_args();c=read(a.catalog/'collection.json');explicit={}
    for ep in c['train_segments']:
        try:require_training_admission([ep])
        except EpisodeNotAdmitted as exc:explicit[ep]=str(exc)
    try:Admission(a.catalog/'collection.json')
    except ValueError as exc:result={'accepted':False,'exception':type(exc).__name__,'reason':str(exc)}
    else:result={'accepted':True}
    prior=read(a.parent/'checkpoint_receipt.json');h=prior['training_state_sha256'];assert sha(a.parent/'verified_dense_states'/(h+'.pt'))==h
    record=dict(checked_catalog_sha256=sha(a.catalog/'collection.json'),qualification=c.get('qualification'),producer=result,staging_receipt_present=(a.catalog/'staging-receipt.json').is_file(),explicit_episode_level_withholdings=explicit,verified_weights_parent=dict(step=prior['step'],sha256=h),requires_new_optimizer=True,launched=False);write(a.out,record);print(record)
if __name__=='__main__':main()
