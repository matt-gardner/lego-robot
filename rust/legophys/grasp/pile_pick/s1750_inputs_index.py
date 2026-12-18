"""Index only the four preselected s1750 exports; report incomplete rows, never admission."""
import json,os,shutil
from pathlib import Path
root=Path(os.environ['O'])/'input-examples-v1'; rows={}
for key in ('view','grasp','push','place'):
    row=root/key;r=row/'EXPORT_RECEIPT.json';m=json.loads((row/'private'/'manifest.json').read_text()); complete=r.is_file();entry=dict(complete=complete,review_only=m['review_only'],physical_flags=m['reasons'],actor_dir=key+'/public/',supervision_dir=key+'/supervision/',source_sha256=m['source_sha256'],split_group=m['split_group'],trained=False,admitted=False)
    if complete:
        data=json.loads(r.read_text());entry.update(receipt=key+'/EXPORT_RECEIPT.json',frames=data['frames'],controls=data['native_control_count'],states=data['measured_state_count'],target_binding_pixels=data['source_visible_target_pixels'],source_click_xy=data['source_target_click_xy'],terminal_next_action_count=data['terminal_action_interval_ticks'],visual_s=data['visual_wall_s'],native_replay_s=data['state_replay_wall_s'],public_reader_checked=data['public_reader_smoke_checked'],typed_command_parsed=data['typed_BaseCommand_parse'],trainer_load_tested=False)
    else:entry.update(state_finished=(row/'private/state_receipt.json').is_file(),visual_finished=(row/'private/visual_receipt.json').is_file())
    rows[key]=entry
out=dict(schema='s1750-causal-example-index-v1',n_complete=sum(x['complete'] for x in rows.values()),n_selected=4,rows=rows,split=None,training=False,admission=False);tmp=root/'INDEX.json.tmp';tmp.write_text(json.dumps(out,indent=2)+'\n');tmp.replace(root/'INDEX.json');shutil.copyfile(Path(__file__).with_name('S1750_INPUT_EXAMPLES.md'),root/'README.md');print(json.dumps(out))
