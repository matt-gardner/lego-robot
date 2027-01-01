"""The last finished update, short. usage: last_row.py [WAIT-FOR-UPDATE]   waits until that update is in the log (at most 9 min)"""
import json,os,sys,time
f=os.environ['LEGO_ROOT']+'/outputs/rl-sft-2/log.jsonl'; want=int(sys.argv[1]) if len(sys.argv)>1 else 0; end=time.time()+550
while True:
    r=json.loads(open(f).readlines()[-1])
    if r['update']>=want or time.time()>end: break
    time.sleep(4)
p=lambda d: d and (d['closes_on_time'],d['turn_share'],d['hardly_turns'])
print(dict(update=r['update'],success=r['success'],kinds=r['kinds'],withdrawn=len(r.get('withdrawn',[])),lost=r['lost'],applied=r['applied'],change=round(r['change_mean'],3),outside=round(r['ratio_outside_clip'],3),after_rl=p(r.get('panel_after_rl')),panel=p(r['panel']),mean=p(r.get('panel_mean')),own_most=r.get('one_own_correction_drawn_at_most'),play_s=r['play_s']['all'],learn_s=r['learn_s'],lessons_s=r['burst']['took_s'],waited=r['burst']['waited_for_pictures_s'],cycle_s=r['update_s'],swap_out=r['swapped_out_gb'],graphics=r['graphics_held_gb'],footprint=r.get('footprint_gb')))
