import json,os,sys
T=os.environ['LEGO_ROOT']+'/outputs/big-run-from-mask/training/'
l=json.load(open(T+'sft_training.json')); f=json.load(open(T+'start_scores.json'))
print(l.get('status'),l.get('stopped_because'),l['steps'][-1]['step'])
for n,h in [('G',f)]+[('average',h) for h in l.get('validation_of_average',[])]:
    a=h['action_error']; print(n,h['step'],round(a['arm_degrees'],3),{k:round(x['arm_degrees'],3) for k,x in a['by_command'].items()},'change/step',round(a['change_per_step'],3),'action',round(h['components']['action_loss'],4),'depth',round(h['components']['depth_loss'],5))
