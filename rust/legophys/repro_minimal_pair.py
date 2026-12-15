import json,sys,pathlib,legophys as l
m=json.load(open(sys.argv[1])); d=pathlib.Path(m['pile_dir']); pieces=d.parent/'pieces'
E=sorted(m['entries'],key=lambda e:e['spawn_time_s']); print([(e['part_id'],e['spawn_time_s'],[round(x,4) for x in e['spawn_xyz_m']]) for e in E])
t=lambda e:(pieces/f"{e['part_id']}.json").read_text()
w=l.World.from_catalog_part(t(E[0]),xyz=E[0]['spawn_xyz_m'],wxyz=E[0]['spawn_wxyz'])
w.step(round((E[1]['spawn_time_s']-w.time)/w.dt))
print('baseplate before spawn', [round(x,5) for x in w.poses()[0]], 'v', [round(x,4) for x in w.velocities()[0]])
w.add_catalog_part(t(E[1]),E[1]['spawn_xyz_m'],E[1]['spawn_wxyz'])
for k in range(60):
    w.step(5)
    o=max([-g for a,b,g in w.current_contacts() if (a,b)==(1,2)],default=0)*1e3
    if k%3==0 or o>0.05: print(round(w.time,3),'ov',round(o,3),'B',[round(x,5) for x in w.poses()[1][:3]],'vB',[round(x,3) for x in w.velocities()[1]], 'A v',[round(x,4) for x in w.velocities()[0]])
