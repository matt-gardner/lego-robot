'use strict';
const byId=id=>document.getElementById(id);
const fmt=(x,n=3)=>Number.isFinite(x)?x.toFixed(n):'—';
function node(tag,text){const n=document.createElement(tag);n.textContent=text;return n;}
function table(id,headers,rows){const t=document.createElement('table');for(const [i,row] of [headers,...rows].entries()){const tr=t.insertRow();for(const value of row)tr.append(node(i?'td':'th',value??'—'));}byId(id).replaceChildren(t);}
async function refresh(){
  try {
    const res=await fetch(`${document.documentElement.dataset.basePath}/api/live-training`,{cache:'no-store'});
    if(!res.ok)throw Error(res.status);
    const d=await res.json();
    if(!d.run){byId('run-state').textContent='No entity trainer has published a heartbeat.';return;}
    const s=d.steps.at(-1)||{}, history=d.validation_history||[];
    byId('run-state').textContent=`${d.state} · ${d.run} · heartbeat ${d.heartbeat?new Date(d.heartbeat*1000).toLocaleTimeString():'unavailable'}`;
    byId('numbers').replaceChildren(...[['Optimizer step',s.step],['Verified saved step',d.saved_step],['Latest training loss',fmt(s.loss)],['Update time',`${fmt(s.wall_s,1)} s`]].map(([label,v])=>{const box=node('div',label);box.append(node('strong',v??'—'));return box;}));
    window.updateLiveTrainingCharts(d.run,d.steps,history);
    byId('coverage').textContent=d.eligible_windows?`Batch size ${d.batch_size??'—'}. ${s.samples_seen??0} window exposures across ${d.eligible_windows} eligible starts: ${fmt(s.epochs,3)} exposure-equivalent epochs. Each example uses one current wrist image and four motion observations.`:'Eligible window count not yet published.';
    table('updates',['Step','Ready examples at request','Recording','Tick','Loss','Gradient norm','Wall s','Data preparation s'],d.steps.slice(-8).reverse().map(s=>[s.step,s.ready_examples,s.row,s.tick,fmt(s.loss),fmt(s.gradient_l2_preclip,2),fmt(s.wall_s,2),fmt(s.data_s,2)]));
    if(history.length)table('val-cost',['Step','Set · recordings / windows','Mean loss','Arm error, degrees (lowest is kept)','Degrees by command','Loss score','Original 21','Action loss by command','Validation s','Training s','Train steps','Validation share'],history.slice(-24).reverse().map(v=>[v.step,`${String(v.set_id).slice(0,12)} · ${v.n_trajectories} / ${v.n_poses}`,fmt(v.mean_loss,4),fmt(v.action_error?.arm_degrees,2),Object.entries(v.action_error?.by_command||{}).map(([c,m])=>`${c} ${fmt(m.arm_degrees,1)}`).join(' · ')||'—',fmt(v.score??v.components?.action_loss,4),fmt(v.groups?.original?.components.action_loss,4),Object.entries(v.by_command||{}).map(([c,m])=>`${c} ${fmt(m.action_loss,3)} (${m.n})`).join(' · ')||'—',fmt(v.validation_wall_s,2),fmt(v.train_wall_s,2),v.n_train_steps,v.n_train_steps>0&&Number.isFinite(v.validation_wall_s)&&Number.isFinite(v.train_wall_s)&&v.validation_wall_s+v.train_wall_s>0?`${fmt(100*v.validation_wall_s/(v.validation_wall_s+v.train_wall_s),1)}%`:'—']));
    else byId('val-cost').textContent=d.state==='evaluating'?'Evaluation in progress — no completed entity validation score yet.':'No completed entity validation score yet.';
  }catch(e){byId('run-state').textContent=`Could not refresh training metrics (${e.message}). Displayed values may be stale.`;}
  finally{setTimeout(refresh,20000);}
}refresh();
