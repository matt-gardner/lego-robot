const {test} = require("node:test");
const assert = require("node:assert/strict");
const {wilson,aggregate,groupPiles,targetBox,compareBuckets} = require("../src/so101/dashboard/buckets.js");
const vm = require("node:vm");
const fs = require("node:fs");
test("summary counts and charts survive lazy detail, retry and provenance search",async()=>{
  class Element {
    constructor(){this.children=[];this.value="";this.listeners={};this.textContent="";}
    append(...children){this.children.push(...children);}
    replaceChildren(...children){this.children=children;}
    setAttribute(key,value){this[key]=value;}
    addEventListener(key,fn){this.listeners[key]=fn;}
    showModal(){this.open=true;}
    close(){this.open=false;}
  }
  const elements=new Map(),calls=[];
  const document={
    getElementById(id){if(!elements.has(id))elements.set(id,new Element());return elements.get(id);},
    createElement(){return new Element();},createElementNS(){return new Element();},
  };
  const pile={id:"pile_0001",scene_id:"scene",tags:{piece_count:3},
    image_kind:"admitted-pile-camera",piece_count:3,detail_available:true,
    initial_images:[{sha256:"digest",renderer:"camera"}]};
  const row={id:"task",bucket:"current:3-pieces",task:"grasp",source:{scene_id:"scene"},
    tags:{scene:{piece_count:3}},problem_count:200,measured_problem_count:2,
    groups:[{assistance:0,attempts:4,successes:2},{assistance:0,attempts:4,successes:4}]};
  const payload={view:"summary",manifest:{snapshot_id:"snapshot"},
    problems:{buckets:[],problems:[row]},admitted_piles:[pile],calibration:{groups:[]}};
  let fail=true;
  const fetch=async url=>{
    calls.push(url);
    if(url.endsWith("/publication")) {
      return {ok:true,json:async()=>({manifest:{provenance:"original receipt"},distance_pilots:[{id:"pilot"}]})};
    }
    if(url.includes("/pile?")) {
      if(fail)return {ok:false,status:400,json:async()=>({error:"detail failure"})};
      return {ok:true,json:async()=>({...pile,piece_image_width:320,piece_image_height:240,
        pieces:[{id:"piece",entity_id:"brick",position_m:[.1,.2,.3],target_bbox_xyxy:[1,2,3,4]}]})};
    }
    if(url.includes("&search="))return {ok:true,json:async()=>({...payload,
      problems:{buckets:[],problems:[{...row,problem_count:1,measured_problem_count:1}]}})};
    return {ok:true,json:async()=>payload};
  };
  vm.runInNewContext(fs.readFileSync(require.resolve("../src/so101/dashboard/buckets.js"),"utf8"),
    {document,localStorage:{getItem:()=>null,setItem:()=>{}},fetch,console});
  await new Promise(resolve=>setImmediate(resolve));
  assert.deepEqual(calls,["api/buckets?view=summary"]);
  const publication=elements.get("populations").children[1];
  publication.open=true;
  await publication.listeners.toggle();
  assert.match(publication.children[1].children[0].textContent,/original receipt/);
  await publication.listeners.toggle();
  assert.equal(calls.filter(url=>url.endsWith("/publication")).length,1);
  assert.match(elements.get("count").textContent,/200 matching problems in 1 piles/);
  const overview=elements.get("populations").children[0].children[1];
  assert.equal(overview.children[1].textContent,"200");
  assert.ok(overview.children[3].children.some(e=>e.textContent==="grasp: 2/200 problems · 8 rollouts"));
  assert.match(overview.children[4].textContent,/3 pieces/);
  const button=elements.get("problems").children[0].children[1].children[0].children[0];
  await button.listeners.click();
  assert.equal(elements.get("pile-dialog").open,true);
  assert.match(elements.get("pile-tasks").children[0].children[0].textContent,/detail failure/);
  fail=false;
  await button.listeners.click();
  const content=elements.get("pile-tasks").children[0];
  assert.equal(content.children[2].children[0].textContent,"brick");
  await button.listeners.click();
  assert.equal(calls.filter(url=>url.includes("/pile?")).length,2);
  elements.get("search").value="hidden provenance";
  elements.get("search").listeners.input();
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(calls.at(-1),"api/buckets?view=summary&search=hidden%20provenance");
  assert.match(elements.get("count").textContent,/1 matching problems/);
});
test("four successes do not imply certain success or calibration",()=>{
  const ci=wilson(4,4);
  assert.ok(ci[0]<0.52 && ci[0]>0.50);
  assert.ok(ci[1]<=1);
  assert.equal(wilson(0,0),null);
});
test("target boxes are image-bound measurements, never guessed",()=>{
  assert.deepEqual(targetBox({width:320,height:240,target_bbox_xyxy:[12,20,100,150]}),[12,20,100,150]);
  assert.equal(targetBox({width:320,height:240,target_bbox_status:"not_visible"}),null);
  assert.throws(()=>targetBox({width:320,height:240,target_bbox_xyxy:[0,0,500,50]}),/Invalid/);
});
test("mixed group yield differs from pooled half-success",()=>{
  const cells=aggregate([
    {assistance:0,successes:4,attempts:4},
    {assistance:0,successes:0,attempts:4},
    {assistance:0.5,successes:2,trajectories:[{},{},{},{}]},
    {assistance:0,successes:8,attempts:4},
  ]);
  assert.equal(cells[0].n,8);
  assert.equal(cells[0].mixed,0);
  assert.equal(cells[1].mixed,1);
});
test("hierarchy groups target tasks by exact scene within each bucket",()=>{
  assert.deepEqual(["current:40-pieces","current:5-pieces","current:20-pieces","current:3-pieces","current:8-pieces","current:30-pieces"].sort(compareBuckets),
    ["current:3-pieces","current:5-pieces","current:8-pieces","current:20-pieces","current:30-pieces","current:40-pieces"]);
  const grouped=groupPiles([
    {id:"a",bucket:"native3",source:{scene_id:"pile1"}},
    {id:"b",bucket:"native3",source:{scene_id:"pile1"}},
    {id:"c",bucket:"native3",source:{scene_id:"pile2"}},
    {id:"d",bucket:"native5",source:{scene_id:"pile1"}},
  ]);
  assert.equal(grouped.length,2);
  assert.equal(grouped[0].piles.length,2);
  assert.deepEqual(grouped[0].piles[0].tasks.map(p=>p.id),["a","b"]);
  assert.equal(grouped[1].piles[0].tasks[0].id,"d");
});
test("piece cards overlay pile-camera coordinates without task images and retain measurement charts",async()=>{
  class Element {
    constructor(){this.children=[];this.value="";this.listeners={};this.textContent="";}
    append(...children){this.children.push(...children);}
    replaceChildren(...children){this.children=children;}
    setAttribute(key,value){this[key]=value;}
    addEventListener(key,fn){this.listeners[key]=fn;}
    showModal(){this.open=true;}
    close(){this.open=false;}
  }
  const elements=new Map();
  const saved=new Map();
  const localStorage={getItem:key=>saved.get(key),setItem:(key,value)=>saved.set(key,value)};
  const document={
    getElementById(id){if(!elements.has(id))elements.set(id,new Element());return elements.get(id);},
    createElement(){return new Element();},
    createElementNS(){return new Element();},
  };
  const payload={
    manifest:{snapshot_id:"snapshot"},
    problems:{buckets:[{id:"current:3-pieces",population_total:2,tasks:[{task:"push",population_total:1},{task:"place",population_total:1}]},
        {id:"corpus:old",population_total:1,tasks:[{task:"grasp",population_total:1}]}],
      problems:[{id:"first",bucket:"current:3-pieces",task:"push",source:{scene_id:"scene-first"},initial_images:[{camera:"wrist",width:320,height:240,
        target_annotations:[
          {role:"source_object",target_bbox_xyxy:[12,20,100,150]},
          {role:"destination",entity_kind:"goal_marker",target_bbox_xyxy:[200,100,230,130]},
        ]}]},
        {id:"second",bucket:"current:3-pieces",task:"place",initial_images:[]},
        {id:"old",bucket:"corpus:old",task:"grasp",source:{kind:"legacy"},initial_images:[]}]},
    calibration:{protocol:{rollouts_per_group:4},groups:[{problem_id:"first",assistance:0,attempts:4,successes:4}]},
    admitted_piles:[{id:"admission:camera",scene_id:"scene-first",image_kind:"admitted-pile-camera",
      piece_image_width:320,piece_image_height:240,pieces:[
        {id:"object_0",entity_id:"object_0",position_m:[.1,.2,.3],target_bbox_xyxy:[12,20,100,150]},
        {id:"object_1",entity_id:"object_1",position_m:[.2,.3,.4],target_bbox_status:"not_visible",target_bbox_xyxy:null},
      ],
      tags:{piece_count:3},dataset_snapshot_id:"camera-snapshot",initial_images:[{camera:"external"}]}],
  };
  vm.runInNewContext(fs.readFileSync(require.resolve("../src/so101/dashboard/buckets.js"),"utf8"),
    {document,localStorage,fetch:async()=>({ok:true,json:async()=>payload}),console});
  await new Promise(resolve=>setImmediate(resolve));
  assert.match(elements.get("status").textContent,/SCREENING ONLY/);
  assert.match(elements.get("count").textContent,/2 matching problems/);
  assert.equal(elements.get("problems").children.length,1);
  const bucketSection=elements.get("problems").children[0];
  assert.equal(bucketSection.open,true);
  const pileCard=bucketSection.children[1].children[0];
  assert.match(pileCard.children[0].children[0].children[0].src,/problem=admission%3Acamera/);
  assert.ok(!pileCard.children[0].children[0].children[0].src.includes("snapshot="));
  assert.equal(pileCard.className,"pile-group");
  assert.ok(!pileCard.open);
  assert.equal(pileCard.children.length,1);
  pileCard.children[0].listeners.click();
  assert.equal(elements.get("pile-dialog").open,true);
  const carousel=elements.get("pile-tasks").children[0];
  assert.equal(carousel.children[0].className,"target-frame");
  assert.equal(carousel.children[2].className,"piece-cards");
  assert.equal(carousel.children[2].children[0]["aria-pressed"],"true");
  const all=[];
  function collect(e){all.push(e);for(const child of e.children || [])collect(child);}
  collect(elements.get("problems"));
  collect(elements.get("pile-tasks"));
  bucketSection.children[1].children[1].children[0].listeners.click();
  collect(elements.get("pile-tasks"));
  assert.ok(all.some(e=>e.textContent==="Pile 1"));
  assert.ok(all.some(e=>e.textContent==="object_0"));
  assert.ok(all.some(e=>e["aria-label"]==="Selected piece coordinates in the pile camera"));
  assert.ok(all.some(e=>e.x===12 && e.y===20 && e.width===88 && e.height===130));
  assert.ok(!all.some(e=>e.src?.includes("problem=first")));
  assert.ok(all.some(e=>e.textContent==="Initial scene images not published."));
  carousel.children[2].children[1].listeners.click();
  assert.equal(carousel.children[0].children[1].children.length,0);
  assert.match(carousel.children[1].textContent,/not visible.*no box/);
  const overview=elements.get("populations").children[0];
  assert.equal(overview.children.length,2);
  assert.equal(elements.get("bucket").children.length,1);
  assert.equal(elements.get("task").children.length,2);
  assert.ok(!all.some(e=>e.textContent.includes("corpus:old")));
  const measured=overview.children[1];
  assert.equal(measured.children[1].textContent,"2");
  assert.ok(measured.children[3].children.some(e=>e.textContent==="push: 1/1 problems · 4 rollouts"));
  assert.ok(measured.children[3].children.some(e=>e.textContent==="place: 0/1 problems · 0 rollouts"));
  const plotted=[];
  function plotNodes(e){plotted.push(e);for(const child of e.children || [])plotNodes(child);}
  plotNodes(measured.children[2]);
  assert.ok(plotted.some(e=>e.cx===45 && e.cy===35));
  assert.ok(plotted.some(e=>e.textContent==="Assistance"));
  assert.ok(plotted.some(e=>e.textContent==="Success rate"));
  measured.listeners.click();
  assert.equal(elements.get("bucket").value,"current:3-pieces");
  assert.match(elements.get("count").textContent,/2 matching problems/);
  payload.manifest.progress={phase:"expert_reference_qualification",reference_attempts:35,
    reference_accepted:17,policy_calibration_status:"pending",policy_rollouts:0};
  payload.calibration.groups=[];
  vm.runInNewContext(fs.readFileSync(require.resolve("../src/so101/dashboard/buckets.js"),"utf8"),
    {document,localStorage,fetch:async()=>({ok:true,json:async()=>payload}),console});
  await new Promise(resolve=>setImmediate(resolve));
  assert.match(elements.get("status").textContent,/17 accepted \/ 35 attempts \(not model pass rate\)/);
  assert.match(elements.get("status").textContent,/No policy pass rates measured yet/);
  payload.problems.problems[0].initial_images[0].target_annotations[1]={
    role:"destination",target_bbox_status:"not_visible",target_visible_pixels:0,
  };
  vm.runInNewContext(fs.readFileSync(require.resolve("../src/so101/dashboard/buckets.js"),"utf8"),
    {document,localStorage,fetch:async()=>({ok:true,json:async()=>payload}),console});
  await new Promise(resolve=>setImmediate(resolve));
  elements.get("problems").children[0].children[1].children[0].children[0].listeners.click();
  const updated=[];
  function gather(e){updated.push(e);for(const child of e.children || [])gather(child);}
  gather(elements.get("pile-tasks"));
  assert.ok(updated.some(e=>e.textContent.includes("not visible in this pile camera; no box")));
  assert.ok(!updated.some(e=>e.stroke==="#00e5ff"));
  assert.ok(!updated.some(e=>e.className==="task-thumbnail"));
  const section=elements.get("problems").children[0];
  section.open=false;section.listeners.toggle();
  elements.get("search").value="first";
  elements.get("search").listeners.input();
  assert.equal(elements.get("problems").children[0].open,false);
  elements.clear();
  vm.runInNewContext(fs.readFileSync(require.resolve("../src/so101/dashboard/buckets.js"),"utf8"),
    {document,localStorage,fetch:async()=>({ok:true,json:async()=>payload}),console});
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(elements.get("search").value,"first");
  assert.equal(elements.get("bucket").value,"current:3-pieces");
  assert.equal(elements.get("problems").children[0].open,false);
  payload.admitted_piles=[{id:"admission:new",tags:{piece_count:40},initial_images:[]}];
  saved.clear();elements.clear();
  vm.runInNewContext(fs.readFileSync(require.resolve("../src/so101/dashboard/buckets.js"),"utf8"),
    {document,localStorage,fetch:async()=>({ok:true,json:async()=>payload}),console});
  await new Promise(resolve=>setImmediate(resolve));
  const rows=elements.get("populations").children[0].children;
  const pending=rows.find(row=>row.children[0]?.textContent==="40 pieces");
  assert.ok(pending);
  assert.equal(pending.children[1].textContent,"Tasks pending");
  assert.equal(pending.children[3].children[0].textContent,"1 admitted piles · task pool pending");
  const newBucket=elements.get("problems").children.find(e=>e.children[0].textContent==="40 pieces · 1 piles");
  assert.ok(newBucket);
  assert.equal(newBucket.children[1].children[0].children[0].textContent,"40 pieces · admitted pile");
  pending.listeners.click();
  assert.equal(elements.get("bucket").value,"current:40-pieces");
  assert.equal(elements.get("problems").children.length,1);
  payload.admitted_piles=Array.from({length:30},(_,index)=>({
    id:`admission:${index}`,tags:{piece_count:40},initial_images:[],
  }));
  saved.clear();elements.clear();
  vm.runInNewContext(fs.readFileSync(require.resolve("../src/so101/dashboard/buckets.js"),"utf8"),
    {document,localStorage,fetch:async()=>({ok:true,json:async()=>payload}),console});
  await new Promise(resolve=>setImmediate(resolve));
  const allPiles=elements.get("problems").children.find(e=>e.children[0].textContent==="40 pieces · 30 piles");
  assert.equal(allPiles.children[1].children.length,30);
  assert.match(elements.get("count").textContent,/32 piles/);
  assert.equal(elements.has("more"),false);
  payload.admitted_piles=[{id:"admission:new",tags:{piece_count:40},initial_images:[]}];
  payload.manifest.datasets=[{dataset_id:"pool",current_measurement_series_id:"prior",
    measurement_series:[
      {series_id:"prior",label:"Prior measurements",groups:[{problem_id:"first",assistance:.95,attempts:16,successes:8}]},
      {series_id:"new",label:"New measurements",groups:[{problem_id:"first",assistance:.95,attempts:4,successes:0}]},
    ]}];
  payload.calibration.groups=payload.manifest.datasets[0].measurement_series.flatMap(s=>s.groups);
  payload.calibration.groups.push({problem_id:"second",assistance:.5,attempts:4,successes:2});
  payload.distance_pilots=[{parent_count:1,child_count:1,manifest:{protocol:{horizon:50}},
    problems:[{id:"assisted-child",task:"place",tags:{task_assistance:{distance:{
      active_stage:"release",remaining_stages:["release"],within_stage:{metric:"height",value:.01,units:"m"},
    }}}}],groups:[{problem_id:"assisted-child",assistance:0,attempts:1,successes:1}]}];
  saved.clear();elements.clear();
  vm.runInNewContext(fs.readFileSync(require.resolve("../src/so101/dashboard/buckets.js"),"utf8"),
    {document,localStorage,fetch:async()=>({ok:true,json:async()=>payload}),console});
  await new Promise(resolve=>setImmediate(resolve));
  const table=elements.get("populations").children[0];
  assert.ok(table.children[1].children[3].children.some(e=>e.textContent==="push: 1/1 problems · 20 rollouts"));
  const chart=table.children[1].children[2];
  const pushLegend=chart.children.find(e=>e.textContent==="push");
  const svg=chart.children.find(e=>e.role==="img");
  const pushPoint=svg.children.find(e=>e.cx===45+.95*285 && e.r===4);
  const placePoint=svg.children.find(e=>e.cx===45+.5*285 && e.r===4);
  const original=placePoint.fill;
  pushLegend.listeners.mouseenter();
  assert.equal(pushPoint.r,6);
  assert.equal(placePoint.fill,"#888");
  assert.equal(placePoint.opacity,.25);
  pushLegend.listeners.mouseleave();
  assert.equal(pushPoint.r,4);
  assert.equal(elements.has("distance-pilots"),false);
  payload.distance_pilots[0].manifest.qualification_notices=[
    {task:"place",status:"initial-predicate-already-true",message:"Some starts already satisfy the goal."},
  ];
  elements.clear();
  vm.runInNewContext(fs.readFileSync(require.resolve("../src/so101/dashboard/buckets.js"),"utf8"),
    {document,localStorage,fetch:async()=>({ok:true,json:async()=>payload}),console});
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(elements.has("distance-pilots"),false);
  assert.equal(placePoint.fill,original);
  pushLegend.listeners.focus();
  assert.equal(pushPoint.r,6);
  pushLegend.listeners.blur();
  assert.equal(pushPoint.r,4);
});
