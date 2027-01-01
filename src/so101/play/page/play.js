// The play page: what is chosen, what may be clicked now, and showing what the server tells.
import {View, unpack} from "./view.js";
import {armAt} from "./arm.js";

const $ = id => document.getElementById(id);
const SAYS = {
  grasp: "Pick the piece up and hold it for 1.4 seconds, at least 1 cm high.",
  place: "Pick the piece up and put it down flat on the table at the target spot, at most 1 cm off.",
  push: "Slide the piece over the table to the target spot, at most 8 mm off, without pinching it.",
  view: "Bring the piece to the middle of the robot's camera picture, touching nothing.",
};
const JOINTS = ["Turn", "Shoulder", "Elbow", "Wrist bend", "Wrist twist", "Gripper"];
const PULLS = {hand: "Drag to move the hand. Hold Shift to go up and down", lift: "Drag to move the hand up and down", 0: "Drag to turn the arm", 1: "Drag to bend the shoulder", 2: "Drag to bend the elbow",
  3: "Drag to bend the wrist", 4: "Drag to twist the hand", 5: "Drag to open or close the gripper",
  base: "Drag to move the robot", turn: "Drag to turn the robot", piece: "Let go to drop it. R turns it, F tips it over"};
const needsSpot = () => chosen.command === "place" || chosen.command === "push";
const areaSize = () => Number($("area-size").value) / 200;  // The slider shows how wide the area is, in cm; the radius is sent, in metres.
// The catalog's names tell which picture was printed on a piece, which nobody can see here.
const nameOf = piece => (scene?.names[piece] ?? "Piece").replace(/\s+/g, " ").replace(/ with .*(Pattern|Print|Sticker).*$/i, "").replace(/(\d) +x +(?=\d)/g, "$1 × ").replace(/^[~=_]+/, "");

let all, chosen = {command: "grasp", target: null, goal: null, model: "rl"}, scene = null, state = null, worker = {state: "off", text: "", usable: true};
// A click on a piece chooses it, one on the table the target. `onPiece`: the next click is the target even if a piece lies there.
let onPiece = false, running = false, thinking = false, byHand = false, limits = [], joints = [], blocked = null, jawSet = false, overArm = null;
// The motion on show: `frames` of {t, arm, bodies}, the moment `at`, and whether it is live, playing or paused.
let film = null, watched = null;

const view = new View($("view"), {
  click({piece, point}) {
    if (running || !scene || film?.old) return;
    if (needsSpot() && (piece === null || onPiece)) { onPiece = false; choose({goal: [point[0], point[1]]}); }
    else if (piece !== null) choose({target: piece});
  },
  hover(found) {
    const open = !running && !film?.old, spot = needsSpot() && (onPiece || found?.piece === null);
    view.setHover(open && !spot && found ? found.piece : null);
    $("view").classList.toggle("pointing", Boolean(open && found && (spot || found.piece !== null)));
  },
  put: (piece, pose) => shift("put", {piece, pose}),
  stand([x, y, angle]) {
    const [atX, atY, facing] = state.base, c = Math.cos(facing), s = Math.sin(facing);
    shift("stand", {base: [atX + c * x - s * y, atY + s * x + c * y, facing + angle]});
  },
  /** The chain and joints of the arm if it, the robot and the pieces may be moved by hand now. */
  arm: () => all?.facts.chain && state && joints.length && !running && !shifting && !film?.old && !film?.finishing ? {chain: all.facts.chain, joints} : null,
  overArm(part) {
    overArm = part;
    $("view").classList.toggle("grabbing", part !== null);
    if (all) show();
  },
  moved(next, done) {
    if (state.held !== null && state.held !== undefined) {
      if (done) { toast("The hand holds a piece. Give it a command, or go back to the start, before moving the arm."); begin(state); }
      return;
    }
    const [low, high] = limits[5];
    if (Math.abs(next[5] - joints[5]) > (high - low) / 1000) jawSet = true;
    byHand = true;
    moveTo(next, done);
  },
});
view.before = now => advance(now);

// --- talking to the server ---

async function ask(name, body = {}, quiet = false) {
  const answer = await fetch(`api/${name}`, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
  const told = await answer.json().catch(() => ({refused: "The server did not answer."}));
  if (told.refused !== undefined) {
    if (!quiet) toast(told.refused);
    throw new Error(told.refused);
  }
  return told;
}

const act = (name, body) => ask(name, body).catch(() => null);

/** A piece or the robot was dropped somewhere. What comes of it is told by the server; if it refuses, everything is back where it was. */
let shifting = false;
async function shift(name, body) {
  shifting = true;
  const told = await act(name, body);
  shifting = false;
  if (told === null) begin(state);
  show();
}

let toastTimer;
function toast(text) {
  $("toast").textContent = text;
  $("toast").hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { $("toast").hidden = true; }, 7000);
}

async function listen() {
  for (;;) {
    try {
      const told = await (await fetch(`api/events?life=${all.life}&since=${all.count}&wait=15`)).json();
      if (told.lost) { await open(); continue; }
      worker = told.worker;
      for (const event of told.events) { all.count = event.n; await happened(event); }
      show();
    } catch {
      worker = {state: "away", text: "The page has lost its server. It keeps trying.", usable: false};
      show();
      await new Promise(done => setTimeout(done, 2500));
    }
  }
}

async function open() {
  all = await (await fetch("api/all")).json();
  ({chosen, worker} = all);
  running = thinking = false;  // A new server knows nothing of a try that the old one was making.
  if (!limits.length) buildSliders(all.facts.limits);
  if (all.scene) {
    await setScene(all.scene, all.state.bodies);
    running = all.state.running;
    begin(all.state);
    film.live = running;  // A page opened during a try follows it from here on.
    if (all.picture) {
      if (running) film.pictures.push(all.picture);
      showPicture(all.picture, running ? "What the robot sees" : "What the robot sees now");
    }
  } else act("pile", {fewest: 15, most: 30});
  show();
}

async function setScene(next, bodies) {
  if (scene?.pile !== next.pile || film?.old) {
    $("loading-text").textContent = "Setting the table …";
    $("loading").classList.remove("done");
    view.setPile(next, unpack(await (await fetch(`api/meshes?pile=${next.pile}`)).arrayBuffer()));
    view.setBase(next.base);
    if (scene?.pile !== next.pile) view.frame(bodies);
  } else view.setColors(next.colors);
  scene = next;
}

async function happened(event) {
  if (event.kind === "state") {
    if (event.scene) { await setScene(event.scene, event.state.bodies); clearPicture(); onPiece = false; }
    if (event.chosen) chosen = event.chosen;
    $("result").hidden = true;
    if (!event.scene && event.state.base.some((value, i) => value !== (all.scene ?? scene).base[i])) {  // The robot stands elsewhere now.
      all.scene = {...(all.scene ?? scene), base: event.state.base};
      if (!film?.old) scene = all.scene;
    }
    if (film?.old) await setScene(all.scene ?? scene, event.state.bodies);
    if (event.scene) all.scene = event.scene;
    if (view.grabbed?.moved && !event.scene) state = event.state;  // The person has taken hold of the arm again already.
    else begin(event.state);
  } else if (event.kind === "colors") {
    scene.colors = event.colors;
    view.setColors(event.colors);
  } else if (event.kind === "begin") {
    running = true;
    thinking = false;
    $("result").hidden = true;
    if (event.falls) { begin(event.state); film.live = film.falls = true; return; }
    clearPicture();
    begin(event.state);
    film.play = event.play;
    film.planned = event.model === "planner";
    $("no-picture").textContent = film.planned ? "The planner works without the camera." : "The robot's camera picture appears here once the model is ready.";
    film.live = true;
    film.pictures = [];
  } else if (event.kind === "thinking") { thinking = true; if (film) film.tried = event.tried; }
  else if (event.kind === "frame") {
    thinking = false;
    if (!film?.live) return;
    addFrame(film, event);
  } else if (event.kind === "picture") {
    if (event.look) { if (!running) showPicture(event, "What the robot sees now"); }
    else if (film) { film.pictures.push(event); showPicture(event, "What the robot sees"); }
  } else if (event.kind === "ended") {
    running = thinking = false;
    state = event.state;
    if (film) { film.live = false; film.end = event; film.finishing = true; film.falls = event.falls; }
    if (event.error && !film?.planned) toast(event.error);
    listPlays();
  }
}

function begin(next) {
  state = next;
  joints = [...next.joints];
  blocked = null;
  film = {frames: [{t: next.time, arm: next.arm, bodies: next.bodies}], at: next.time, pictures: []};
  view.setBase(next.base);
  view.pose(next.bodies, next.arm);
  view.setBlocked(null);
  setSliders();
}

function addFrame(film, {t, arm, moved}) {
  const bodies = [...film.frames.at(-1).bodies];
  for (const [i, pose] of Object.entries(moved)) bodies[i] = pose;
  film.frames.push({t, arm, bodies});
}

// --- showing the motion ---

let before = 0, rate = 0, paces = [];

/** How fast the live motion is shown, over the last four seconds: thinking and slow physics both count. */
function showPace(now) {
  if (!film.live && !film.finishing) { paces = []; return; }
  if (paces.length && now - paces.at(-1).now < 500) return;
  paces.push({now, at: film.at});
  while (paces.length > 9) paces.shift();
  const passed = (now - paces[0].now) / 1000, pace = passed < 1.5 ? null : (film.at - paces[0].at) / passed;
  $("pace").classList.toggle("slow", pace !== null && pace < .75);
  $("pace").textContent = pace === null ? "Live" : pace < .02 ? (thinking ? "Live, waiting" : "Live, computing") : pace < .75 ? `Live, ${Math.round(1 / pace) < 2 ? "1.5" : Math.round(1 / pace)} × slower` : "Live, real speed";
}

function advance(now) {
  const real = (now - before) / 1000, passed = Math.min(.1, real);
  before = now;
  if (film?.finishing && film.frames.length < 2) { film.finishing = false; finish(); }  // Ended before anything moved.
  if (!film || film.frames.length < 2) return;
  showPace(now);
  const last = film.frames.at(-1).t;
  if (film.live || film.finishing) {
    // Motion comes in bursts of half a second. Follow at a pace that never runs dry, rather than jump and wait.
    const wanted = Math.min(2.5, (last - film.at) / (film.live ? .7 : .3));
    rate += (wanted - rate) * Math.min(1, passed * 5);
    film.at = Math.min(last, film.at + rate * passed);
    if (film.finishing && last - film.at < .004) { film.at = last; film.finishing = false; finish(); }
  } else if (film.playing) {
    film.at += Math.min(1, real) * Number($("speed").value);  // True to time even where drawing is slow.
    if (film.at >= last) { film.at = last; film.playing = false; }
  } else if (film.shown === film.at) return;
  if (Math.abs((film.shown ?? -1) - film.at) < .0004 && !film.playing && film.at !== last) return;  // Waiting: nothing to see.
  drawMoment();
}

function drawMoment() {
  const {frames, at} = film;
  let low = 0, high = frames.length - 1;
  while (high - low > 1) { const middle = (low + high) >> 1; if (frames[middle].t <= at) low = middle; else high = middle; }
  const a = frames[low], b = frames[high];
  view.blend(a, b, b.t > a.t ? Math.min(1, Math.max(0, (at - a.t) / (b.t - a.t))) : 1);
  film.shown = at;
  if (!film.live && !film.finishing) $("pace").textContent = "Live";
  $("scrub").max = frames.at(-1).t;
  $("scrub").min = frames[0].t;
  $("scrub").value = at;
  $("clock").textContent = `${at.toFixed(1)} of ${frames.at(-1).t.toFixed(1)} s`;
  $("play").classList.toggle("playing", Boolean(film.playing));
  $("play").setAttribute("aria-label", film.playing ? "Pause" : "Play");
  if (!film.live && !film.finishing) {
    const picture = film.pictures.findLast(one => one.t <= at + .01);
    if (picture) showPicture(picture, "What the robot saw");
  }
}

function finish() {
  if (film.falls) { begin(state); return show(); }
  const {ended, error} = film.end ?? {};
  if (!ended && error && film.planned) {
    $("result").className = "bad";
    $("verdict").textContent = "Planner: no way found";
    $("reason").textContent = error;
    $("next").textContent = "The model may still try. The planner only takes ways with enough room for the hand, and never pushes a piece through others.";
    $("replay").hidden = true;
    $("result").hidden = false;
    $("result").scrollIntoView({block: "nearest", behavior: "smooth"});
  }
  if (ended) {
    $("result").className = ended.success ? "good" : "bad";
    $("verdict").textContent = `${film.planned ? "Planner, " + ended.command : ended.command[0].toUpperCase() + ended.command.slice(1)}: ${ended.success ? "success" : ended.failure === "stopped" ? "stopped" : "failed"}`;
    $("reason").textContent = ended.reason;
    const goOn = !film.old && state?.held !== null && state?.held !== undefined;
    $("next").textContent = goOn ? "The hand still holds the piece. Choose Place and click a spot to go on from here." : film.old ? "" : "The next command goes on from here. “Back to start” undoes this try.";
    $("result").hidden = false;
    $("replay").hidden = film.frames.length < 2;
    $("result").scrollIntoView({block: "nearest", behavior: "smooth"});
    if (goOn && ended.command === "grasp" && ended.success) { chosen = {...chosen, target: state.held}; }
  }
  show();
}

$("play").onclick = () => {
  if (!film || film.live) return;
  if (!film.playing && film.at >= film.frames.at(-1).t - .001) film.at = film.frames[0].t;
  film.playing = !film.playing;
  drawMoment();
};
$("replay").onclick = () => {
  if (!film || film.live || film.frames.length < 2) return;
  $("speed").value = "1";
  film.at = film.frames[0].t;
  film.playing = true;
  drawMoment();
};
$("scrub").oninput = () => { if (film && !film.live) { film.playing = film.finishing = false; film.at = Number($("scrub").value); drawMoment(); } };

function showPicture({name, mask}, text) {
  if (watched === name) return;
  watched = name;
  $("picture").src = `api/picture/${name}.picture`;
  $("picture").hidden = false;
  $("picture").alt = text;
  $("no-picture").hidden = true;
  $("camera").classList.remove("empty");
  $("picture-text").textContent = text;
  $("mask-choice").hidden = !mask;
  if (mask) $("mask").src = `api/picture/${name}.mask`;
  $("mask").hidden = !mask || !$("show-mask").checked;
}

function clearPicture() {
  watched = null;
  $("picture").hidden = $("mask").hidden = $("mask-choice").hidden = true;
  $("no-picture").hidden = false;
  $("camera").classList.add("empty");
  $("picture-text").textContent = "What the robot sees";
}
$("show-mask").onchange = () => { $("mask").hidden = $("mask-choice").hidden || !$("show-mask").checked; };

// --- choosing ---

async function choose(change) {
  chosen = {...chosen, ...change};
  if (change.command) onPiece = false;
  show();
  const told = await act("choose", chosen);
  $("spot-notes").textContent = told?.notes?.join(" ") ?? "";
  $("spot-notes").hidden = !told?.notes?.length;
}

for (const button of $("commands").children) button.onclick = () => choose({command: button.dataset.command});
for (const button of $("sizes").children) button.onclick = async () => {
  $("loading-text").textContent = "Fetching a pile …";
  $("loading").classList.remove("done");
  if (await act("pile", {fewest: Number(button.dataset.fewest), most: Number(button.dataset.most)}) === null) $("loading").classList.add("done");
};
$("need-piece").onclick = () => { onPiece = false; show(); };
$("need-spot").onclick = () => { onPiece = !onPiece; show(); };
for (const button of $("area-choice").children) button.onclick = () => choose({area: button.dataset.area ? areaSize() : null});
$("area-size").oninput = () => { chosen = {...chosen, area: areaSize()}; show(); };
$("area-size").onchange = () => choose({area: areaSize()});
$("model").onchange = () => choose({model: $("model").value});
$("restore").onclick = () => act("restore");
$("reset").onclick = () => act("reset");
$("again").onclick = () => act("run", {again: true});
$("run").onclick = async () => {
  if (running) { $("run").disabled = true; return act("stop"); }
  $("run").disabled = true;
  if (await act("run") === null) show();
};
$("planner").onclick = async () => {
  $("planner").disabled = true;
  if (await act("run", {planner: true}) === null) show();
};

// --- moving the arm by hand ---

function buildSliders(ranges) {
  limits = ranges;
  JOINTS.forEach((name, i) => {
    const row = document.createElement("label");
    row.className = "slider";
    row.innerHTML = `<span>${name}</span><input type="range" step="0.005" min="${ranges[i][0]}" max="${ranges[i][1]}"><output></output>`;
    const input = row.querySelector("input");
    input.oninput = () => { if (i === 5) jawSet = true; moveTo(joints.with(i, Number(input.value)), false); };
    input.onchange = () => moveTo(joints, true);
    $("sliders").append(row);
  });
}

function setSliders() {
  [...$("sliders").children].forEach((row, i) => {
    row.children[1].value = joints[i];
    const share = (joints[i] - limits[i][0]) / (limits[i][1] - limits[i][0]);
    row.children[2].textContent = i === 5 ? `${Math.round(share * 100)} %` : `${Math.round(joints[i] * 180 / Math.PI)}°`;
  });
}

/** Show the arm at these joints at once. Whether it can stand there the server says a moment later; once the person lets go it moves there. */
function moveTo(next, done) {
  joints = [...next];
  film = null;
  view.poseArm(armAt(all.facts.chain, joints).poses);
  setSliders();
  check(done);
  show();
}

// Only the newest wish is sent; those that a slow answer overtakes are dropped.
let wish = null, asking = false;
async function check(done) {
  wish = {done: done || Boolean(wish?.done)};
  if (asking) return;
  asking = true;
  while (wish) {
    const {done} = wish, asked = joints;
    wish = null;
    try {
      const {problem} = await ask("check", {joints: asked}, true);
      if (running || film) continue;  // Something else has happened to the arm meanwhile.
      blocked = problem;
      view.setBlocked(blocked);
      if (done && !problem && asked === joints) await ask("move", {joints, jaw_set: jawSet});
    } catch (error) {
      toast(error.message);
      if (state) begin(state);
    }
  }
  asking = false;
  show();
}

$("by-hand").onclick = () => { byHand = !byHand; if (byHand && state) view.include(state.hand); show(); };
$("rest").onclick = () => { jawSet = false; act("rest"); };

// --- earlier tries ---

async function listPlays() {
  const rows = await (await fetch("api/plays")).json().catch(() => []);
  $("plays").replaceChildren(...rows.map(row => {
    const item = document.createElement("li"), button = document.createElement("button");
    const cells = [["span", `${row.command[0].toUpperCase()}${row.command.slice(1)}, pile ${Number(row.pile.slice(5))}`], ["span", row.success ? "success" : "failed", row.success ? "good" : "bad"],
      ["small", `${new Date(row.at * 1000).toLocaleString([], {weekday: "short", hour: "numeric", minute: "2-digit"})} · ${row.weights ? row.weights.replace("/training/averaged", "").replace("/weights-", ", step ").replace("-mean", "") : row.model === "planner" ? "planner" : row.model === "best" ? "best tested model" : "newest model"}`]];
    button.append(...cells.map(([tag, text, kind]) => Object.assign(document.createElement(tag), {textContent: text, className: kind ?? ""})));
    button.classList.toggle("now", film?.play === row.play);
    button.onclick = () => watch(row.play);
    item.append(button);
    return item;
  }));
  $("earlier").hidden = !rows.length;
}

async function watch(play) {
  if (running) return toast("The robot is still moving. Stop it first.");
  const answer = await fetch(`api/plays/${play}`), told = await answer.json();
  if (!answer.ok) return toast(told.refused);
  all.scene ??= scene;
  const now = scene;
  await setScene(told.scene, told.bodies);
  film = {old: true, play, now, frames: [{t: 0, arm: told.frames[0].arm, bodies: told.bodies}], at: 0, pictures: told.pictures, playing: true, end: {ended: told.ended}};
  told.frames.slice(1).forEach(frame => addFrame(film, frame));
  view.setBlocked(null);
  clearPicture();
  finish();
  listPlays();
}

async function leaveOld() {
  const now = film.now;
  await setScene(now, state.bodies);
  $("result").hidden = true;
  clearPicture();
  begin(state);
  show();
  listPlays();
}

// --- everything that depends on the state ---

const LEARNED = [.155, .26];  // Metres from the robot at which 98 % of the pieces lay in what the model learned from.

/** What the model has not learned about the chosen command, for the person to know before a try. The planner does not mind. */
function unknownToModel() {
  if (!state || chosen.target === null || state.held !== null) return "";
  const notes = [], far = Math.hypot(...state.bodies[chosen.target].slice(0, 2));
  if (far < LEARNED[0] || far > LEARNED[1]) notes.push(`the piece is ${Math.round(far * 100)} cm from the robot, and it has only learned 16 to 25 cm (move the robot by its foot)`);
  if (state.joints.slice(0, 5).some(angle => Math.abs(angle) > .1)) notes.push("the arm is not in the rest position, where the examples of whole commands begin");
  return notes.length ? `Harder for the model: ${notes.join("; and ")}.` : "";
}

function show() {
  if (!all) return;
  $("loading").classList.toggle("done", Boolean(scene));
  const old = Boolean(film?.old), busy = running || Boolean(film?.finishing), told = old ? film.end.ended : running ? state ?? chosen : chosen;
  const spot = needsSpot(), target = old ? told.target : chosen.target, goal = old ? told.goal : spot ? chosen.goal : null;
  view.setTold(target);
  const wide = old ? told.area : chosen.command === "place" && chosen.area && goal ? [...goal, chosen.area] : null;
  view.setSpot(wide ?? goal);
  $("pile-text").textContent = scene ? `Pile ${Number(scene.pile.slice(5))}, ${scene.parts.length} pieces.` : "No pile yet.";
  for (const button of $("commands").children) button.setAttribute("aria-checked", button.dataset.command === chosen.command);
  $("command-text").textContent = chosen.command === "place" && chosen.area ? "Pick the piece up and put it down anywhere in the area. It may lie on other pieces." : SAYS[chosen.command];
  $("area").hidden = chosen.command !== "place";
  for (const button of $("area-choice").children) { button.setAttribute("aria-pressed", Boolean(button.dataset.area) === Boolean(chosen.area)); button.disabled = busy || old; }
  $("area-row").hidden = !chosen.area;
  if (chosen.area) $("area-size").value = Math.round(chosen.area * 200);
  $("area-size").disabled = busy || old;
  $("area-row").lastElementChild.textContent = `${$("area-size").value} cm`;

  const piece = $("need-piece"), place = $("need-spot");
  piece.classList.toggle("done", chosen.target !== null);
  piece.lastElementChild.textContent = chosen.target === null ? "Click a piece" : nameOf(chosen.target);
  piece.title = piece.lastElementChild.textContent;
  place.parentElement.hidden = !spot;
  place.classList.toggle("done", chosen.goal !== null);
  place.lastElementChild.textContent = onPiece ? "Click anywhere, also on a piece" : chosen.goal ? `Target ${chosen.area && chosen.command === "place" ? "area" : "spot"} chosen` : "Click the table for the target";
  place.title = "Click the table to move the target. Press this first to put it where a piece lies.";
  if (!spot) onPiece = false;
  const open = !busy && !old;
  piece.classList.toggle("now", open && chosen.target === null);
  place.classList.toggle("now", open && (onPiece || chosen.target !== null && !chosen.goal));
  if (!spot) $("spot-notes").hidden = true;
  $("model-notes").textContent = busy || old ? "" : unknownToModel();
  $("model-notes").hidden = !$("model-notes").textContent;

  const ready = chosen.target !== null && (!spot || chosen.goal) && !blocked;
  const decides = film?.planned ? `The planner looks for a way that works …${film.tried ? ` ${film.tried} tried` : ""}`
    : {loading: "The model is loading …", waiting: "The model is learning, the robot waits …", away: "Waiting for the model to come back …"}[worker.state] ?? "The robot decides …";
  $("hint").textContent = old ? "An earlier try" : film?.falls ? "The piece falls …" : running ? (thinking && film?.at >= film?.frames.at(-1).t - .05 ? decides : "")
    : busy ? "" : overArm !== null ? PULLS[overArm] : onPiece ? "Click where it should go" : chosen.target === null ? "Click the piece to work with" : spot && !chosen.goal ? "Now click the table where it should go" : "";
  $("run").textContent = running ? "Stop" : `Run ${chosen.command}`;
  $("run").classList.toggle("stop", running);
  $("run").classList.toggle("second", !running && !$("result").hidden && !$("replay").hidden);  // Replay is the next click then.
  $("run").disabled = old || (!running && (busy || !ready || !worker.usable));
  $("planner").disabled = old || busy || !ready;
  $("again").textContent = film?.planned && !old ? "Model, same start" : "Run again";
  $("again").disabled = busy || old || !state?.can_repeat || !worker.usable;
  $("reset").disabled = busy || (!old && !state?.can_repeat);
  $("reset").textContent = old ? "Close this try" : "Back to start";
  $("reset").onclick = old ? leaveOld : () => act("reset");
  for (const element of [...$("sizes").children, ...$("commands").children, $("restore"), $("rest"), $("by-hand"), $("model"), piece, place]) element.disabled = busy || old;
  for (const row of $("sliders").children) row.children[1].disabled = busy || old;

  $("by-hand").setAttribute("aria-pressed", byHand);
  $("hand-panel").hidden = !byHand;
  $("pose-problem").hidden = !blocked;
  $("pose-problem").className = "warning bad";
  $("pose-problem").textContent = blocked ? `${blocked.text} Move it a little.` : "";
  view.setGrips(byHand && !busy && !old);
  view.setTurner(Boolean(view.on.arm()));
  [...$("sliders").children].forEach((row, i) => row.classList.toggle("now", i === overArm));

  for (const [key, text] of Object.entries(worker.models ?? {})) {  // The newest model changes while the page is open.
    const option = [...$("model").options].find(option => option.value === key);
    if (!option) $("model").append(new Option(text, key));
    else if (option.text !== text) option.text = text;
  }
  $("model").value = chosen.model;
  $("worker").dataset.state = worker.state;
  $("worker").lastElementChild.textContent = worker.text;
  $("player").hidden = !film || film.falls || film.frames.length < 2;
  const still = running || Boolean(film?.finishing);
  $("play").disabled = $("scrub").disabled = still;
  $("speed").hidden = still;
  $("pace").hidden = !still;
}

view.setRobot(unpack(await (await fetch("api/robot")).arrayBuffer()));
globalThis.play = {view, get film() { return film; }};  // For the page's tests.
await open();
listPlays();
listen();
