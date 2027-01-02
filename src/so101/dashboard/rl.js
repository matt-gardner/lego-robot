/* global document, fetch, localStorage, setTimeout, innerWidth, innerHeight, module */
"use strict";
// The reinforcement learning page. Everything comes from /api/rl-training; see so101.rl_training_dashboard.

const COLORS = ["#7cc4ff", "#9bdc5c", "#e7c04f", "#ff9b7d", "#c79bff"];
const TEST_COLORS = [...COLORS, "#4fd1c5", "#f687b3", "#a0aec0", "#b7791f", "#5a7bd8"];  // The fixed test has ten kinds.
const STAGES = [["succeeded", "success", "#9bdc5c"], ["lifted", "lifted, then failed", "#e7c04f"], ["touched", "touched only", "#cf7a3f"], ["missed", "never touched", "#8a4650"], ["error", "simulation error", "#6a7280"]];
const PLACES = [["front", "at the current starting point", COLORS[0]], ["easier", "closer to the piece", COLORS[1]], ["whole", "the whole grasp", COLORS[2]]];
const known = value => typeof value === "number" && Number.isFinite(value);
const percent = value => known(value) ? `${Math.round(100 * value)}%` : "—";
const fixed = (value, digits = 1) => known(value) ? value.toFixed(digits) : "—";
const share = (part, whole) => whole ? part / whole : null;

function duration(seconds) {
  if (!known(seconds)) return "—";
  const minutes = Math.round(seconds / 60);
  return minutes < 60 ? `${minutes} min` : `${Math.floor(minutes / 60)} h ${minutes % 60} min`;
}

// "grasp 2.5 s before, 10 mm beside" is how the trainer names a kind of start.
function startName(kind) {
  if (/from rest$|half done$/.test(kind)) return kind;
  const name = kind.replace(/^\w+ /, "");
  return name === "whole" ? "whole grasp from the beginning" : name.replace(" before", " before gripping").replace(" beside", " off target");
}

const apart = kind => /^(push|view)\b/.test(kind);  // Tested since round 25 only: left out of the sum, so that it stays comparable.

function total(counts) {
  return Object.entries(counts).filter(([kind]) => !apart(kind)).reduce((sum, [, row]) => [sum[0] + row.successes, sum[1] + row.episodes], [0, 0]);
}

function sentence(data) {
  const name = `Round ${data.now?.round ?? "—"}${data.rounds ? ` of ${data.rounds}` : ""}`;
  const played = data.now?.attempts.length ?? 0;
  switch (data.state) {
    case "loading": return "Starting: reading the recordings";
    case "testing": return `Testing on validation piles${data.testing?.total ? `: ${data.testing.done} of ${data.testing.total} attempts done` : ""}`;
    case "preparing": return `${name}: setting up starting positions`;
    case "practising": return `${name}: practising, ${played} of ${data.groups * data.each} attempts done`;
    case "learning": return `${name}: learning from ${played} attempts`;
    case "finished": return "Finished";
    case "no sign of life": return "No sign of life from the trainer";
    default: return `Not running: ${data.state}`;
  }
}

// Distance between the lines of a chart that reaches ``highest``: 1, 2, 2.5 or 5 times a power of ten.
function tick(highest) {
  const power = 10 ** Math.floor(Math.log10(highest / 4));
  return power * [1, 2, 2.5, 5, 10].find(size => size * power * 4 >= highest - 1e-9);
}

function roundTime(steps) {
  const last = steps.slice(-5).map(step => step.seconds).filter(known).sort((a, b) => a - b);
  return last.length ? last[Math.floor(last.length / 2)] : null;
}

function el(tag, attributes = {}, ...children) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  node.append(...children.filter(child => child !== null && child !== undefined));
  return node;
}

function svg(tag, attributes = {}, text = "") {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  if (text) node.textContent = text;
  return node;
}

const byId = id => document.getElementById(id);

function hover(target, text) {
  const tip = byId("rl-tip");
  target.addEventListener("pointermove", event => {
    tip.textContent = text;
    tip.hidden = false;
    tip.style.left = `${Math.min(event.clientX + 14, innerWidth - tip.offsetWidth - 8)}px`;
    tip.style.top = `${Math.min(event.clientY + 14, innerHeight - tip.offsetHeight - 8)}px`;
  });
  target.addEventListener("pointerleave", () => { tip.hidden = true; });
}

// A chart over rounds. ``series`` are lines {name, color, points: [[round, value]]}; ``stacks`` are bars {round, parts: [[value, color]]}.
function chart(id, {title, about, series = [], stacks = [], legend = series, top, label = percent, limit, rounds, tips, wide, stepped, empty}) {
  const box = byId(id), heading = [title ? el("h3", {}, title) : null, about ? el("p", {}, about) : null];
  const values = [...series.flatMap(line => line.points.map(point => point[1])), ...stacks.map(bar => bar.parts.reduce((sum, part) => sum + part[0], 0))].filter(known);
  if (!values.length) {
    box.replaceChildren(...heading.filter(Boolean), el("div", {class: "rl-empty"}, empty || "Nothing yet. This fills in after the first round."));
    return;
  }
  const width = Math.max(300, Math.round(box.clientWidth) || (wide ? 1160 : 560)), height = wide ? 300 : 230, left = 52, right = 20, over = 12, under = 28;
  const highest = top ?? Math.max(...values, limit?.value ?? 0) * 1.05, step = tick(highest || 1), most = Math.ceil((highest || 1) / step - 1e-9) * step;
  const first = stacks.length ? .5 : 0, last = Math.max(rounds || 0, ...series.flatMap(line => line.points.map(point => point[0])), ...stacks.map(bar => bar.round)) + (stacks.length ? .5 : 0) || 1;
  const x = round => left + (round - first) / (last - first) * (width - left - right), y = value => height - under - Math.min(value, most) / most * (height - over - under);
  const picture = svg("svg", {viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": title || "chart"});
  for (let i = 0; i <= Math.round(most / step); i++) {
    const value = step * i;
    picture.append(svg("line", {x1: left, x2: width - right, y1: y(value), y2: y(value), stroke: "#2a2d33"}), svg("text", {x: left - 8, y: y(value) + 4, "text-anchor": "end"}, label(value)));
  }
  const spacing = [1, 2, 5, 10, 25, 50, 100, 250].find(gap => last / gap * 38 <= width - left) || 500;
  for (let round = stacks.length ? spacing : 0; round <= last; round += spacing) picture.append(svg("text", {x: x(round), y: height - 7, "text-anchor": "middle"}, `${round}`));
  for (const bar of stacks) {
    let base = 0;
    const thick = Math.max(1.5, Math.min(26, (x(2) - x(1)) * .8));
    for (const [value, color] of bar.parts) {
      if (value) picture.append(svg("rect", {x: x(bar.round) - thick / 2, width: thick, y: y(base + value), height: Math.max(0, y(base) - y(base + value)), fill: color}));
      base += value;
    }
  }
  if (limit) picture.append(svg("line", {x1: left, x2: width - right, y1: y(limit.value), y2: y(limit.value), stroke: "#ff8a6b", "stroke-dasharray": "5 5"}), svg("text", {x: width - right, y: y(limit.value) - 6, "text-anchor": "end"}, limit.name));
  for (const line of series) {
    const points = line.points.filter(point => known(point[1]));
    const corners = stepped ? points.flatMap(([round, value], i) => i ? [[(round + points[i - 1][0]) / 2, points[i - 1][1]], [(round + points[i - 1][0]) / 2, value], [round, value]] : [[round, value]]) : points;
    if (points.length > 1) picture.append(svg("polyline", {points: corners.map(([round, value]) => `${x(round)},${y(value)}`).join(" "), fill: "none", stroke: line.color, "stroke-width": line.strong ? 3.5 : 2, "stroke-linejoin": "round"}));
    if (stepped ? points.length === 1 : points.length <= 30) for (const [round, value] of points) picture.append(svg("circle", {cx: x(round), cy: y(value), r: line.strong ? 5 : 3.5, fill: line.color}));
  }
  for (const [round, text] of tips || []) {
    const half = Math.max(5, (x(2) - x(1)) * (wide ? 6 : .5));
    const area = svg("rect", {x: x(round) - half, width: 2 * half, y: over, height: height - over - under, fill: "transparent"});
    hover(area, text);
    picture.append(area);
  }
  const key = el("div", {class: "rl-legend"}, ...(legend.length > 1 ? legend.map(line => { const mark = el("i"); mark.style.background = line.color; return el("span", {}, mark, line.name); }) : []));
  box.replaceChildren(...heading.filter(Boolean), picture, key);
}

function table(id, head, rows) {
  const node = el("table", {}, el("thead", {}, el("tr", {}, ...head.map(cell => el("th", {}, cell)))), el("tbody", {}, ...rows.map(({cells, className = ""}) =>
    el("tr", {class: className}, ...cells.map(cell => Array.isArray(cell) ? el("td", {class: cell[1]}, cell[0]) : el("td", {}, cell))))));
  byId(id).replaceChildren(node);
}

const sums = rows => rows.reduce(([a, b], [c, d]) => [a + c, b + d], [0, 0]);

// The boxes of a run that takes turns between trying and planner lessons.
function cycleNumbers(data) {
  const {steps, tests} = data, step = steps.at(-1), pace = roundTime(steps), boxes = [];
  const [before, now] = [tests[0], tests.at(-1)].map(test => test ? total(test.counts) : null);
  if (now) boxes.push(["Fixed test", `${now[0]} of ${now[1]}`, tests.length > 1 ? `${before[0]} of ${before[1]} before this run` : `before this run; tested about every ${data.test_every} rounds`]);
  if (!step) return boxes;
  const worked = sums(Object.values(step.successes)), tried = sums(steps.flatMap(row => Object.values(row.successes)))[1], lessons = steps.reduce((sum, row) => sum + row.lessons, 0);
  boxes.push(["Tries that worked, last round", percent(share(...worked)), `${worked[0]} of ${worked[1]}`]);
  boxes.push(["Tries so far", tried.toLocaleString("en-US"), lessons ? `and ${lessons.toLocaleString("en-US")} steps on planner examples` : `in ${steps.length} rounds`]);
  if (known(step.success_s)) boxes.push(["Time of a success", `${fixed(step.success_s)} s`, "from the start to the end of the task"]);
  if (known(pace)) boxes.push(["Time per round", duration(pace), `${fixed(step.attempts_an_hour, 0)} tries an hour while trying`]);
  return boxes;
}

function numbers(data) {
  if (data.style === "cycles") {
    byId("rl-numbers").replaceChildren(...cycleNumbers(data).map(([name, value, note]) => el("div", {}, name, el("strong", {}, value), note)));
    return;
  }
  const tests = data.tests, steps = data.steps, step = steps.at(-1), pace = roundTime(steps), boxes = [];
  const [before, now] = [tests[0], tests.at(-1)].map(test => test ? total(test.counts) : null);
  if (now) boxes.push(["Validation grasps", `${now[0]} of ${now[1]}`, tests.length > 1 ? `${before[0]} of ${before[1]} before RL` : "the score before any RL"]);
  if (step) {
    const front = step.successes.front;
    if (front) boxes.push(["Practice, last round", percent(share(...front)), `${front[0]} of ${front[1]} at the current starting point`]);
  }
  const start = step?.before_s ?? data.first_before_s;
  if (start) boxes.push(["Starts", `${fixed(start, 2)} s before`, start > data.first_before_s ? `gripping; began at ${fixed(data.first_before_s, 2)} s` : "gripping; moves earlier as it improves"]);
  if (known(pace)) boxes.push(["Time per round", duration(pace), data.active ? `about ${duration(pace * Math.max(0, data.rounds - steps.at(-1).update))} of rounds left` : `${duration(steps.reduce((sum, row) => sum + row.seconds, 0))} in total`]);
  if (tests.length > 1 && known(now && tests.at(-1).regular_error) && tests[0].regular_error) {
    const rise = tests.at(-1).regular_error / tests[0].regular_error - 1;
    boxes.push(["Forgetting check", `${rise >= 0 ? "+" : "−"}${Math.abs(100 * rise).toFixed(1)}%`, `error on recordings of all commands; stops at +${Math.round(100 * (data.most_error - 1))}%`]);
  }
  byId("rl-numbers").replaceChildren(...boxes.map(([name, value, note]) => el("div", {}, name, el("strong", {}, value), note)));
}

// Where the model takes over: the piece may already be in the hand, which is after gripping and not "0 s before" it.
const moment = command => ({push: "its last stroke", view: "holding still"})[command] || "gripping";

function beginning(one, cycles) {
  if (one.held) return "already in the hand";
  if (one.before_s === null) return cycles ? "from rest" : "whole grasp";
  return `${fixed(Math.max(0, one.before_s), 1)} s before ${moment(one.command)}${one.beside ? ", off target" : ""}`;
}

function round(data) {
  const box = byId("rl-now"), attempts = data.now?.attempts || [];
  box.hidden = !attempts.length || !data.active;
  if (box.hidden) return;
  const good = attempts.filter(row => row.success).length;
  byId("rl-now-title").textContent = `Round ${data.now.round} so far: ${good} of ${attempts.length} attempts succeeded`;
  const rows = [];
  for (let group = 0; group < data.groups; group++) {
    const mine = attempts.filter(row => row.group === group), one = mine[0];
    const task = one?.command ? `${CATEGORIES.find(([key]) => key === one.category)?.[1] || one.command}${known(one.pieces) ? `, ${one.pieces} pieces` : ""}` : "";
    const name = !one ? "not started" : [task, beginning(one, data.style === "cycles"), known(one.assistance) ? `${percent(one.assistance)} assistance` : ""].filter(Boolean).join(", ");
    const cells = Array.from({length: data.each}, (_, each) => el("i", {class: mine.find(row => row.each === each)?.stage || ""}));
    rows.push(el("div", {class: "rl-row"}, el("span", {}, name), el("div", {class: "rl-cells"}, ...cells)));
  }
  byId("rl-grid").replaceChildren(...rows);
}

function validation(data) {
  const tests = data.tests, kinds = [...new Set(tests.flatMap(test => Object.keys(test.counts)))];
  const all = tests.length ? total(tests.at(-1).counts)[1] : 0, together = kinds.some(apart) ? "grasps and places" : "all together";
  byId("rl-test-note").textContent = `The real score: the same ${data.style === "cycles" ? "tasks, which it never practises" : "grasps on piles it never trains on"}, without random variation, ${data.test_every ? `every ${data.test_every} rounds` : "now and then"}.${all ? ` The last test has ${all}${kinds.some(apart) ? " grasps and places" : " attempts"}, so a change in the total of less than about ${Math.round(all * .13)} can be luck.` : ""}`;
  const rate = (test, kind) => test.counts[kind] ? share(test.counts[kind].successes, test.counts[kind].episodes) : null;
  chart("rl-tests", {wide: true, top: 1, rounds: data.rounds, empty: "The first test has not finished yet.",
    series: [{name: together, color: "#ffffff", strong: true, points: tests.map(test => [test.update, share(...total(test.counts))])},
      ...kinds.map((kind, i) => ({name: startName(kind), color: TEST_COLORS[i % TEST_COLORS.length], points: tests.map(test => [test.update, rate(test, kind)]).filter(point => known(point[1]))}))],
    tips: tests.map(test => [test.update, [test.update ? `After round ${test.update}` : "Before RL", `${together}: ${total(test.counts).join(" of ")}`, ...kinds.filter(kind => test.counts[kind]).map(kind => `${startName(kind)}: ${test.counts[kind].successes} of ${test.counts[kind].episodes}`)].join("\n")])});
  if (!tests.length) return;
  const shown = tests.length > 7 ? [tests[0], ...tests.slice(-6)] : tests;
  const change = (now, before) => {
    if (tests.length < 2 || !now || !before) return [];
    const points = now[1] !== before[1], by = points ? Math.round(100 * (now[0] / now[1] - before[0] / before[1])) : now[0] - before[0];  // Tests of different size are compared in percent.
    return [[`${by > 0 ? "+" : by < 0 ? "−" : "±"}${Math.abs(by)}${points ? " points" : ""}`, by > 0 ? "up" : by < 0 ? "down" : ""]];
  };
  const pair = (test, kind) => test.counts[kind] && [test.counts[kind].successes, test.counts[kind].episodes];
  const first = kind => tests.find(test => test.counts[kind]), sum = kinds.some(apart) ? "Grasps and places together" : "All together";
  table("rl-test-table", ["Tries that worked", ...shown.map(test => test.update ? `Round ${test.update}` : "Before RL"), ...(tests.length > 1 ? ["Change"] : [])], [
    ...kinds.map(kind => ({cells: [startName(kind), ...shown.map(test => pair(test, kind)?.join(" / ") ?? "—"), ...first(kind) === tests.at(-1) ? [""] : change(pair(tests.at(-1), kind), pair(first(kind), kind))]})),
    {className: "total", cells: [sum, ...shown.map(test => total(test.counts).join(" / ")), ...change(total(tests.at(-1).counts), total(tests[0].counts))]}]);
  const timed = kinds.filter(kind => tests.some(test => known(test.seconds?.[kind]))), seconds = value => known(value) ? `${fixed(value)} s` : "—";
  byId("rl-test-times").hidden = !timed.length;
  if (!timed.length) return;
  const slower = (now, before) => known(now) && known(before) && tests.length > 1 ? `${now - before >= 0 ? "+" : "−"}${fixed(Math.abs(now - before))} s` : "";
  const last = tests.at(-1).paired;
  table("rl-time-table", ["Time of a success", ...shown.map(test => test.update ? `Round ${test.update}` : "Before RL"), ...(tests.length > 1 ? ["Change"] : [])], [
    ...timed.map(kind => ({cells: [startName(kind), ...shown.map(test => seconds(test.seconds?.[kind])), ...(tests.length > 1 ? [slower(tests.at(-1).seconds?.[kind], first(kind) === tests.at(-1) ? null : first(kind).seconds?.[kind])] : [])]})),
    ...(shown.some(test => test.paired) ? [{className: "total", cells: ["Tries that worked both times", ...shown.map(test => test.paired ? `${fixed(test.paired.now)} against ${fixed(test.paired.before)} s` : "—"), ...(tests.length > 1 ? [last ? slower(last.now, last.before) : ""] : [])]}] : [])]);
}

// Lines of shares over rounds from ``{name: [successes, tries]}`` in every step.
function shareLines(steps, field, lines) {
  const at = step => `Round ${step.update}`, there = (step, key) => step[field][key]?.[1];
  return {
    series: lines.map(([key, name, color]) => ({name, color, points: steps.filter(step => there(step, key)).map(step => [step.update, share(...step[field][key])])})).filter(line => line.points.length),
    tips: steps.map(step => [step.update, [at(step), ...lines.filter(([key]) => there(step, key)).map(([key, name]) => `${name}: ${step[field][key].join(" of ")}`)].join("\n")])};
}

function valueLines(steps, lines, label) {
  return {label,
    series: lines.map(([read, name, color]) => ({name, color, points: steps.map(step => [step.update, read(step)]).filter(point => known(point[1]))})).filter(line => line.points.length),
    tips: steps.map(step => [step.update, [`Round ${step.update}`, ...lines.map(([read, name]) => `${name}: ${label(read(step))}`)].join("\n")])};
}

// What only the runs that take turns between trying and planner lessons have.
const CATEGORIES = [["place ordinary", "place, normal distance", COLORS[1]], ["place piece far", "place, piece far away", COLORS[2]], ["place goal far", "place, goal far away", COLORS[3]], ["grasp", "grasp", COLORS[0]], ["push", "push", COLORS[4]], ["view", "view", "#e6e9ef"]];

// A move as the trainer writes it, such as "rest -> 3.5 (19 of 64)".
function moveWords(move) {
  const [, from, to, count] = move?.text.match(/^(\S+) -> (\S+) \((.+)\)$/) || [];
  if (!to) return "not moved yet";
  const less = to === "rest" || from !== "rest" && Number(to) > Number(from);
  return `round ${move.update}: ${less ? "less" : "more"} assistance, after ${count}`;
}

function assistance(data) {
  const box = byId("rl-assistance-box"), {steps, levels} = data;
  box.hidden = !levels?.length;
  if (box.hidden) return;
  table("rl-levels", ["Kind of task", "Assistance now", "It starts", "Success there", "Last change"], levels.map(row => ({cells: [
    CATEGORIES.find(([key]) => key === row.name)?.[1] || row.name, percent(row.assistance), row.start === null ? "from rest" : `${fixed(row.start)} s before ${moment(row.name)}`,
    row.tries ? `${row.won} of ${row.tries}` : "no tries yet", moveWords(row.moved)]})));
  const set = steps.filter(step => Object.keys(step.assistance || {}).length), next = {update: steps.at(-1).update + 1, assistance: Object.fromEntries(levels.map(row => [row.name, row.assistance]))};
  const before = set[0]?.update > steps[0].update ? ` It was switched on in round ${set[0].update}; before that the starts were a fixed mix.` : "";
  chart("rl-assistance", {title: "Assistance setting", about: `What each kind of task is set to. Kinds at 0% lie on top of each other.${before}`, stepped: true,
    ...valueLines([...set, next], CATEGORIES.filter(([key]) => levels.some(row => row.name === key)).map(([key, name, color]) => [step => step.assistance[key], name, color]), value => known(value) ? percent(value) : "—")});
  chart("rl-categories", {title: "Success by kind of task", about: "Not a score: it also depends on the assistance and on which starts came up.", top: 1, ...shareLines(steps, "categories", CATEGORIES)});
}

function cycles(data) {
  assistance(data);
  const {steps} = data, seconds = value => `${fixed(value)} s`, plain = value => fixed(value, value < 10 ? 2 : 0), minutes = value => `${fixed(value, value % 1 ? 1 : 0)} min`;
  byId("rl-practice-note").textContent = "Success here is not a score: the starts change every round, and hard ones are picked on purpose. Of tries that work, faster and smoother ones earn more. Starts that never work go to the planner for corrections.";
  chart("rl-way", {title: "How far back the tries start", about: "Average share of the way it does itself. 100% is from rest, 0% is at the hard part, for a grasp as the gripper closes. It should rise as the model gets better.", top: 1,
    ...valueLines(steps, [["all", "all tries", COLORS[0]], ["under 40", "under 40 pieces", COLORS[1]], ["40 to 79", "40 to 79 pieces", COLORS[2]], ["80 and more", "80 and more pieces", COLORS[3]]].map(([key, name, color]) => [step => step.way?.[key], name, color]), percent)});
  chart("rl-by-start", {title: "Success from rest and from later starts", about: "Share of tries that work. From rest is the whole task.", top: 1, ...shareLines(steps, "by_start", [["rest", "from rest", COLORS[1]], ["later", "started later", COLORS[0]]])});
  chart("rl-front", {title: "How long a successful try takes", about: "From the start to the end of the task. Lower is better, for the same kind of tasks.", ...valueLines(steps, [[step => step.success_s, "seconds", COLORS[0]]], seconds)});
  chart("rl-sizes", {title: "By the size of the pile", about: "Share of tries that work.", top: 1, ...shareLines(steps, "sizes", [["under 40", "under 40 pieces", COLORS[1]], ["40 to 79", "40 to 79 pieces", COLORS[2]], ["80 and more", "80 and more pieces", COLORS[3]]])});
  chart("rl-wobble", {title: "How much the hand wobbles", about: "Sudden changes between moments that follow each other. Lower is smoother.", ...valueLines(steps, [[step => step.wobble, "wobble", COLORS[4]]], value => `${fixed(value, 2)}°`)});
  byId("rl-way").hidden = !steps.some(step => known(step.way?.all) && step.way.all < 1);  // Without the lengths of the tasks only tries from rest are known.
  const lessons = byId("rl-loss-action").closest?.("section");
  if (lessons) lessons.hidden = !steps.some(step => step.lessons);
  for (const [name, title, about] of [["action", "Movement", "How far its movements are from the planner's."], ["mask", "Mask of the told piece", "How well it finds the pixels of the piece it is told to take."], ["box", "Position of the pieces", "How well it knows where the pieces are."], ["depth", "Depth", "How well it judges distances."]]) {
    chart(`rl-loss-${name}`, {title, about, ...valueLines(steps, [[step => step.losses.ordinary[name], "ordinary recordings", COLORS[0]], [step => step.losses.corrections[name], "corrections", COLORS[3]]], plain)});
  }
  const parts = [["deciding", "model decides", COLORS[0]], ["waiting", "waiting for pictures or physics", COLORS[2]], ["learning", "learning from the tries", COLORS[4]], ["lessons", "planner lessons", COLORS[1]], ["rest", "everything else", "#6a7280"]];
  chart("rl-parts", {title: "Where the time goes", about: "Minutes per round. The biggest part is worked on first.", label: minutes, stacks: steps.map(step => ({round: step.update, parts: parts.map(([key, , color]) => [(step.parts[key] ?? 0) / 60, color])})),
    legend: parts.map(([, name, color]) => ({name, color})), tips: steps.map(step => [step.update, [`Round ${step.update}: ${fixed(step.seconds / 60)} min`, ...parts.map(([key, name]) => `${name}: ${fixed(step.parts[key], 0)} s`)].join("\n")])});
  chart("rl-hourly", {title: "Tries an hour", about: "While it is trying. Higher is better.", ...valueLines(steps, [[step => step.attempts_an_hour, "tries an hour", COLORS[1]]], value => fixed(value, 0))});
  chart("rl-gpu", {title: "How busy the GPU is", about: "Low while trying means that it waits for something else.", top: 1, ...valueLines(steps, [[step => step.gpu_play, "while trying", COLORS[0]], [step => step.gpu_learn, "while learning", COLORS[4]]], percent)});
  chart("rl-batch", {title: "Tries decided at once", about: "Average number in one pass through the model. More is faster.", ...valueLines(steps, [[step => step.batch, "tries", COLORS[2]]], value => fixed(value))});
  chart("rl-outside", {title: "Cut-off part of the learning signal", about: "Share of decisions whose probability changed more than a step should use. Above about a third, the steps are too big.", top: 1, ...valueLines(steps, [[step => step.outside, "share", COLORS[3]]], percent)});
}

function practice(data) {
  const {steps, rounds} = data, at = step => `Round ${step.update}`, turns = data.style === "cycles";
  chart("rl-practice", turns
    ? {title: "Successful tries", about: "By task.", top: 1, ...shareLines(steps, "successes", [["grasp", "grasp", COLORS[0]], ["place", "place", COLORS[1]], ["push", "push", COLORS[2]], ["view", "view", COLORS[4]]])}
    : {title: "Successful attempts", about: "By where the attempt started.", top: 1, rounds, ...shareLines(steps, "successes", PLACES)});
  const staged = steps.filter(step => step.stages);
  chart("rl-stages", {title: "How far attempts get", about: "Share of each round's attempts.", top: 1, rounds,
    stacks: staged.map(step => { const sum = Object.values(step.stages).reduce((a, b) => a + b, 0); return {round: step.update, parts: STAGES.map(([stage, , color]) => [step.stages[stage] / sum, color])}; }),
    legend: STAGES.filter(([stage]) => stage !== "error" || staged.some(step => step.stages.error)).map(([, name, color]) => ({name, color})),
    tips: staged.map(step => [step.update, [at(step), ...STAGES.filter(([stage]) => step.stages[stage]).map(([stage, name]) => `${name}: ${step.stages[stage]}`)].join("\n")])});
  if (!turns) chart("rl-front", {title: "Starting point", about: "Seconds before gripping. Higher is harder. It moves up when more than 70% succeed, and back below 30%.", rounds, label: value => `${fixed(value, 1)} s`,
    series: [{name: "start", color: COLORS[0], points: steps.map(step => [step.update, step.before_s])}], tips: steps.map(step => [step.update, `${at(step)}\n${fixed(step.before_s, 2)} s before gripping`])});
  const judged = steps.filter(step => step.verdicts), each = data.each || 8;
  const verdicts = [["all_pass", `all pass (${each}/${each})`, "#9bdc5c"], ["mixed", `mixed (1–${each - 1}/${each})`, COLORS[0]], ["too_hard", `too hard (0/${each})`, "#8a4650"]];
  chart("rl-mixed", {title: "Difficulty of the problems", about: `Each problem is tried ${each} times. Mixed ones teach the most.`, top: 1, rounds,
    stacks: judged.map(step => { const sum = Object.values(step.verdicts).reduce((a, b) => a + b, 0); return {round: step.update, parts: verdicts.map(([kind, , color]) => [step.verdicts[kind] / sum, color])}; }),
    legend: verdicts.map(([, name, color]) => ({name, color})),
    tips: judged.map(step => [step.update, [at(step), ...verdicts.map(([kind, name]) => `${name}: ${step.verdicts[kind]} problems`)].join("\n")])});
}

function health(data) {
  const {steps, rounds} = data, at = step => `Round ${step.update}`;
  chart("rl-change", {title: "How much each round changes the model", about: "Average change in how likely it finds the actions it tried. A step over the limit is undone and retried at half the size.", rounds, label: value => fixed(value, 2),
    limit: data.most_change ? {value: data.most_change, name: "limit"} : null, series: [{name: "change", color: COLORS[4], points: steps.map(step => [step.update, step.change])}],
    tips: steps.map(step => [step.update, `${at(step)}\nchange ${fixed(step.change, 3)}\nlearning rate ${step.learning_rate ?? "—"}${step.tries > 1 ? `\n${step.tries} tries` : ""}${step.undone ? "\nundone" : step.why ? `\n${step.why}` : ""}`])});
  byId("rl-time").hidden = data.style === "cycles";  // Those runs show it in more detail under "Speed".
  if (!byId("rl-time").hidden) chart("rl-time", {title: "Time per round", about: "It takes longer while Gallery pictures are being made.", rounds, label: value => `${fixed(value, value % 1 ? 1 : 0)} min`,
    stacks: steps.map(step => ({round: step.update, parts: [[(step.play_s ?? 0) / 60, COLORS[0]], [(step.learn_s ?? 0) / 60, COLORS[4]]]})), legend: [{name: "practising", color: COLORS[0]}, {name: "learning", color: COLORS[4]}],
    tips: steps.map(step => [step.update, `${at(step)}\npractising ${duration(step.play_s)}\nlearning ${duration(step.learn_s)}\n${fixed(step.attempts_an_hour, 0)} attempts an hour`])});
  if (!steps.length) { byId("rl-rounds").replaceChildren(); return; }
  table("rl-rounds", ["Round", "Succeeded", "Useful starts", "Change", "Learning rate", "Kept", "Time", "Attempts an hour", data.style === "cycles" ? "GPU memory used" : "Least free memory"], steps.slice(-8).reverse().map(step => {
    const sum = Object.values(step.successes).reduce((a, b) => [a[0] + b[0], a[1] + b[1]], [0, 0]);
    return {cells: [`${step.update}`, sum.join(" / "), `${step.mixed ?? "—"} / ${step.groups ?? "—"}`, fixed(step.change, 3), `${step.learning_rate ?? "—"}`, step.applied ? step.tries > 1 ? `yes, try ${step.tries}` : "yes" : [step.undone ? "undone" : step.why || "no", "down"], duration(step.seconds), fixed(step.attempts_an_hour, 0), known(step.memory_gb ?? step.least_memory_gb) ? `${fixed(step.memory_gb ?? step.least_memory_gb, 0)} GB` : "—"]};
  }));
}

function show(data) {
  const state = byId("rl-state");
  if (!data.run) { state.textContent = "No reinforcement learning run yet."; return; }
  state.textContent = sentence(data);
  state.className = `rl-state ${data.active && data.state !== "finished" ? "active" : data.state === "finished" ? "" : "bad"}`;
  const clock = seconds => new Date(seconds * 1000).toLocaleString([], {weekday: "short", hour: "numeric", minute: "2-digit"});
  byId("rl-detail").textContent = [`Run ${data.run}${data.command ? `, practising to ${data.command}` : ""}`, known(data.started) ? `started ${clock(data.started)}` : "", data.ended ? `Ended: ${data.ended}` : "", `last sign of life ${new Date(data.heartbeat * 1000).toLocaleTimeString()}`].filter(Boolean).join(" · ");
  numbers(data);
  round(data);
  for (const box of document.querySelectorAll(".rl-cycles")) box.hidden = data.style !== "cycles";
  validation(data);
  practice(data);
  if (data.style === "cycles") cycles(data);
  health(data);
}

let newest = null;  // What is shown now. Charts take their width from the page, so a section that opens is drawn again.

async function refresh() {
  try {
    const response = await fetch(`${document.documentElement.dataset.basePath || ""}/api/rl-training`, {cache: "no-store"});
    if (!response.ok) throw new Error(response.status);
    newest = await response.json();
    show(newest);
  } catch (error) {
    byId("rl-detail").textContent = `Could not refresh (${error.message}). What is shown may be old.`;
  } finally {
    setTimeout(refresh, 5000);
  }
}

// Every section with a heading can be closed by a click on it. The browser remembers which ones are.
function foldable() {
  const key = "lego-closed-sections";
  let closed = [];
  try { closed = JSON.parse(localStorage.getItem(key)) || []; } catch { /* Without storage they are only open again after a reload. */ }
  for (const heading of document.querySelectorAll("main.rl section > h2:first-child")) {
    const section = heading.parentElement, name = `${section.parentElement.id}: ${heading.id || heading.textContent}`;
    const set = shut => { section.classList.toggle("closed", shut); heading.setAttribute("aria-expanded", String(!shut)); };
    const turn = () => {
      const shut = !section.classList.contains("closed");
      set(shut);
      closed = shut ? [...closed, name] : closed.filter(other => other !== name);
      try { localStorage.setItem(key, JSON.stringify(closed)); } catch { /* As above. */ }
      if (!shut && newest) show(newest);
    };
    heading.setAttribute("role", "button");
    heading.tabIndex = 0;
    heading.addEventListener("click", turn);
    heading.addEventListener("keydown", event => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); turn(); } });
    set(closed.includes(name));
  }
}

if (typeof module !== "undefined") module.exports = {beginning, duration, moveWords, roundTime, sentence, show, startName, tick, total};
else { foldable(); refresh(); }
