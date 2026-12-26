/* global document, fetch, setTimeout, clearTimeout, location, addEventListener, module, require */
"use strict";
// Training on recordings. Everything comes from /api/sft-training; see so101.sft_training_dashboard. Charts are those of rl.js, loaded before this file.

const SMOOTH = 25;  // Steps averaged for the training lines; single batches differ a lot.
const COMMANDS = [["grasp", "#7cc4ff"], ["place", "#9bdc5c"], ["push", "#e7c04f"], ["view", "#ff9b7d"]];

// The mean of the last ``size`` known values at every step.
function smooth(points, size = SMOOTH) {
  const recent = [];
  let sum = 0;
  return points.filter(point => typeof point[1] === "number").map(([step, value]) => {
    recent.push(value);
    sum += value;
    if (recent.length > size) sum -= recent.shift();
    return [step, sum / recent.length];
  });
}

function sftSentence(data) {
  const step = data.steps?.at(-1)?.step ?? 0, of = data.total ? ` of ${data.total.toLocaleString("en-US")}` : "";
  switch (data.state) {
    case "loading": return "Starting: loading the model and the recordings";
    case "training": return `Training: step ${step.toLocaleString("en-US")}${of}`;
    case "testing": return `Testing on validation piles after step ${step.toLocaleString("en-US")}${of}`;
    case "finished": return `Finished after ${step.toLocaleString("en-US")} steps`;
    case "no sign of life": return "No sign of life from the trainer";
    default: return `Not running: ${data.state}`;
  }
}

function secondsLeft(data) {
  const last = (data.steps || []).slice(-50).map(row => row.seconds).filter(value => typeof value === "number").sort((a, b) => a - b);
  return last.length && data.total ? last[Math.floor(last.length / 2)] * Math.max(0, data.total - data.steps.at(-1).step) : null;
}

// Which part of the page is shown: what the address asks for, else what ran last.
function chosenView(hash, latest) {
  if (hash.startsWith("#plan")) return "plan"; // Also the addresses of single entries.
  return ["#sft", "#rl"].includes(hash) ? hash.slice(1) : latest ? "sft" : "rl";
}

if (typeof module !== "undefined") module.exports = {chosenView, secondsLeft, sftSentence, smooth};
else {
  const {length} = COMMANDS;
  let timer = null;

  const overTests = (data, id, options, all, each, label) => {
    const tests = data.tests || [];
    const names = COMMANDS.filter(([name]) => tests.some(test => known(test[each]?.[name])));
    chart(id, {...options, label, rounds: data.total, empty: "The first test has not finished yet.",
      series: [{name: "all together", color: "#ffffff", strong: true, points: tests.map(test => [test.step, test[all]])}, ...names.map(([name, color]) => ({name, color, points: tests.map(test => [test.step, test[each]?.[name]])}))].slice(0, length + 1),
      tips: tests.filter(test => known(test[all])).map(test => [test.step, [test.step ? `after step ${test.step}` : "before this training", `all together: ${label(test[all])}`, ...names.map(([name]) => `${name}: ${label(test[each]?.[name])}`)].join("\n")])});
  };

  const overSteps = (data, id, options, lines, label) => {
    const drawn = lines.map(([name, key, color]) => ({name, color, points: smooth((data.steps || []).map(row => [row.step, row[key]]))})).filter(line => line.points.length);
    const at = drawn.map(line => new Map(line.points));
    chart(id, {...options, label, rounds: data.total, series: drawn, empty: "Nothing yet. This fills in with the first steps.",
      tips: (data.steps || []).filter(row => row.step % 10 === 0).map(row => [row.step, [`step ${row.step}`, ...drawn.map((line, i) => `${line.name}: ${label(at[i].get(row.step))}`)].join("\n")])});
  };

  const showSft = data => {
    const state = byId("sft-state"), steps = data.steps || [], tests = data.tests || [];
    if (!data.run) { state.textContent = "No training on recordings yet."; return; }
    state.textContent = sftSentence(data);
    state.className = `rl-state ${data.active ? "active" : data.state === "finished" ? "" : "bad"}`;
    const clock = seconds => new Date(seconds * 1000).toLocaleString([], {weekday: "short", hour: "numeric", minute: "2-digit"});
    byId("sft-detail").textContent = [`Run ${data.run}`, known(data.started) ? `started ${clock(data.started)}` : "", data.error || "", `last sign of life ${new Date(data.heartbeat * 1000).toLocaleTimeString()}`].filter(Boolean).join(" · ");
    const boxes = [], [before, now] = [tests[0], tests.at(-1)], left = secondsLeft(data);
    if (steps.length) boxes.push(["Step", `${steps.at(-1).step.toLocaleString("en-US")}`, data.total ? `of ${data.total.toLocaleString("en-US")} in this round` : "in this run"]);
    if (known(left) && data.active) boxes.push(["Training time left", duration(left), `${fixed(steps.at(-1).seconds)} s per step, tests not counted`]);
    const followed = tests.filter(test => known(test.follows));
    if (followed.length) boxes.push(["Follows its target", fixed(followed.at(-1).follows, 2), followed.length > 1 ? `${fixed(followed[0].follows, 2)} before; 1 is like the planner` : "before this training; 1 is like the planner"]);
    if (now) boxes.push(["Error on ordinary recordings", `${fixed(now.degrees, 2)}°`, tests.length > 1 ? `${fixed(before.degrees, 2)}° before` : "before this training"]);
    if (known(data.memory_bytes)) boxes.push(["Most memory", `${fixed(data.memory_bytes / 1e9, 0)} GB`, "the trainer's own count"]);
    byId("sft-numbers").replaceChildren(...boxes.map(([name, value, note]) => el("div", {}, name, el("strong", {}, value), note)));

    const degrees = value => `${fixed(value)}°`, two = value => fixed(value, 2);
    overTests(data, "sft-follows", {title: "Does it go where it is told?", about: `Same moment, different targets${known(now?.states) || followed[0]?.states ? `, ${followed[0].states} moments` : ""}: how far its plans part after 1.7 s. 1 is like the planner, 0 means the target is ignored. Higher is better.`}, "follows", "follows_by", two);
    overTests(data, "sft-degrees", {title: "Does it still know the ordinary recordings?", about: `Average joint error of its plans${known(now?.windows) ? ` in ${now.windows} moments` : ""}. Lower is better.`}, "degrees", "degrees_by", degrees);
    overSteps(data, "sft-action", {title: "Movement error in training (action loss)", about: `Average of the last ${SMOOTH} steps. Corrections are harder, so their line is higher. Lower is better.`}, [["ordinary recordings", "action", COLORS[0]], ["planner corrections", "extra_action", COLORS[3]]], two);
    overSteps(data, "sft-box", {title: "Position error in training (box loss)", about: `How well it knows where the pieces are. Average of the last ${SMOOTH} steps. Lower is better.`}, [["ordinary recordings", "box", COLORS[0]], ["planner corrections", "extra_box", COLORS[3]]], two);
    overSteps(data, "sft-gradient", {title: "How hard each step pulls (gradient size)", about: "Before limiting; the limit is 10. Jumps mean unstable training."}, [["gradient size", "gradient", COLORS[4]]], value => fixed(value));
    overSteps(data, "sft-seconds", {title: "Time per step", about: "It rises when other work shares the GPU."}, [["seconds", "seconds", COLORS[1]]], value => `${fixed(value)} s`);
  };

  const refreshSft = async () => {
    clearTimeout(timer);
    try {
      const response = await fetch(`${document.documentElement.dataset.basePath || ""}/api/sft-training`, {cache: "no-store"});
      if (!response.ok) throw new Error(response.status);
      const data = await response.json(), view = chosenView(location.hash, data.run && data.latest);
      for (const name of ["sft", "rl", "plan"]) {
        byId(`${name}-view`).hidden = name !== view;
        byId(`${name}-link`).setAttribute("aria-current", name === view ? "page" : "false");
      }
      if (view === "sft") showSft(data);
    } catch (error) {
      byId("sft-detail").textContent = `Could not refresh (${error.message}). What is shown may be old.`;
    } finally {
      timer = setTimeout(refreshSft, 10000);
    }
  };
  addEventListener("hashchange", refreshSft);
  refreshSft();
}
