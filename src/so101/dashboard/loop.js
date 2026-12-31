/* global document, fetch, setInterval, ResizeObserver, module, chart, share, percent, fixed */
"use strict";
// Attempts made between blocks of training, shown on the plan page. Everything comes from /api/loop: the newest run's plays.jsonl, one row a round.
// Charts are those of rl.js, loaded before this file.

const LOOP_MEAN = 4;  // Rounds averaged for the thick lines: a single round has some 45 places, so chance moves it by 14 points.
const LOOP_COMMANDS = [["place", "#9bdc5c"], ["grasp", "#7cc4ff"], ["push", "#e7c04f"]];

// Of the last ``size`` rounds up to each one: the sum of ``part`` over that of ``whole``, for one command. Rounds without it are left out.
function loopMean(rounds, command, part, whole = "played", size = LOOP_MEAN) {
  const rows = rounds.filter(row => row.commands?.[command]?.[whole]);
  return rows.map((row, i) => {
    const some = rows.slice(Math.max(0, i + 1 - size), i + 1).map(one => one.commands[command]);
    return [row.round, some.reduce((sum, one) => sum + (one[part] ?? 0), 0) / some.reduce((sum, one) => sum + one[whole], 0)];
  });
}

// The mean of a value that a round gives per play, weighted by the plays.
function loopPerPlay(rounds, command, name, size = LOOP_MEAN) {
  const weighted = rounds.map(row => ({...row, commands: {[command]: {played: row.commands?.[command]?.played, sum: (row.commands?.[command]?.[name] ?? 0) * (row.commands?.[command]?.played ?? 0)}}}));
  return loopMean(weighted, command, "sum", "played", size);
}

function loopTip(row) {
  const lines = LOOP_COMMANDS.filter(([name]) => row.commands?.[name]?.played).map(([name]) => {
    const one = row.commands[name];
    return `${name}: ${one.succeeded} of ${one.played}${one.held_at_first_try === undefined ? "" : `, held at the first try ${one.held_at_first_try}`}`;
  });
  return [`round ${row.round}, after ${row.step} steps`, ...lines].join("\n");
}

if (typeof module !== "undefined") module.exports = {loopMean, loopPerPlay, loopTip};
else {
  const draw = data => {
    const section = document.getElementById("loop-section"), rounds = data.rounds || [];
    section.hidden = !rounds.length;
    if (!rounds.length || document.getElementById("plan-view").hidden) return;
    const last = rounds.at(-1), played = rounds.reduce((sum, row) => sum + (row.plays || 0), 0);
    document.getElementById("loop-note").textContent = `Between two blocks of training it tries about ${last.plays} tasks it has never played, mostly in crowded piles. The planner corrects what fails, and that becomes the next lessons. `
      + `${played} attempts so far. Thick lines average ${LOOP_MEAN} rounds; a single round (thin) differs a lot by chance.`;
    const there = LOOP_COMMANDS.filter(([name]) => rounds.some(row => row.commands?.[name]?.played)), tips = rounds.map(row => [row.round, loopTip(row)]);
    const pair = values => there.flatMap(([name, color]) => values(name).map((points, i) => ({name, color: i ? `${color}55` : color, strong: !i, points}))).filter(line => line.points.length);
    const legend = there.map(([name, color]) => ({name, color}));
    chart("loop-success", {title: "Tasks that succeed", about: "By round. Higher is better.", top: 1, tips, legend, series: pair(name => [loopMean(rounds, name, "succeeded"), loopMean(rounds, name, "succeeded", "played", 1)])});
    const gripping = there.filter(([name]) => name !== "push");
    chart("loop-first", {title: "Holds the piece at the first try", about: "Share of all attempts. Higher is better.", top: 1, tips, legend: gripping.map(([name, color]) => ({name, color})),
      series: pair(name => name === "push" ? [] : [loopMean(rounds, name, "held_at_first_try"), loopMean(rounds, name, "held_at_first_try", "played", 1)])});
    chart("loop-empty", {title: "Fingers closed on nothing, per attempt", about: "Lower is better.", tips, label: value => fixed(value), legend: gripping.map(([name, color]) => ({name, color})),
      series: pair(name => name === "push" ? [] : [loopPerPlay(rounds, name, "empty_closings_a_play"), loopPerPlay(rounds, name, "empty_closings_a_play", 1)])});
  };
  let latest = {};
  const load = async () => {
    try {
      const response = await fetch(`${document.documentElement.dataset.basePath || ""}/api/loop`, {cache: "no-store"});
      if (response.ok) draw(latest = await response.json());
    } catch { /* The next minute may do better; the plan above says when the server is away. */ }
  };
  load();
  setInterval(load, 60e3);
  let width = 0;
  new ResizeObserver(([{contentRect}]) => {  // A hidden part of the page has no width to draw a chart for; this tells when it is shown.
    if (contentRect.width && contentRect.width !== width) draw(latest);
    width = contentRect.width;
  }).observe(document.getElementById("plan-view"));
}
