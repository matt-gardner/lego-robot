/* global document, fetch, Intl, setInterval */
"use strict";

{ // The page's other scripts use some of the same names.
// status/training-plan.json: {updated, summary, lanes: {id: label}, events: [event], later: [{title, text, state?}]}.
// An event is {start, end?, lane, title, short?, text?, result?, state}, with ISO times and one of STATES below.
// Without a text it is only drawn in the chart. ``short`` labels a bar too narrow for its title.
const planBase = document.documentElement.dataset.basePath || "";
const HOUR = 3600e3, BEFORE = 3 * HOUR, AHEAD = 24 * HOUR, STALE = 3 * HOUR;
const STATES = {planned: "Planned", running: "Running", done: "Done", best: "Best model", stopped: "Stopped", waiting: "Waiting for Matt", late: "Not confirmed yet"};

const part = options => new Intl.DateTimeFormat("en-US", {timeZone: "America/Los_Angeles", ...options});
const clock = part({hour: "numeric", minute: "2-digit"}), day = part({weekday: "long", month: "long", day: "numeric"});
const shortDay = part({weekday: "short"}), hourOnly = part({hour: "numeric"}), hourNumber = part({hour: "numeric", hourCycle: "h23"});

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

// A planned event whose start has passed is only a plan until someone writes down that it began.
function stateOf(event, now) {
  return event.state === "planned" && Date.parse(event.start) < now ? "late" : event.state;
}

function span(event, now) {
  const start = new Date(event.start), end = event.end && new Date(event.end);
  const about = event.state === "planned" ? "~" : "";
  const from = `${day.format(start) === day.format(new Date(now)) ? "" : `${shortDay.format(start)} `}${about}${clock.format(start)}`;
  if (event.state === "running") return `since ${from}${end ? `, until ~${clock.format(end)}` : ""}`;
  return end ? `${from} – ${clock.format(end)}` : from;
}

function item(event, now, id) {
  const row = element("li", "plan-item");
  if (id) row.id = id;
  if (event.start) {
    const time = element("time", "", span(event, now));
    time.dateTime = event.start;
    row.append(time);
  }
  const text = element("div");
  text.append(element("h3", "", event.title));
  if (event.text) text.append(element("p", "", event.text));
  if (event.result) text.append(element("p", "result", event.result));
  row.append(text);
  const state = event.start ? stateOf(event, now) : event.state;
  if (state && state !== "done") row.append(element("span", `plan-pill ${state}`, STATES[state] || state));
  return row;
}

// Overlapping events of one lane go onto separate rows.
function packRows(events) {
  const ends = [];
  return events.map(event => {
    let row = ends.findIndex(end => end <= event.from);
    if (row < 0) row = ends.length;
    ends[row] = event.to;
    return {...event, row};
  });
}

function chart(plan, now) {
  const first = Math.floor((now - BEFORE) / HOUR) * HOUR, last = first + BEFORE + AHEAD + HOUR;
  const place = time => 100 * (time - first) / (last - first);
  const hours = element("div", "plan-hours");
  for (let time = first; time < last; time += HOUR) {
    const number = Number(hourNumber.format(new Date(time)));
    if (number % 3) continue;
    const mark = element("div", "plan-hour", number ? hourOnly.format(new Date(time)) : shortDay.format(new Date(time)));
    mark.style.left = `${place(time)}%`;
    hours.append(mark);
  }
  const lanes = Object.entries(plan.lanes).map(([id, label]) => {
    const events = packRows(plan.events.map((event, index) => ({
      ...event, index, from: Date.parse(event.start), to: Date.parse(event.end) || (event.state === "running" ? now : Date.parse(event.start) + HOUR / 4),
    })).filter(event => event.lane === id && event.to > first && event.from < last).sort((a, b) => a.from - b.from));
    const lane = element("div", "plan-lane");
    lane.style.height = `${18 + 31 * Math.max(1, ...events.map(event => event.row + 1))}px`;
    lane.append(element("span", "", label));
    for (const event of events) {
      const left = place(Math.max(event.from, first)), width = place(Math.min(event.to, last)) - left;
      const bar = element(event.text ? "a" : "span", `plan-bar ${event.state}${width < 6 ? " short" : ""}`, width < 6 ? event.short || "" : event.title);
      if (event.text) bar.href = `#plan-event-${event.index}`;
      bar.title = `${event.title} (${span(event, now)})`;
      bar.setAttribute("aria-label", bar.title);
      Object.assign(bar.style, {left: `${left}%`, width: `max(8px, ${width}%)`, top: `${9 + 31 * event.row}px`});
      lane.append(bar);
    }
    return lane;
  });
  const line = element("div", "plan-nowline");
  line.style.left = `${place(now)}%`;
  hours.append(line);
  return [hours, ...lanes];
}

function render(plan, now) {
  const $ = id => document.getElementById(id);
  const age = now - Date.parse(plan.updated);
  $("plan-updated").textContent = `Updated ${day.format(new Date(plan.updated))}, ${clock.format(new Date(plan.updated))}${age > STALE ? `. That is ${Math.round(age / HOUR)} hours ago, so it may be out of date.` : ""}`;
  $("plan-updated").className = `plan-muted${age > STALE ? " stale" : ""}`;
  $("plan-summary").textContent = plan.summary;
  const listed = plan.events.map((event, index) => ({...event, index})).filter(event => event.text);
  const start = (a, b) => Date.parse(a.start) - Date.parse(b.start);
  $("plan-running").replaceChildren(...listed.filter(event => event.state === "running").sort(start).map(event => {
    const block = element("div");
    block.append(element("strong", "", event.title), element("p", "", event.text));
    return block;
  }));
  $("plan-chart").replaceChildren(...chart(plan, now));
  const open = listed.filter(event => ["running", "planned", "waiting"].includes(event.state)).sort(start);
  $("plan-next").replaceChildren(...open.map(event => item(event, now, `plan-event-${event.index}`)));
  $("plan-later-section").hidden = !(plan.later || []).length;
  $("plan-later").replaceChildren(...(plan.later || []).map(entry => item(entry, now)));
  const days = new Map();
  for (const event of listed.filter(event => !open.includes(event)).sort((a, b) => start(b, a))) {
    const name = day.format(new Date(event.start));
    if (!days.has(name)) days.set(name, []);
    days.get(name).push(event);
  }
  $("plan-history").replaceChildren(...[...days].flatMap(([name, done]) => {
    const list = element("ol", "plan-list");
    // The day is already in the heading.
    list.append(...done.map(event => item(event, Date.parse(event.start), `plan-event-${event.index}`)));
    return [element("h3", "plan-day", name), list];
  }));
}

async function loadPlan() {
  try {
    const response = await fetch(`${planBase}/api/plan`, {cache: "no-store"});
    const body = await response.json();
    if (!response.ok) throw new Error(body.error || response.statusText);
    render(body, Date.now());
  } catch (error) {
    document.getElementById("plan-updated").textContent = `Plan unavailable: ${error.message}`;
  }
}

loadPlan();
setInterval(loadPlan, 60e3);
}
