const {test} = require("node:test");
const assert = require("node:assert/strict");
const vm = require("node:vm");
const fs = require("node:fs");

const NOW = Date.parse("2026-12-26T18:00:00Z"); // 10:00 AM Pacific

async function renderPlan(payload, ok = true) {
  class Element {
    constructor(tag) { this.tag = tag; this.children = []; this.style = {}; this.hidden = false; }
    append(...children) { this.children.push(...children); }
    replaceChildren(...children) { this.children = children; }
    setAttribute(name, value) { this[name] = value; }
    get text() { return [this.textContent || "", ...this.children.map(child => child.text)].join(" ").replace(/\s+/g, " ").trim(); }
  }
  const elements = new Map();
  const document = {
    documentElement: {dataset: {basePath: "/lego-robot"}},
    getElementById(id) {
      if (!elements.has(id)) elements.set(id, new Element());
      return elements.get(id);
    },
    createElement(tag) { return new Element(tag); },
  };
  class FixedDate extends Date { static now() { return NOW; } }
  vm.runInNewContext(fs.readFileSync(require.resolve("../src/so101/dashboard/plan.js"), "utf8"), {
    document, Intl, Date: FixedDate, setInterval() {},
    fetch: async url => {
      assert.equal(url, "/lego-robot/api/plan");
      return {ok, json: async () => payload};
    },
  });
  await new Promise(resolve => setImmediate(resolve));
  return elements;
}

const plan = {
  updated: "2026-12-26T17:30:00Z", summary: "Step 670 is best.", lanes: {train: "Training", data: "Data"},
  events: [
    {start: "2026-12-26T20:30:00Z", end: "2026-12-26T21:00:00Z", lane: "train", state: "planned", title: "Test F", text: "Depth."},
    {start: "2026-12-26T17:45:00Z", end: "2026-12-26T18:15:00Z", lane: "train", state: "running", title: "Test D", text: "Closing."},
    {start: "2026-12-26T17:00:00Z", end: "2026-12-26T17:30:00Z", lane: "train", state: "planned", title: "Test C", text: "Turns."},
    {start: "2026-12-26T20:45:00Z", end: "2026-12-26T21:00:00Z", lane: "train", state: "planned", title: "Overlap", short: "O"},
    {start: "2026-12-25T22:26:00Z", end: "2026-12-25T23:07:00Z", lane: "train", state: "best", title: "Round two", text: "Corrections.", result: "45 of 106."},
    {start: "2026-12-26T03:52:00Z", end: "2026-12-26T04:31:00Z", lane: "train", state: "stopped", title: "Round three", text: "Turned.", result: "21 of 106."},
  ],
  later: [{title: "RL again", text: "Later."}],
};

test("open events are listed in time order, history newest first under its Pacific day", async () => {
  const elements = await renderPlan(plan);
  assert.deepEqual(elements.get("plan-next").children.map(row => row.children[1].children[0].textContent), ["Test C", "Test D", "Test F"]);
  assert.equal(elements.get("plan-running").text, "Test D Closing.");
  const history = elements.get("plan-history").children;
  assert.equal(history[0].textContent, "Friday, December 25"); // 03:52 UTC on the 26th is still the 25th in Seattle.
  assert.equal(history.length, 2);
  assert.match(history[1].children[0].text, /^7:52 PM – 8:31 PM Round three .* Stopped$/);
  assert.match(history[1].children[1].text, /Round two .* Best model$/);
  assert.equal(elements.get("plan-later-section").hidden, false);
});

test("a planned event whose start has passed is not shown as having happened", async () => {
  const rows = (await renderPlan(plan)).get("plan-next").children;
  assert.match(rows[0].text, /Not confirmed yet$/);
  assert.match(rows[1].text, /^since 9:45 AM, until ~10:15 AM .* Running$/);
  assert.match(rows[2].text, /^~12:30 PM – 1:00 PM .* Planned$/);
});

test("overlapping bars get separate rows and old events stay out of the chart", async () => {
  const lane = (await renderPlan(plan)).get("plan-chart").children[1];
  const bars = lane.children.slice(1);
  assert.equal(bars.length, 4);
  assert.notEqual(bars[2].style.top, bars[3].style.top);
  assert.equal(bars[0].style.top, bars[2].style.top);
  assert.equal(bars[3].textContent, "O"); // Narrow and without a text: a short label, and nothing to jump to.
  assert.equal(bars[3].href, undefined);
  assert.equal(bars[2].href, "#plan-event-0");
});

test("an old plan says so and an error is shown", async () => {
  const old = await renderPlan({...plan, updated: "2026-12-26T12:00:00Z"});
  assert.match(old.get("plan-updated").textContent, /6 hours ago, so it may be out of date/);
  const missing = await renderPlan({error: "No training plan has been published yet"}, false);
  assert.equal(missing.get("plan-updated").textContent, "Plan unavailable: No training plan has been published yet");
});
