"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

class Element {
  constructor(tag = "div") {
    this.tagName = tag;
    this.children = [];
    this.attributes = {};
    this.hidden = false;
  }
  set textContent(value) { this.content = String(value); this.children = []; }
  get textContent() { return (this.content || "") + this.children.map(c => c.textContent).join(""); }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.content = ""; this.children = children; }
  setAttribute(name, value) { this.attributes[name] = value; }
  addEventListener() {}
}

async function review(geometry) {
  const elements = new Map();
  const routes = [];
  const body = {generated_at: "older-other-sections", seed: 7, geometry};
  const context = vm.createContext({
    document: {
      documentElement: {dataset: {basePath: "/lego-robot"}},
      getElementById(id) {
        if (!elements.has(id)) elements.set(id, new Element());
        return elements.get(id);
      },
      createElement: tag => new Element(tag),
    },
    navigator: {}, setTimeout,
    fetch: async route => {
      routes.push(route);
      return {ok: true, json: async () => body};
    },
  });
  vm.runInContext(fs.readFileSync(path.join(__dirname, "../src/so101/dashboard/review.js"), "utf8"), context);
  await new Promise(resolve => setImmediate(resolve));
  return {elements, routes};
}

function catalog() {
  return {
    schema: "catalog-review-v2", part: "Current catalog work", part_count: 2,
    generated_at: "fresh-catalog-time", notes: ["Source beside actual collision cells.", "New solid-stud part: independent checks and Rust test pending."],
    images: [
      {file: "current/3684a-comparison.png", caption: "3684a — independently checked hollow studs"},
      {file: "current/3684c-comparison.png", caption: "3684c — source/CAD only; Rust test pending"},
    ],
  };
}

test("current catalog retains the same flat figure/image/caption gallery", async () => {
  const {elements, routes} = await review(catalog());
  assert.deepEqual(routes, ["/lego-robot/api/review"]);
  const figures = elements.get("geometry-list").children;
  assert.equal(figures.length, 2);
  for (const figure of figures) {
    assert.equal(figure.tagName, "figure");
    assert.equal(figure.className, "geometry-figure");
    assert.equal(figure.children[0].tagName, "img");
    assert.equal(figure.children[1].tagName, "figcaption");
    assert.match(figure.children[0].attributes.src, /^\/lego-robot\/api\/review\/media\?path=geometry%2Fcurrent%2F3684[ac]-comparison.png$/);
  }
  assert.match(figures[1].children[1].textContent, /source\/CAD only; Rust test pending/);
});

test("current catalog labels do not imply smaller cell counts mean better or reuse old approximation notes", async () => {
  const {elements} = await review(catalog());
  assert.match(elements.get("geometry-chips").textContent, /2 recent parts/);
  assert.doesNotMatch(elements.get("geometry-chips").textContent, /original →|solid geoms|undefined/);
  assert.match(elements.get("geometry-about").textContent, /independent checks and Rust test pending/);
  assert.doesNotMatch(elements.get("geometry-about").textContent, /0\.04 mm|flat layers/);
  assert.ok(elements.get("geometry-chips").children.every(c => !/good|bad/.test(c.className)));
});

test("catalog refresh date is separate from unchanged older review sections", async () => {
  const {elements} = await review(catalog());
  assert.equal(elements.get("status").textContent, "Sample generated older-other-sections · seed 7 · catalog refreshed fresh-catalog-time");
  assert.match(elements.get("trajectory-empty").textContent, /No trajectory/);
  assert.match(elements.get("teacher-empty").textContent, /No scripted-vs-teacher/);
});

test("legacy geometry remains compatible until new manifest is published", async () => {
  const {elements} = await review({part: "legacy", original_geoms: 700, solid_geoms: 61, generated_at: "old", images: []});
  assert.match(elements.get("geometry-chips").textContent, /700 original → 61 solid geoms/);
  assert.match(elements.get("geometry-about").textContent, /0\.04 mm/);
  assert.doesNotMatch(elements.get("status").textContent, /catalog refreshed/);
});

test("absent geometry keeps the existing empty state", async () => {
  const {elements} = await review(undefined);
  assert.equal(elements.get("geometry-empty").hidden, false);
  assert.match(elements.get("geometry-empty").textContent, /No geometry comparison/);
  assert.equal(elements.get("geometry-list").children.length, 0);
});
