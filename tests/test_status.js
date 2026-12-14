const {test} = require("node:test");
const assert = require("node:assert/strict");
const vm = require("node:vm");
const fs = require("node:fs");

async function renderStatus(payload) {
  class Element {
    constructor(tag) { this.tag = tag; this.children = []; this.hidden = false; }
    append(...children) { this.children.push(...children); }
    replaceChildren(...children) { this.children = children; }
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
  vm.runInNewContext(fs.readFileSync(require.resolve("../src/so101/dashboard/status.js"), "utf8"), {
    document,
    fetch: async url => {
      assert.equal(url, "/lego-robot/api/status");
      return {ok: true, json: async () => payload};
    },
  });
  await new Promise(resolve => setImmediate(resolve));
  return elements;
}

test("overview renders one independent text-safe line per active session", async () => {
  const elements = await renderStatus({summary: "Rust integration is blocked.", active_sessions: [
    {name: "Coordinator", activity: "Publishing status."},
    {name: "<script>worker</script>", activity: "Waiting for Oxide host support."},
  ]});
  assert.equal(elements.get("status-summary").children[0].children[0], "Rust integration is blocked.");
  const list = elements.get("status-sessions");
  assert.equal(list.hidden, false);
  assert.equal(list.children.length, 2);
  assert.equal(list.children[0].tag, "li");
  assert.equal(list.children[0].children[0].textContent, "Coordinator");
  assert.equal(list.children[0].children[1], " — Publishing status.");
  assert.equal(list.children[1].children[0].textContent, "<script>worker</script>");
  assert.equal(list.children[1].children[1], " — Waiting for Oxide host support.");
});

test("old status payloads and empty session lists omit the session block", async () => {
  for (const payload of [{summary: "Legacy"}, {summary: "Idle", active_sessions: []}]) {
    const elements = await renderStatus(payload);
    assert.equal(elements.get("status-sessions").hidden, true);
    assert.equal(elements.get("status-sessions").children.length, 0);
  }
});
