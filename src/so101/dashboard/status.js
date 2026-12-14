/* global document, fetch */
"use strict";

// Each area is a markdown file: "# Title", then "key: value" lines (state, design, owner),
// then a summary paragraph and "## Heading" blocks of "- " bullets.
const statusBase = document.documentElement.dataset.basePath || "";
const $ = id => document.getElementById(id);

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function inline(text) {
  const node = document.createElement("span");
  const pattern = /\*\*([^*]+)\*\*|`([^`]+)`|\[([^\]]+)\]\(([^)\s]+)\)/g;
  let last = 0;
  for (const match of text.matchAll(pattern)) {
    node.append(text.slice(last, match.index));
    if (match[1]) node.append(element("strong", "", match[1]));
    else if (match[2]) node.append(element("code", "", match[2]));
    else {
      const link = element("a", "", match[3]);
      link.href = /^[a-z]+:/.test(match[4]) ? match[4] : `${statusBase}${match[4]}`;
      node.append(link);
    }
    last = match.index + match[0].length;
  }
  node.append(text.slice(last));
  return node;
}

function parseArea(id, markdown) {
  const area = {id, title: id, meta: {}, summary: [], blocks: []};
  let inHeader = true;
  for (const raw of markdown.split("\n")) {
    const line = raw.trim();
    if (!line) { inHeader = false; continue; }
    if (line.startsWith("# ")) { area.title = line.slice(2); continue; }
    const meta = inHeader && line.match(/^([a-z_]+):\s*(.*)$/);
    if (meta) { area.meta[meta[1]] = meta[2]; continue; }
    inHeader = false;
    if (line.startsWith("## ")) area.blocks.push({heading: line.slice(3), items: []});
    else if (line.startsWith("- ") && area.blocks.length) area.blocks.at(-1).items.push(line.slice(2));
    else area.summary.push(line);
  }
  return area;
}

function renderArea(area) {
  const state = area.meta.state || "idle";
  const card = element("section", `area ${state}`);
  card.id = `area-${area.id}`;
  const head = element("div", "area-head");
  head.append(element("h2", "", area.title));
  const meta = element("div", "area-meta");
  if (area.meta.design) {
    const link = element("a", "", "design doc");
    link.href = `${statusBase}/design#${area.meta.design}`;
    meta.append(link);
  }
  meta.append(element("span", `pill ${state}`, state));
  head.append(meta);
  card.append(head);
  if (area.summary.length) { const p = element("p"); p.append(inline(area.summary.join(" "))); card.append(p); }
  if (area.blocks.length) {
    const blocks = element("div", "area-blocks");
    for (const block of area.blocks) {
      const wrap = element("div");
      wrap.append(element("h3", block.heading.toLowerCase(), block.heading));
      const ul = element("ul");
      for (const item of block.items) { const li = element("li"); li.append(inline(item)); ul.append(li); }
      wrap.append(ul);
      blocks.append(wrap);
    }
    card.append(blocks);
  }
  if (area.meta.owner) card.append(element("div", "owner", `Owner: ${area.meta.owner}`));
  return card;
}

fetch(`${statusBase}/api/status`, {cache: "no-store"}).then(async response => {
  const body = await response.json();
  if (!response.ok) throw new Error(body.error || response.statusText);
  $("status-updated").textContent = `Updated ${body.updated || "unknown"}`;
  $("status-summary").replaceChildren(inline(body.summary || ""));
  const sessions = body.active_sessions || [];
  $("status-sessions").hidden = !sessions.length;
  $("status-sessions").replaceChildren(...sessions.map(session => {
    const li = element("li");
    li.append(element("strong", "", session.name), ` — ${session.activity}`);
    return li;
  }));
  const asks = body.waiting_on_matt || [];
  $("status-ask").hidden = !asks.length;
  $("status-ask-list").replaceChildren(...asks.map(text => { const li = element("li"); li.append(inline(text)); return li; }));
  const areas = (body.sections || []).map(section => parseArea(section.id, section.markdown));
  $("status-index").replaceChildren(...areas.map(area => {
    const link = element("a");
    link.href = `#area-${area.id}`;
    link.append(element("span", `dot ${area.meta.state || "idle"}`), area.title);
    return link;
  }));
  $("status-areas").replaceChildren(...areas.map(renderArea));
  $("status-todo").replaceChildren(...(body.todo || []).map(text => { const li = element("li"); li.append(inline(text)); return li; }));
}).catch(error => { $("status-updated").textContent = `Status unavailable: ${error.message}`; });
