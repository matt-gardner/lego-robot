/* global document, fetch */
"use strict";

const statusBase = document.documentElement.dataset.basePath || "";
const sections = [
  ["running", "Running now"],
  ["problems", "Problems / blockers"],
  ["next", "Up next"],
  ["waiting_on_matt", "Waiting on Matt"],
  ["done", "Recently done"],
];

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function renderItem(item) {
  const card = element("div", "status-item");
  card.append(element("strong", "", item.title || ""));
  if (item.detail) card.append(element("p", "", item.detail));
  const meta = [item.owner, item.since, item.link].filter(Boolean).join(" · ");
  if (meta) card.append(element("div", "meta", meta));
  return card;
}

fetch(`${statusBase}/api/status`, {cache: "no-store"}).then(async response => {
  const body = await response.json();
  if (!response.ok) throw new Error(body.error || response.statusText);
  document.getElementById("status-updated").textContent = `Updated ${body.updated || "unknown"}`;
  document.getElementById("status-summary").textContent = body.summary || "";
  const root = document.getElementById("status-sections");
  for (const [key, label] of sections) {
    const section = element("section", `status-section ${key}`);
    section.append(element("h2", "", label));
    const items = body[key] || [];
    if (!items.length) section.append(element("p", "status-empty", "Nothing."));
    for (const item of items) section.append(renderItem(item));
    root.append(section);
  }
}).catch(error => {
  document.getElementById("status-updated").textContent = `Status unavailable: ${error.message}`;
});
