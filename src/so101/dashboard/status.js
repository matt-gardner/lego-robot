/* global document, fetch */
"use strict";

const statusBase = document.documentElement.dataset.basePath || "";

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function list(items, className) {
  const ul = element("ul", className);
  for (const text of items) ul.append(element("li", "", text));
  return ul;
}

function renderStream(stream) {
  const card = element("section", "stream");
  const heading = element("h3", "", stream.name || "");
  if (stream.state) heading.append(element("span", `pill ${stream.state}`, stream.state));
  card.append(heading);
  if (stream.now) card.append(element("p", "now", stream.now));
  if (stream.problems?.length) card.append(element("div", "label", "Problems"), list(stream.problems, "problems"));
  if (stream.next?.length) card.append(element("div", "label", "Next"), list(stream.next));
  if (stream.owner) card.append(element("div", "owner", stream.owner));
  return card;
}

fetch(`${statusBase}/api/status`, {cache: "no-store"}).then(async response => {
  const body = await response.json();
  if (!response.ok) throw new Error(body.error || response.statusText);
  document.getElementById("status-updated").textContent = `Updated ${body.updated || "unknown"}`;
  document.getElementById("status-summary").textContent = body.summary || "";
  if (body.waiting_on_matt?.length) {
    const ask = document.getElementById("ask");
    ask.append(element("h2", "", "Waiting on Matt"));
    const box = element("div", "ask");
    box.append(list(body.waiting_on_matt));
    ask.append(box);
  }
  document.getElementById("streams").replaceChildren(...(body.workstreams || []).map(renderStream));
  const todo = document.getElementById("todo");
  for (const text of body.todo || []) todo.append(element("li", "", text));
}).catch(error => {
  document.getElementById("status-updated").textContent = `Status unavailable: ${error.message}`;
});
