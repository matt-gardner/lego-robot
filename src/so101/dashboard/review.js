/* global document, fetch */
"use strict";
// Shows whatever review/index.json lists: {title, intro, sections: [{heading, text, videos: [{path, title, text}]}]}.
const base = document.documentElement.dataset.basePath || "";

function el(tag, attributes = {}, ...children) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  node.append(...children.filter(child => child !== undefined && child !== ""));
  return node;
}

function video(item) {
  const player = el("video", {
    src: `${base}/api/review/media?path=${encodeURIComponent(item.path)}`,
    controls: "", loop: "", playsinline: "", preload: "metadata",
  });
  player.muted = true;
  return el("figure", {}, el("h3", {}, item.title), player, el("figcaption", {}, item.text || ""));
}

fetch(`${base}/api/review`, {cache: "no-store"}).then(async response => {
  const page = await response.json();
  if (!response.ok) throw new Error(page.error);
  document.getElementById("title").textContent = page.title || "Review";
  document.getElementById("intro").textContent = page.intro || "";
  const sections = page.sections || [];
  document.getElementById("sections").replaceChildren(...sections.length
    ? sections.map(section => el("section", {}, el("h2", {}, section.heading), section.text ? el("p", {}, section.text) : "", ...section.videos.map(video)))
    : [el("p", {}, "Nothing to review right now.")]);
}).catch(error => {
  document.getElementById("intro").textContent = `The review page could not be loaded: ${error.message}`;
});
