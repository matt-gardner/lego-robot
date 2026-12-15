/* global document, fetch, navigator, setTimeout */
"use strict";
const reviewBase = document.documentElement.dataset.basePath || "";
const $ = id => document.getElementById(id);

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === undefined || value === null || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else node.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat()) if (child !== null && child !== undefined) node.append(child);
  return node;
}
function media(section, name) {
  return `${reviewBase}/api/review/media?path=${encodeURIComponent(`${section}/${name}`)}`;
}
function video(section, name) {
  return el("video", {src: media(section, name), controls: true, preload: "metadata", loop: true, muted: true, playsinline: true});
}
function badge(text, kind = "") { return el("span", {class: `badge ${kind}`, text}); }
function fmt(value, digits = 3) {
  if (typeof value !== "number") return value === undefined || value === null ? "—" : String(value);
  if (value !== 0 && (Math.abs(value) < 1e-3 || Math.abs(value) >= 1e5)) return value.toExponential(2);
  return value.toFixed(digits);
}
// Section chrome: stat chips in the header, a one-line empty state, caveats in the collapsed "About".
function sectionHead(prefix, chips, empty, about) {
  $(`${prefix}-chips`).replaceChildren(...chips.filter(Boolean).map(([text, kind]) => el("span", {class: `pill ${kind || ""}`, text})));
  const blank = $(`${prefix}-empty`);
  blank.hidden = !empty;
  blank.textContent = empty || "";
  $(`${prefix}-about`).replaceChildren(...(about || []).filter(Boolean).map(text => el("li", {text})));
}
function table(rows) {
  return el("table", {}, rows.map(([key, value]) => el("tr", {}, el("th", {text: key}), el("td", {}, value))));
}
// Stable review IDs Matt pastes into chat; docs/LEGO_DATA_DASHBOARD.md maps each prefix to its files.
function reviewId(id) {
  const button = el("button", {type: "button", class: "copy-id", title: "Copy ID", text: "copy"});
  button.addEventListener("click", () => navigator.clipboard.writeText(id).then(
    () => { button.textContent = "copied"; setTimeout(() => { button.textContent = "copy"; }, 1500); },
    () => { button.textContent = "select & copy"; }));
  return el("div", {class: "review-id"}, el("code", {text: id}), button);
}

function trajectoryCard(item) {
  const status = item.training_admission ? badge("admitted to SFT training (photoreal)", "good")
    : item.review_state === "needs_spot_check" ? badge("needs spot check (not yet admitted)", "warn")
    : badge(`not admitted: ${item.status}`, "bad");
  const task = item.task_detail || {};
  return el("article", {class: "card"},
    el("h3", {text: `${item.task_key || item.parent_task_id} · ${item.id}`}),
    reviewId(`traj:${item.id.slice(0, 8)}`),
    targetLine(item.target_label || item.target, task.tags?.goal),
    el("div", {}, status, badge(item.accepted ? "physics-accepted" : "physics-rejected", item.accepted ? "good" : "bad"),
      badge(item.photoreal_episode ? "has path-traced wrist frames" : "MuJoCo preview only", item.photoreal_episode ? "" : "warn"),
      badge(item.success_scope, "warn")),
    item.video ? video("trajectories", item.video) : el("p", {class: "mismatch", text: `Render failed: ${item.render_error}`}),
    table([
      ["Task", item.task || "—"], ["Target", item.target || task.tags?.target_instance_id || "—"],
      ["Goal", task.tags?.goal ? JSON.stringify(task.tags.goal) : "—"],
      ["Steps", `${item.steps} @ ${item.fps} fps`], ["Outcome", `${item.status}${item.failed_stage ? ` (${item.failed_stage})` : ""}`],
      ["Error", item.error || "—"], ["Controller", item.controller ? JSON.stringify(item.controller) : "scripted"],
      ["Assistance", task.assistance_checkpoints?.length ? JSON.stringify(task.assistance_checkpoints) : "none recorded"],
      ["Trace", item.trace],
    ]));
}

function renderTrajectories(section) {
  if (!section) { sectionHead("trajectory", [], "No trajectory review data generated.", []); return; }
  const withdrawn = (section.withdrawals || []).length ? section.excluded_not_admitted || 0 : 0;
  const admitted = section.items.filter(i => i.training_admission).length;
  const pending = section.items.length - admitted;
  sectionHead("trajectory",
    [[`${admitted} admitted`, admitted ? "good" : ""], pending ? [`${pending} need spot check`, "warn"] : null,
     withdrawn ? [`${withdrawn} withdrawn`, "bad"] : null],
    section.items.length ? null : `No admitted trajectories yet${(section.withdrawals || []).length ? " — earlier ones were withdrawn; recollection in progress after the wall fix." : "."}`,
    [section.render_note, ...(section.coverage_notes || []), ...(section.withdrawals || []).map(reason => `Withdrawn from training: ${reason}`)]);
  const byPile = new Map();
  for (const item of section.items) {
    const key = item.pile_id || "unmapped";
    if (!byPile.has(key)) byPile.set(key, []);
    byPile.get(key).push(item);
  }
  $("pile-picker").hidden = byPile.size === 0;
  const select = $("pile-select");
  select.replaceChildren(...[...byPile].map(([pile, items]) => el("option", {value: pile,
    text: `${pile} — ${items.length} trajector${items.length === 1 ? "y" : "ies"} (${items.filter(i => i.training_admission).length} admitted)`})));
  const show = () => $("trajectory-list").replaceChildren(...(byPile.get(select.value) || []).map(trajectoryCard));
  select.onchange = show;
  show();
}

function pileCard(item) {
  const reproduced = item.status === "reproduced";
  const stats = item.contact_graph || {};
  const last = (item.attempts || []).at(-1) || {};
  return el("article", {class: "card"},
    el("h3", {text: item.pile_id}),
    reviewId(`replay:${item.pile_id}`),
    el("div", {}, badge(reproduced ? "replay reproduces saved pile" : `replay ${item.status}`, reproduced ? "good" : "bad"),
      item.generator_sha256_matches === false ? badge("generated by an older generator", "warn") : null),
    reproduced ? video("piles", item.video)
      : el("div", {class: "mismatch"},
        el("strong", {text: "No settling video: "}),
        `re-running the generator here did not reproduce the saved pile, so a replay would not show the real process. ${item.reason || ""}`,
        last.qpos_max_abs_diff !== undefined && last.qpos_max_abs_diff !== null ? el("div", {text: `max |Δqpos| ${fmt(last.qpos_max_abs_diff)}, replay settle ${fmt(last.replay_time_s, 2)} s vs saved ${fmt(item.saved_simulation_seconds, 2)} s`}) : null),
    item.saved_image ? el("figure", {}, el("img", {src: media("piles", item.saved_image), alt: `${item.pile_id} saved settled render`, loading: "lazy"}),
      el("figcaption", {text: "Saved settled pile (generation-time render)"})) : null,
    table([
      ["Pieces", fmt(item.piece_count, 0)], ["Drop", item.drop_strategy || "—"], ["Batches", fmt(item.batches, 0)],
      ["Obstacles", (item.obstacles || []).join(", ") || "none"],
      ["Settle time (saved)", `${fmt(item.saved_simulation_seconds, 2)} s`],
      ["Contact graph", Object.entries(stats).map(([k, v]) => `${k}: ${typeof v === "object" ? JSON.stringify(v) : fmt(v, 2)}`).join("; ") || "—"],
    ]),
    item.attempts ? el("details", {}, el("summary", {text: "Replay attempts"}), el("pre", {text: JSON.stringify(item.attempts, null, 1)})) : null);
}

function newPileCard(item) {
  const ok = item.status === "recorded_at_generation";
  return el("article", {class: "card"},
    el("h3", {text: item.pile_id}),
    reviewId(`pile:${item.pile_id}`),
    el("div", {}, badge(ok ? "video recorded during the real generation run" : item.status, ok ? "good" : "bad"),
      item.settle_status ? badge(`settle: ${item.settle_status}`, item.settle_status === "settled" ? "good" : "warn") : null),
    ok ? video("new_piles", item.video) : el("p", {class: "mismatch", text: item.reason || "failed"}),
    table([
      ["Pieces", fmt(item.piece_count, 0)], ["Drop", item.drop_strategy || "—"], ["Batches", fmt(item.batches, 0)],
      ["Obstacles", (item.obstacles || []).join(", ") || "none"],
      ["Settle time", `${fmt(item.saved_simulation_seconds, 2)} s simulated (${fmt(item.wall_seconds, 0)} s wall)`],
      ["Seed / sequence", `${item.seed} / ${item.sequence}`],
    ]),
    item.stationarity ? el("details", {}, el("summary", {text: "Stationarity"}), el("pre", {text: JSON.stringify(item.stationarity, null, 1)})) : null);
}

// Target piece and location, matching the magenta (piece) and green (goal) video boxes.
function targetLine(target, goal) {
  const where = goal?.destination_xy ? `; goal: ${goal.destination_entity || "location"} (${goal.destination_xy.map(v => fmt(v, 2)).join(", ")}) ± ${fmt((goal.tolerance_m ?? 0) * 1000, 0)} mm` : "";
  return el("p", {class: "target-line"}, el("span", {class: "swatch target"}), `target: ${target || "unknown"}`,
    where ? el("span", {}, el("span", {class: "swatch goal"}), where.slice(2)) : null);
}

// Why the grader rejected a run, stated from the grader's evidence.
function rejectionSummary(name, run) {
  const graded = run.graded || {};
  const wrong = (graded.held_pieces || []).map(p => p.instance).filter(Boolean);
  const claim = run.teacher_claim?.claimed_outcome;
  const reasons = [graded.held_wrong_piece && wrong.length ? `held wrong piece: ${wrong.join(", ")}` : "graded failed",
    claim === "success" ? "teacher claimed success" : null].filter(Boolean);
  return `${name} (${reasons.join("; ")})`;
}

function teacherRun(name, run, taskId) {
  const claim = run.teacher_claim ? run.teacher_claim.claimed_outcome : run.scripted_claim ? (run.scripted_claim.success ? "success" : "failed") : null;
  const reason = run.teacher_claim?.reason || run.scripted_claim?.reason;
  const honest = claim === null || claim === run.outcome;
  const videoName = (run.review_media || []).find(n => n.endsWith(".mp4"));
  const metrics = run.metrics || {};
  return el("div", {class: "card"},
    el("h3", {text: name}),
    reviewId(`${taskId}/${name}`),
    el("div", {}, badge(`graded: ${run.outcome}`, run.outcome === "success" ? "good" : "bad"),
      claim !== null ? badge(`claimed: ${claim}`, honest ? "good" : "bad") : null,
      !honest ? badge("CLAIM CONTRADICTS GRADER", "bad") : null,
      run.video_box_error ? badge(`no target box: ${run.video_box_error}`, "warn") : null),
    videoName ? video("teacher", videoName) : el("p", {text: "No video"}),
    table([
      ["Claim reason", reason || "—"],
      ["Final lift", `${fmt((run.graded?.final_lift_m ?? NaN) * 1000, 1)} mm`],
      ["Jerk rms / p95", `${fmt(metrics.jerk?.rms_deg_s3, 0)} / ${fmt(metrics.jerk?.p95_deg_s3, 0)} deg/s³`],
      ["Disturbance", metrics.disturbance ? `${metrics.disturbance.moved_over_threshold} of ${metrics.disturbance.other_pieces} pieces moved > ${fmt(metrics.disturbance.threshold_m * 1000, 0)} mm (max ${fmt(metrics.disturbance.max_displacement_m * 1000, 1)} mm)` : "—"],
      ["Frames / sim time", `${metrics.frames ?? "—"} / ${fmt(metrics.sim_seconds, 1)} s`],
      ["Wall time", `${fmt(run.wall_seconds, 0)} s`],
      ["LM usage", run.usage ? `${run.usage.calls} calls${run.usage.tokens !== undefined ? `, ${typeof run.usage.tokens === "object" ? JSON.stringify(run.usage.tokens) : run.usage.tokens} tokens` : ""}` : "—"],
    ]),
    (run.review_media || []).filter(n => n.endsWith(".jpg")).length
      ? el("details", {}, el("summary", {text: "What the teacher was shown"}),
        el("div", {class: "drops"}, run.review_media.filter(n => n.endsWith(".jpg")).map(n => el("img", {src: media("teacher", n), loading: "lazy", alt: n}))))
      : null);
}

function teacherCell(name, run) {
  if (!run) return el("td", {class: "muted", text: "not run"});
  if (run.accepted ?? run.outcome === "success") return el("td", {class: "ok", text: "accepted ✓"});
  return el("td", {class: "no", text: `rejected — ${rejectionSummary(name, run).replace(/^[^(]*\(|\)$/g, "")}`});
}

function renderTeacher(section) {
  if (!section) { sectionHead("teacher", [], "No scripted-vs-teacher comparison run found.", []); return; }
  const tasks = section.comparison.tasks || [];
  const sides = Object.keys(section.counts || {});
  const scripted = sides.find(name => name === "scripted");
  const teacher = sides.find(name => name !== "scripted");
  sectionHead("teacher", sides.map(name => {
    const c = section.counts[name];
    return [`${name === "scripted" ? "scripted" : "teacher"} ${c.accepted}/${c.accepted + c.rejected}`, c.accepted ? "good" : "bad"];
  }), tasks.length ? null : "No tasks in this comparison run.",
  [section.note, `Run ${section.run}: ${tasks.length} task(s); teacher model: ${teacher || "—"}.`, section.source ? `Source: ${section.source}` : null]);
  const table = el("table", {class: "teacher-table"}, el("thead", {}, el("tr", {},
    ["Task", "Target", "Scripted", "Teacher", "Videos", ""].map(text => el("th", {text})))));
  for (const task of tasks) {
    const taskId = `teacher:${section.run}/${task.spec}`;
    const accepted = Object.entries(task.runs || {}).filter(([, run]) => run.accepted ?? run.outcome === "success");
    const videos = accepted.map(([name, run]) => {
      const file = (run.review_media || []).find(n => n.endsWith(".mp4"));
      return file ? el("a", {href: media("teacher", file), target: "_blank", rel: "noopener", text: `▶ ${name === "scripted" ? "scripted" : "teacher"}`}) : null;
    }).filter(Boolean);
    const detail = el("tr", {class: "teacher-detail", hidden: true}, el("td", {colspan: "6"},
      el("p", {text: task.instruction}),
      el("div", {class: "card-grid"}, accepted.map(([name, run]) => teacherRun(name, run, taskId)))));
    const toggle = el("button", {type: "button", class: "copy-id", text: "details"});
    toggle.addEventListener("click", () => { detail.hidden = !detail.hidden; toggle.textContent = detail.hidden ? "details" : "hide"; });
    table.append(el("tbody", {},
      el("tr", {}, el("td", {}, reviewId(taskId), el("span", {class: "muted", text: `${task.piece_count} pieces`})),
        el("td", {}, el("span", {class: "swatch target"}), task.target_label || task.target || "—"),
        teacherCell("scripted", task.runs?.[scripted]), teacherCell("teacher", task.runs?.[teacher]),
        el("td", {}, videos.length ? videos.flatMap((link, i) => i ? [" · ", link] : [link]) : el("span", {class: "muted", text: "—"})),
        el("td", {}, toggle)),
      detail));
  }
  $("teacher-list").replaceChildren(tasks.length ? table : "");
}

function renderPiles(newPiles, replays) {
  const items = newPiles?.items || [];
  const reproduced = (replays?.items || []).filter(i => i.status === "reproduced").length;
  sectionHead("pile", [[`${items.length} recorded`, items.length ? "good" : ""],
    replays ? [`${reproduced}/${replays.count} replays reproduced`, reproduced ? "good" : "bad"] : null],
  items.length || replays?.items?.length ? null : "No piles recorded yet — generation in progress.",
  [newPiles?.policy, newPiles?.render_note,
    replays ? replays.policy : "Existing training piles are not replayed: re-running them on this machine diverged from the saved piles (pile_0105, pile_0011), so a replay would not show the real process. Piles here were recorded during their own generation instead.",
    replays?.not_replayable_older_generator ? `${replays.not_replayable_older_generator} other piles were made by older generator versions and cannot be re-run.` : null]);
  $("new-pile-list").replaceChildren(...items.map(newPileCard));
  $("pile-list").replaceChildren(...(replays?.items || []).map(pileCard));
}

function renderGeometry(geometry) {
  const currentCatalog = geometry?.schema === "catalog-review-v2";
  const chips = !geometry ? [] : currentCatalog
    ? [[geometry.part], [`${geometry.part_count} recent parts`]]
    : [[geometry.part], [`${geometry.original_geoms} original → ${geometry.solid_geoms} solid geoms in total`, geometry.solid_geoms < geometry.original_geoms ? "good" : "bad"]];
  const notes = !geometry ? [] : currentCatalog
    ? [...(geometry.notes || []), `Catalog review refreshed ${geometry.generated_at}.`]
    : ["Physics uses only the collision pieces; rendering always uses the visual mesh.",
      "Original collision is one 0.04 mm-thin plate per visual triangle; the solid version slices the part into flat layers of convex solids.",
      `Generated ${geometry.generated_at} by so101.review_geometry.`];
  sectionHead("geometry", chips,
    geometry ? null : "No geometry comparison generated yet.", notes);
  $("geometry-list").replaceChildren(...(geometry?.images || []).map(image => el("figure", {class: "geometry-figure"},
    el("img", {src: media("geometry", image.file), alt: image.caption, loading: "lazy", style: "max-width:100%"}),
    el("figcaption", {text: image.caption}))));
}

fetch(`${reviewBase}/api/review`, {cache: "no-store"}).then(async response => {
  const body = await response.json();
  if (!response.ok) throw new Error(body.error || response.statusText);
  const catalogUpdated = body.geometry?.schema === "catalog-review-v2"
    ? ` · catalog refreshed ${body.geometry.generated_at}` : "";
  $("status").textContent = `Sample generated ${body.generated_at} · seed ${body.seed}${catalogUpdated}`;
  renderTrajectories(body.trajectories);
  renderTeacher(body.teacher);
  renderPiles(body.new_piles, body.piles);
  renderGeometry(body.geometry);
}).catch(error => { $("status").textContent = `Cannot load review data: ${error.message}`; });
