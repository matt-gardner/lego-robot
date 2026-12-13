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
function notes(target, lines) {
  target.replaceChildren(...(lines || []).filter(Boolean).map(text => el("p", {text})));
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
    : badge(`not admitted: ${item.status}`, "bad");
  const task = item.task_detail || {};
  return el("article", {class: "card"},
    el("h3", {text: `${item.task_key || item.parent_task_id} · ${item.id}`}),
    reviewId(`traj:${item.id.slice(0, 8)}`),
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
  if (!section) { notes($("trajectory-notes"), ["No trajectory review data generated."]); return; }
  notes($("trajectory-notes"), [section.render_note, ...section.coverage_notes,
    ...(section.withdrawals || []).map(reason => `Withdrawn from training: ${reason}`),
    section.items.length ? null : "No admitted trajectories remain, so none are shown."]);
  const byPile = new Map();
  for (const item of section.items) {
    const key = item.pile_id || "unmapped";
    if (!byPile.has(key)) byPile.set(key, []);
    byPile.get(key).push(item);
  }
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
      !honest ? badge("CLAIM CONTRADICTS GRADER", "bad") : null),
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

function renderTeacher(section) {
  if (!section) { notes($("teacher-notes"), ["No scripted-vs-teacher comparison run found."]); return; }
  const tasks = section.comparison.tasks || [];
  const counts = Object.entries(section.counts || {}).map(([name, c]) => `${name}: ${c.accepted} accepted, ${c.rejected} rejected`);
  notes($("teacher-notes"), [section.note, `Run ${section.run}: ${tasks.length} task(s).`, ...counts]);
  $("teacher-list").replaceChildren(...tasks.map(task => {
    const accepted = Object.entries(task.runs || {}).filter(([, run]) => run.accepted ?? run.outcome === "success");
    const rejected = Object.keys(task.runs || {}).filter(name => !accepted.some(([kept]) => kept === name));
    return el("article", {class: "card"},
      el("h3", {text: `${task.spec} · ${task.piece_count} pieces`}), reviewId(`teacher:${section.run}/${task.spec}`),
      el("p", {text: task.instruction}),
      rejected.length ? el("p", {text: `Rejected (not shown): ${rejected.map(name => rejectionSummary(name, task.runs[name])).join("; ")}`}) : null,
      el("div", {class: "card-grid"}, accepted.map(([name, run]) => teacherRun(name, run, `teacher:${section.run}/${task.spec}`))));
  }));
}

function renderNewPiles(section) {
  if (!section) { notes($("new-pile-notes"), ["No piles have been recorded during generation yet."]); return; }
  notes($("new-pile-notes"), [section.policy, section.render_note]);
  $("new-pile-list").replaceChildren(...section.items.map(newPileCard));
}

function renderPiles(section) {
  if (!section) { notes($("pile-notes"), ["Existing training piles are not replayed in this sample: re-running them on this machine diverged from the saved piles (pile_0105, pile_0011), so a replay would not show the real process. Piles above were recorded during their own generation instead."]); return; }
  const reproduced = section.items.filter(i => i.status === "reproduced").length;
  notes($("pile-notes"), [section.policy, `${reproduced} of ${section.count} sampled piles reproduced (tolerance ${section.tolerance}).`,
    section.not_replayable_older_generator ? `${section.not_replayable_older_generator} other piles were made by older generator versions and cannot be re-run; they are not sampled.` : null,
    section.render_note]);
  $("pile-list").replaceChildren(...section.items.map(pileCard));
}

fetch(`${reviewBase}/api/review`, {cache: "no-store"}).then(async response => {
  const body = await response.json();
  if (!response.ok) throw new Error(body.error || response.statusText);
  $("status").textContent = `Review sample generated ${body.generated_at} (seed ${body.seed}).`;
  renderTrajectories(body.trajectories);
  renderTeacher(body.teacher);
  renderNewPiles(body.new_piles);
  renderPiles(body.piles);
}).catch(error => { $("status").textContent = `Cannot load review data: ${error.message}`; });
