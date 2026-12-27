// Sit-and-go preflop solver viewer.
// Loads data/index.json (list of solved setups) and one data/<id>.json.gz (or .json) per setup.

const RANKS = "AKQJT98765432";
const SEATS = { 4: ["CO", "BTN", "SB", "BB"], 3: ["BTN", "SB", "BB"], 2: ["SB", "BB"] };
const DEFAULT_PAYOUTS = [50, 30, 20, 0];
const AGGRESSION = { allin: 4, raise: 3, call: 2, check: 2, fold: 0 };
// A stack that differs from the typed one by more than this factor is outside what the library covers.
const FAR_RATIO = 1.4;
const TIER_LABEL = {
  exact: "Shove/fold model · essentially exact",
  good: "Raise/call model · good",
  approx: "Postflop modelled · approximate",
};

const $ = (id) => document.getElementById(id);
const state = { index: null, solution: null, node: 0, entered: null, view: "chart", active: -1 };

// ---------------------------------------------------------------- helpers

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;   // textContent only: data is never parsed as HTML
  return node;
}

function handName(i) {
  const r = Math.floor(i / 13), c = i % 13;
  if (r === c) return RANKS[r] + RANKS[r];
  return r < c ? RANKS[r] + RANKS[c] + "s" : RANKS[c] + RANKS[r] + "o";
}

const fmtBB = (v) => `${+(+v).toFixed(2)}`;
const fmtPct = (f, digits = 1) => `${(100 * f).toFixed(digits)}%`;
const fmtPts = (v, digits = 2) => (v === null || v === undefined || Number.isNaN(v) ? "–" : v.toFixed(digits));
const fmtDelta = (v, digits = 2) => (v === null || Number.isNaN(v) ? "–" : `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(digits)}`);

function decodeBytes(b64) {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

// ---------------------------------------------------------------- ICM (for the risk-premium table)

function permutations(items) {
  if (items.length <= 1) return [items];
  const out = [];
  items.forEach((item, i) => {
    for (const rest of permutations([...items.slice(0, i), ...items.slice(i + 1)])) out.push([item, ...rest]);
  });
  return out;
}

function icm(stacks, payouts) {
  const k = stacks.length;
  const out = new Array(k).fill(0);
  const total = stacks.reduce((a, b) => a + b, 0);
  for (const order of permutations([...Array(k).keys()])) {
    let prob = 1, remaining = total;
    for (let place = 0; place < k - 1; place++) {
      prob *= stacks[order[place]] / remaining;
      remaining -= stacks[order[place]];
    }
    order.forEach((player, place) => { out[player] += prob * (payouts[place] || 0); });
  }
  return out;
}

// Points after a hand in which some players may have busted (bigger starting stack = higher place).
function postHandPoints(start, end, payouts) {
  const n = start.length;
  const alive = [...Array(n).keys()].filter((p) => end[p] > 0);
  const busted = [...Array(n).keys()].filter((p) => end[p] <= 0);
  const out = new Array(n).fill(0);
  const values = icm(alive.map((p) => end[p]), payouts);
  alive.forEach((p, i) => { out[p] = values[i]; });
  for (const p of busted) {
    const bigger = busted.filter((q) => start[q] > start[p]).length;
    const equal = busted.filter((q) => start[q] === start[p]).length;
    let sum = 0;
    for (let i = 0; i < equal; i++) sum += payouts[alive.length + bigger + i] || 0;
    out[p] = sum / equal;
  }
  return out;
}

function riskPremium(stacks, payouts, hero, villain) {
  const eff = Math.min(stacks[hero], stacks[villain]);
  const now = icm(stacks, payouts)[hero];
  const win = stacks.slice(); win[hero] += eff; win[villain] -= eff;
  const lose = stacks.slice(); lose[hero] -= eff; lose[villain] += eff;
  const gain = postHandPoints(stacks, win, payouts)[hero] - now;
  const loss = now - postHandPoints(stacks, lose, payouts)[hero];
  const bubble = gain > 0 ? loss / gain : Infinity;
  return { bubble, equity: Number.isFinite(bubble) ? bubble / (1 + bubble) : 1 };
}

// ---------------------------------------------------------------- data

async function loadIndex() {
  const response = await fetch("data/index.json", { cache: "no-cache" });
  if (!response.ok) throw new Error("data/index.json not found");
  return response.json();
}

function nearestSetup(entries, stacks) {
  let best = null;
  for (const entry of entries) {
    if (entry.players !== stacks.length) continue;
    let distance = 0;
    for (let i = 0; i < stacks.length; i++) distance += Math.abs(Math.log(stacks[i] / entry.stacks[i]));
    if (!best || distance < best.distance) best = { entry, distance };
  }
  if (best) {
    // The biggest factor by which any one stack differs from what was typed.
    best.worstRatio = Math.max(...stacks.map((s, i) => Math.exp(Math.abs(Math.log(s / best.entry.stacks[i])))));
  }
  return best;
}

// A solution file is JSON, usually gzip-compressed. Compressed files start with the bytes 1f 8b.
async function parseSolutionBytes(buffer) {
  let bytes = new Uint8Array(buffer);
  if (bytes[0] === 0x1f && bytes[1] === 0x8b) {
    if (typeof DecompressionStream === "undefined") {
      throw new Error("this browser cannot open compressed files; please update it");
    }
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
    bytes = new Uint8Array(await new Response(stream).arrayBuffer());
  }
  return JSON.parse(new TextDecoder().decode(bytes));
}

async function loadSolution(id) {
  const name = encodeURIComponent(id);
  for (const suffix of [".json.gz", ".json"]) {
    const response = await fetch(`data/${name}${suffix}`);
    if (response.ok) return prepareSolution(await parseSolutionBytes(await response.arrayBuffer()));
  }
  throw new Error(`could not load setup ${id}`);
}

// Unpack the per-hand arrays of a solution (from the library or from an opened file).
function prepareSolution(solution) {
  if (!solution || !Array.isArray(solution.nodes) || !Array.isArray(solution.stacks)) throw new Error("this is not a solution file");
  for (const node of solution.nodes) {
    if (node.end || node.rare) continue;
    const nAct = node.actions.length;
    node.strategyBytes = decodeBytes(node.strategy);
    node.reachBytes = decodeBytes(node.range);
    const raw = decodeBytes(node.ev);
    const [lo, hi] = node.ev_range;
    node.evValues = new Float64Array(169 * nAct);
    for (let i = 0; i < 169 * nAct; i++) {
      const q = raw[2 * i] | (raw[2 * i + 1] << 8);
      node.evValues[i] = q === 65535 ? NaN : lo + (q / 65534) * (hi - lo);
    }
    // Display order: most aggressive action first; fold last.
    node.order = node.actions
      .map((a, i) => i)
      .sort((x, y) => AGGRESSION[node.actions[y].kind] - AGGRESSION[node.actions[x].kind] || node.actions[y].to - node.actions[x].to);
  }
  return solution;
}

// ---------------------------------------------------------------- setup form

function renderStackFields(players, stacks) {
  const box = $("stack-fields");
  box.textContent = "";
  SEATS[players].forEach((seat, i) => {
    const label = el("label", "field");
    label.append(el("span", "", `${seat} stack (bb)`));
    const input = el("input");
    input.type = "number"; input.min = "0.5"; input.step = "0.5"; input.inputMode = "decimal";
    input.name = `stack-${i}`; input.required = true;
    input.value = stacks && stacks[i] !== undefined ? stacks[i] : "";
    label.append(input);
    box.append(label);
  });
}

function readStacks() {
  const players = +$("players").value;
  const inputs = [...$("stack-fields").querySelectorAll("input")];
  const stacks = inputs.map((input) => parseFloat(input.value));
  if (stacks.length !== players || stacks.some((s) => !(s > 0))) return null;
  return stacks;
}

async function showSetup(stacks, line) {
  state.entered = stacks;
  renderRisk();
  const entries = state.index ? state.index.setups : [];
  const match = nearestSetup(entries, stacks);
  if (!match) {
    state.solution = null;
    $("match").textContent = `No solved setups for ${stacks.length} players yet.`;
    renderAll();
    return;
  }
  const solution = await loadSolution(match.entry.id);
  state.solution = solution;
  state.node = 0;
  if (line) {
    for (const step of line) {
      const node = solution.nodes[state.node];
      if (node.end || node.rare || !node.actions[step]) break;
      state.node = node.actions[step].child;
    }
  }
  renderMatch(match);
  renderAll();
}

async function openFile(file) {
  const solution = prepareSolution(await parseSolutionBytes(await file.arrayBuffer()));
  state.solution = solution;
  state.node = 0;
  state.entered = solution.stacks.slice();
  $("players").value = String(solution.stacks.length);
  renderStackFields(solution.stacks.length, solution.stacks);
  renderRisk();
  renderMatch(null);
  renderAll();
}

function renderMatch(match) {
  const box = $("match");
  box.textContent = "";
  const solution = state.solution;
  const label = solution.seats.map((seat, i) => `${seat} ${fmtBB(solution.stacks[i])}`).join(" / ");
  if (!match) {
    box.append("Showing the solution file you opened: ", el("strong", "", label), ".");
  } else if (match.distance < 1e-9) {
    box.append("Showing the solved setup ", el("strong", "", label), " (exact match).");
  } else {
    const diffs = solution.seats
      .map((seat, i) => [seat, solution.stacks[i] - state.entered[i]])
      .filter(([, d]) => Math.abs(d) > 1e-9)
      .map(([seat, d]) => `${seat} ${fmtDelta(d, Math.abs(d) < 1 ? 1 : 0)}`)
      .join(", ");
    box.append("Nearest solved setup: ", el("strong", "", label), ` — differs from what you typed by ${diffs} bb.`);
    if (match.worstRatio > FAR_RATIO) {
      box.append(el("span", "far", " Nothing closer has been solved yet, so treat these charts as a rough guide only."));
    }
  }
  box.append(el("span", "badge", TIER_LABEL[solution.tier] || solution.tier));
  box.append(el("span", "badge", solution.lookahead ? "Later hands counted" : "This hand only (plain ICM)"));
}

// ---------------------------------------------------------------- rendering

function currentNode() {
  return state.solution ? state.solution.nodes[state.node] : null;
}

function lineTo(nodeId) {
  // [{node, actionIndex}] from the root to nodeId
  const steps = [];
  let id = nodeId;
  const nodes = state.solution.nodes;
  while (nodes[id].parent >= 0) {
    const parent = nodes[nodes[id].parent];
    steps.push({ node: parent, action: parent.actions.findIndex((a) => a.child === id) });
    id = parent.id;
  }
  return steps.reverse();
}

function goTo(nodeId) {
  state.node = nodeId;
  state.active = -1;
  hideTip();
  renderAll();
}

function renderAll() {
  const solution = state.solution;
  const has = Boolean(solution);
  $("empty").hidden = has;
  if (!has) {
    $("empty").textContent = state.index ? "Enter stacks and press Show charts." : "No solved setups found (data/index.json is missing).";
    $("decision").hidden = true; $("end").hidden = true;
    $("path").textContent = ""; $("seats").textContent = ""; $("points").textContent = ""; $("points-note").textContent = "";
    return;
  }
  renderPath();
  renderSeats();
  renderPoints();
  const node = currentNode();
  const stop = Boolean(node.end || node.rare);
  $("decision").hidden = stop;
  $("end").hidden = !stop;
  if (node.rare) renderRare(node); else if (node.end) renderEnd(node); else renderDecision(node);
  updateHash();
}

function renderPath() {
  const box = $("path");
  box.textContent = "";
  const solution = state.solution;
  const steps = lineTo(state.node);
  const start = steps.length ? el("button", "", "Start") : el("span", "here", "Start");
  if (steps.length) { start.type = "button"; start.addEventListener("click", () => goTo(0)); }
  box.append(start);
  steps.forEach((step, i) => {
    box.append(el("span", "sep", "›"));
    const text = `${solution.seats[step.node.player]} ${step.node.actions[step.action].label}`;
    const target = step.node.actions[step.action].child;
    if (i === steps.length - 1) {
      box.append(el("span", "here", text));
    } else {
      const button = el("button", "", text);
      button.type = "button";
      button.addEventListener("click", () => goTo(target));
      box.append(button);
    }
  });
  const node = currentNode();
  if (steps.length) box.append(el("span", "sep", `  ·  happens ${fmtPct(node.prob, node.prob < 0.01 ? 2 : 1)} of the time`));
}

function renderSeats() {
  const box = $("seats");
  box.textContent = "";
  const solution = state.solution;
  const node = currentNode();
  solution.seats.forEach((seat, p) => {
    const status = node.status[p];
    const acting = !node.end && node.player === p;
    const card = el("div", `seat${acting ? " acting" : ""}${status === "f" ? " out" : ""}`);
    const top = el("div", "seat-top");
    top.append(el("span", "seat-name", seat));
    const stateText = acting ? "to act" : status === "f" ? "folded" : status === "a" ? "all-in" : "";
    top.append(el("span", "seat-state", stateText));
    card.append(top);
    const stackLine = el("div", "seat-line");
    stackLine.append(el("b", "", `${fmtBB(solution.stacks[p])} bb`), ` · ${fmtBB(node.contrib[p])} in pot`);
    card.append(stackLine);
    const pts = node.points[p];
    const ptsLine = el("div", "seat-line");
    if (pts === null) {
      ptsLine.append("expects –");
    } else {
      ptsLine.append("expects ", el("b", "", `${fmtPts(pts)} ${solution.unit}`), ` (${fmtDelta(pts - solution.now[p])})`);
    }
    card.append(ptsLine);
    box.append(card);
  });
}

function renderPoints() {
  const solution = state.solution;
  const gain = solution.exploitability < 0.001 ? "0.001" : solution.exploitability.toFixed(3);
  const nowText = solution.lookahead
    ? "\"Now\" is what the stacks alone are worth (ICM). \"This hand\" also counts the seat: who posts the blinds next."
    : "\"Now\" is what the stacks are worth (ICM); \"This hand\" is the expectation with solved play.";
  $("points-note").textContent =
    `For the setup shown. ${nowText} Within the model, nobody can gain more than ${gain} ${solution.unit} by deviating.`;
  const table = $("points");
  table.textContent = "";
  const head = el("tr");
  ["Seat", "Stack", "Now", "This hand", "Change"].forEach((h) => head.append(el("th", "", h)));
  table.append(head);
  solution.seats.forEach((seat, p) => {
    const row = el("tr");
    row.append(
      el("td", "", seat),
      el("td", "", `${fmtBB(solution.stacks[p])} bb`),
      el("td", "", fmtPts(solution.now[p])),
      el("td", "", fmtPts(solution.ev[p])),
      el("td", "", fmtDelta(solution.ev[p] - solution.now[p])),
    );
    table.append(row);
  });
}

function renderRisk() {
  const table = $("risk");
  table.textContent = "";
  const stacks = state.entered;
  if (!stacks) return;
  const seats = SEATS[stacks.length];
  const payouts = (state.index && state.index.payouts) || DEFAULT_PAYOUTS;
  const head = el("tr");
  head.append(el("th", "", "vs"));
  seats.forEach((seat, v) => head.append(el("th", "", `${seat} ${fmtBB(stacks[v])}`)));
  table.append(head);
  seats.forEach((seat, h) => {
    const row = el("tr");
    row.append(el("td", "", `${seat} ${fmtBB(stacks[h])}`));
    seats.forEach((_, v) => {
      if (h === v) { row.append(el("td", "muted", "–")); return; }
      const { equity, bubble } = riskPremium(stacks, payouts, h, v);
      const cell = el("td", "", fmtPct(equity));
      cell.title = `Bubble factor ${Number.isFinite(bubble) ? bubble.toFixed(2) : "∞"}: each point at risk must win ${Number.isFinite(bubble) ? bubble.toFixed(2) : "∞"} points' worth of chips`;
      row.append(cell);
    });
    table.append(row);
  });
}

// A decision the library left out because play almost never gets there.
function renderRare(node) {
  const solution = state.solution;
  const oneIn = Math.round(1 / (solution.min_reach || 1e-4)).toLocaleString("en-US");
  $("end-title").textContent = "No chart for this line";
  $("end-text").textContent = `${solution.seats[node.player]} would act next, but play gets here in fewer than 1 hand in ${oneIn}, `
    + "so this chart was left out to keep the library small. To see it, solve these exact stacks with the Colab notebook "
    + "and use Open solution file.";
}

function renderEnd(node) {
  const solution = state.solution;
  $("end-title").textContent = "The hand ends here";
  const inHand = solution.seats.filter((_, p) => node.status[p] !== "f");
  const pot = node.contrib.reduce((a, b) => a + b, 0);
  $("end-text").textContent = inHand.length === 1
    ? `${inHand[0]} wins the pot of ${fmtBB(pot)} bb without a showdown. The seats above show what each player expects from here.`
    : `Showdown between ${inHand.join(", ")} with ${fmtBB(pot)} bb in the middle (unmatched chips go back). The seats above show what each player expects on average.`;
}

function renderDecision(node) {
  const solution = state.solution;
  const seat = solution.seats[node.player];
  $("who").textContent = `${seat} to act`;

  // Overall mix: one whole split into parts, aggressive actions first.
  const mix = $("mix");
  mix.textContent = "";
  const summary = [];
  for (const a of node.order) {
    const action = node.actions[a];
    summary.push(`${action.label} ${fmtPct(action.freq)}`);
    if (action.freq < 0.0005) continue;
    const part = el("div", `part a-${action.kind}`, `${action.label} ${fmtPct(action.freq)}`);
    part.style.flex = `${action.freq} 1 0`;
    mix.append(part);
  }
  mix.setAttribute("aria-label", `Overall: ${summary.join(", ")}`);
  for (const part of mix.children) if (part.scrollWidth > part.clientWidth) part.textContent = "";

  // Legend that doubles as navigation.
  const actions = $("actions");
  actions.textContent = "";
  for (const a of node.order) {
    const action = node.actions[a];
    const button = el("button", "act");
    button.type = "button";
    button.append(el("span", `sw a-${action.kind}`), el("span", "name", action.label), el("span", "pct", fmtPct(action.freq)), el("span", "go", "›"));
    button.setAttribute("aria-label", `${action.label}, ${fmtPct(action.freq)} of the time. Follow this action.`);
    button.addEventListener("click", () => goTo(action.child));
    actions.append(button);
  }

  $("grid").hidden = state.view !== "chart";
  $("table-wrap").hidden = state.view !== "table";
  $("view-chart").setAttribute("aria-pressed", String(state.view === "chart"));
  $("view-table").setAttribute("aria-pressed", String(state.view === "table"));
  if (state.view === "chart") renderGrid(node); else renderTable(node);
}

function handParts(node, h) {
  const nAct = node.actions.length;
  const parts = node.order.map((a) => ({ a, f: node.strategyBytes[h * nAct + a] / 255 })).filter((p) => p.f > 0.004);
  const total = parts.reduce((s, p) => s + p.f, 0) || 1;
  parts.forEach((p) => { p.f /= total; });
  return parts;
}

function describeHand(node, h) {
  const reach = node.reachBytes[h] / 255;
  if (reach < 0.004) return `${handName(h)}: not in range here`;
  return `${handName(h)}: ` + handParts(node, h).map((p) => `${node.actions[p.a].label} ${fmtPct(p.f, 0)}`).join(", ");
}

function renderGrid(node) {
  const grid = $("grid");
  grid.textContent = "";
  for (let h = 0; h < 169; h++) {
    const name = handName(h);
    const cell = el("div", "cell");
    cell.setAttribute("role", "gridcell");
    cell.dataset.h = h;
    cell.append(el("span", "lab", name));
    const reach = node.reachBytes[h] / 255;
    if (reach >= 0.004) {
      const top = (1 - reach) * 100;
      const parts = handParts(node, h);
      let left = 0;
      parts.forEach((p, i) => {
        const width = p.f * 100;
        const right = Math.max(0, 100 - left - width);
        const seg = el("div", `seg a-${node.actions[p.a].kind}`);
        // A 2px surface gap between neighbouring parts of the same square.
        const l = i === 0 ? `${left}%` : `calc(${left}% + 1px)`;
        const r = i === parts.length - 1 ? `${right}%` : `calc(${right}% + 1px)`;
        seg.style.clipPath = `inset(${top}% ${r} 0 ${l})`;
        seg.append(el("span", "lab", name));
        cell.append(seg);
        left += width;
      });
    }
    cell.setAttribute("aria-label", describeHand(node, h));
    grid.append(cell);
  }
  if (state.active >= 0) markActive(state.active);
}

function renderTable(node) {
  const table = $("table");
  table.textContent = "";
  const unit = state.solution.unit;
  const nAct = node.actions.length;
  const head = el("tr");
  head.append(el("th", "", "Hand"), el("th", "", "In range"));
  for (const a of node.order) {
    const th = el("th");
    th.append(el("span", `key a-${node.actions[a].kind}`), node.actions[a].label);
    head.append(th);
  }
  for (const a of node.order) head.append(el("th", "", `${node.actions[a].label} (${unit})`));
  table.append(head);
  for (let h = 0; h < 169; h++) {
    const reach = node.reachBytes[h] / 255;
    const row = el("tr");
    row.append(el("td", "", handName(h)), el("td", reach < 0.004 ? "muted" : "", fmtPct(reach, 0)));
    for (const a of node.order) {
      const f = node.strategyBytes[h * nAct + a] / 255;
      row.append(el("td", reach < 0.004 || f < 0.004 ? "muted" : "", reach < 0.004 ? "–" : fmtPct(f, 0)));
    }
    for (const a of node.order) row.append(el("td", "muted", fmtPts(node.evValues[h * nAct + a])));
    table.append(row);
  }
}

// ---------------------------------------------------------------- tooltip and keyboard

function markActive(h) {
  const grid = $("grid");
  for (const cell of grid.querySelectorAll(".cell.active")) cell.classList.remove("active");
  const cell = grid.children[h];
  if (cell) cell.classList.add("active");
}

function showTip(h, x, y) {
  const node = currentNode();
  if (!node || node.end || node.rare) return;
  state.active = h;
  markActive(h);
  const tip = $("tip");
  tip.textContent = "";
  const nAct = node.actions.length;
  const reach = node.reachBytes[h] / 255;
  const head = el("div", "t-head");
  head.append(el("span", "t-hand", handName(h)), el("span", "t-sub", reach < 0.004 ? "not in range here" : `in range ${fmtPct(reach, 0)}`));
  tip.append(head);
  let best = -Infinity;
  for (const a of node.order) { const v = node.evValues[h * nAct + a]; if (v > best) best = v; }
  for (const a of node.order) {
    const action = node.actions[a];
    const f = node.strategyBytes[h * nAct + a] / 255;
    const ev = node.evValues[h * nAct + a];
    const row = el("div", "t-row");
    row.append(
      el("span", `t-key a-${action.kind}`),
      el("span", "t-name", action.label),
      el("span", "t-val", reach < 0.004 ? "–" : fmtPct(f, 0)),
      el("span", `t-ev${ev === best ? " best" : ""}`, Number.isNaN(ev) ? "–" : `${fmtPts(ev)} ${state.solution.unit}`),
    );
    tip.append(row);
  }
  tip.hidden = false;
  const box = tip.getBoundingClientRect();
  let left = x + 14, topPx = y + 14;
  if (left + box.width > window.innerWidth - 8) left = Math.max(8, x - box.width - 14);
  if (topPx + box.height > window.innerHeight - 8) topPx = Math.max(8, y - box.height - 14);
  tip.style.left = `${left}px`;
  tip.style.top = `${topPx}px`;
}

function hideTip() {
  $("tip").hidden = true;
  for (const cell of $("grid").querySelectorAll(".cell.active")) cell.classList.remove("active");
}

function tipAtCell(h) {
  const cell = $("grid").children[h];
  if (!cell) return;
  const rect = cell.getBoundingClientRect();
  showTip(h, rect.right - 6, rect.bottom - 6);
}

function wireGrid() {
  const grid = $("grid");
  const fromEvent = (event) => {
    const cell = event.target.closest(".cell");
    if (cell) showTip(+cell.dataset.h, event.clientX, event.clientY);
  };
  grid.addEventListener("pointermove", fromEvent);
  grid.addEventListener("pointerdown", fromEvent);
  grid.addEventListener("pointerleave", () => { if (document.activeElement !== grid) { state.active = -1; hideTip(); } });
  grid.addEventListener("focus", () => tipAtCell(state.active >= 0 ? state.active : 0));
  grid.addEventListener("blur", () => { state.active = -1; hideTip(); });
  grid.addEventListener("keydown", (event) => {
    const moves = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -13, ArrowDown: 13 };
    if (event.key === "Escape") { hideTip(); return; }
    if (!(event.key in moves)) return;
    event.preventDefault();
    const from = state.active >= 0 ? state.active : 0;
    const row = Math.floor(from / 13), col = from % 13;
    let next = from + moves[event.key];
    if (event.key === "ArrowLeft" && col === 0) next = from;
    if (event.key === "ArrowRight" && col === 12) next = from;
    if (next < 0 || next > 168) next = from;
    tipAtCell(next);
    void row;
  });
}

// ---------------------------------------------------------------- link state

// The link carries the stacks (s), the line taken (l), the view (v) and a forced theme (t).
function updateHash() {
  if (!state.entered) return;
  const steps = state.solution ? lineTo(state.node).map((s) => s.action) : [];
  let hash = `#s=${state.entered.join(",")}`;
  if (steps.length) hash += `&l=${steps.join(".")}`;
  if (state.view === "table") hash += "&v=table";
  if (document.documentElement.dataset.theme) hash += `&t=${document.documentElement.dataset.theme}`;
  if (location.hash !== hash) history.replaceState(null, "", hash);
}

function parseHash() {
  const params = new URLSearchParams(location.hash.slice(1));
  const stacks = (params.get("s") || "").split(",").map(Number).filter((v) => v > 0);
  const line = (params.get("l") || "").split(".").filter((v) => v !== "").map(Number);
  const theme = ["dark", "light"].includes(params.get("t")) ? params.get("t") : null;
  return {
    stacks: stacks.length >= 2 && stacks.length <= 4 ? stacks : null,
    line,
    view: params.get("v") === "table" ? "table" : "chart",
    theme,
  };
}

// ---------------------------------------------------------------- start

function wireTheme() {
  const button = $("theme");
  const systemDark = window.matchMedia("(prefers-color-scheme: dark)");
  const current = () => document.documentElement.dataset.theme || (systemDark.matches ? "dark" : "light");
  const label = () => { button.textContent = current() === "dark" ? "Light theme" : "Dark theme"; };
  button.addEventListener("click", () => {
    document.documentElement.dataset.theme = current() === "dark" ? "light" : "dark";
    label();
    updateHash();
  });
  systemDark.addEventListener("change", label);
  label();
}

async function start() {
  wireTheme();
  wireGrid();
  $("players").addEventListener("change", () => renderStackFields(+$("players").value, null));
  $("setup").addEventListener("submit", (event) => {
    event.preventDefault();
    const stacks = readStacks();
    if (stacks) showSetup(stacks, null).catch(showError);
  });
  $("view-chart").addEventListener("click", () => { state.view = "chart"; renderAll(); });
  $("view-table").addEventListener("click", () => { state.view = "table"; hideTip(); renderAll(); });
  $("end-back").addEventListener("click", () => goTo(currentNode().parent));
  $("file").addEventListener("change", (event) => {
    const file = event.target.files[0];
    if (file) openFile(file).catch(showError);
    event.target.value = "";
  });

  try {
    state.index = await loadIndex();
  } catch (error) {
    state.index = null;
  }
  const fromLink = parseHash();
  state.view = fromLink.view;
  if (fromLink.theme) { document.documentElement.dataset.theme = fromLink.theme; $("theme").textContent = fromLink.theme === "dark" ? "Light theme" : "Dark theme"; }
  // Default: the solved setup closest to four equal 10bb stacks.
  const fallback = [10, 10, 10, 10];
  const closest = state.index ? nearestSetup(state.index.setups, fallback) : null;
  const first = closest ? closest.entry.stacks : (state.index && state.index.setups.length ? state.index.setups[0].stacks : fallback);
  const stacks = fromLink.stacks || first;
  $("players").value = String(stacks.length);
  renderStackFields(stacks.length, stacks);
  if (state.index) await showSetup(stacks, fromLink.line).catch(showError);
  else { state.entered = stacks; renderRisk(); renderAll(); }
}

function showError(error) {
  $("match").textContent = `Something went wrong: ${error.message}`;
}

start();
