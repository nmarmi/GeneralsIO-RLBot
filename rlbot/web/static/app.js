// generals.io RL agent site: play / training replays / report.
const $ = (id) => document.getElementById(id);
const DIRS = [[-1, 0], [1, 0], [0, -1], [0, 1]]; // U D L R, the simulator's order
const COL = { red: "#d9483b", blue: "#3c6fd8", land: "#dcdcdc", fog: "#3a3c41", mtn: "#a9a9a9", city: "#808080", grid: "#1b1d22", gold: "#ecce70" };

// Upstream generals icons (black line art), drawn white on owned cells via a pre-tinted copy.
const ICONS = {};
for (const [k, f] of [["crown", "crownie.png"], ["city", "citie.png"]]) {
  const img = new Image(); img.src = "icons/" + f;
  img.onload = () => {
    const c = document.createElement("canvas"); c.width = img.width; c.height = img.height;
    const x = c.getContext("2d"); x.drawImage(img, 0, 0); x.globalCompositeOperation = "source-in"; x.fillStyle = "#fff"; x.fillRect(0, 0, c.width, c.height);
    ICONS[k] = { dark: img, light: c };
  };
}

async function api(path, body) {
  const r = await fetch(path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {});
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
  return r.json();
}

// ------------------------------------------------------------------ tabs
function showTab() {
  const t = (location.hash || "#play").slice(1);
  document.querySelectorAll(".tab").forEach((s) => s.classList.toggle("active", s.id === t));
  document.querySelectorAll("nav a").forEach((a) => a.classList.toggle("active", a.dataset.tab === t));
  if (t === "replays") initReplays();
  if (t === "report") initReport();
}
window.addEventListener("hashchange", showTab);

// ------------------------------------------------------------------ board drawing
// b = {h, w, armies[], owner[] (0 red, 1 blue, -1 none), terrain[] (0 land, 1 mountain, 2 city, 3 general, 4 fog, 5 fog obstacle)}
function cellSize(h, w) {
  const maxW = Math.min(window.innerWidth - 48, 1000), maxH = window.innerHeight - 230;
  return Math.max(18, Math.min(38, Math.floor(Math.min(maxW / w, maxH / h))));
}

function drawBoard(canvas, b, extra = {}) {
  const cs = cellSize(b.h, b.w), ctx = canvas.getContext("2d");
  if (canvas.width !== b.w * cs || canvas.height !== b.h * cs) { canvas.width = b.w * cs; canvas.height = b.h * cs; }
  ctx.textAlign = "center"; ctx.textBaseline = "middle";
  for (let r = 0; r < b.h; r++) for (let c = 0; c < b.w; c++) {
    const i = r * b.w + c, t = b.terrain[i], o = b.owner[i], a = b.armies[i], x = c * cs, y = r * cs;
    let fill = t === 4 || t === 5 ? COL.fog : t === 1 ? COL.mtn : o === 0 ? COL.red : o === 1 ? COL.blue : t === 2 ? COL.city : COL.land;
    ctx.fillStyle = fill; ctx.fillRect(x, y, cs, cs);
    ctx.strokeStyle = COL.grid; ctx.lineWidth = 1; ctx.strokeRect(x + .5, y + .5, cs - 1, cs - 1);
    ctx.fillStyle = o >= 0 || t === 2 ? "#fff" : "#222";
    if (t === 1 || t === 5) { ctx.fillStyle = t === 5 ? "#777" : "#555"; ctx.font = `${cs * .55}px sans-serif`; ctx.fillText("▲", x + cs / 2, y + cs / 2); continue; }
    const icon = ICONS[t === 3 ? "crown" : t === 2 ? "city" : ""];
    if (icon) { ctx.globalAlpha = .55; ctx.drawImage(o >= 0 || t === 2 ? icon.light : icon.dark, x + cs * .1, y + cs * .1, cs * .8, cs * .8); ctx.globalAlpha = 1; }
    if (t === 3) { ctx.strokeStyle = COL.gold; ctx.lineWidth = 3; ctx.strokeRect(x + 2.5, y + 2.5, cs - 5, cs - 5); }
    if (a > 0 && t !== 4) {
      ctx.fillStyle = o >= 0 || t === 2 ? "#fff" : "#222";
      const s = String(a); ctx.font = `600 ${Math.min(cs * .42, cs * 1.6 / s.length)}px system-ui, sans-serif`;
      ctx.shadowColor = "rgba(0,0,0,.7)"; ctx.shadowBlur = o >= 0 || t === 2 ? 3 : 0;
      ctx.fillText(s, x + cs / 2, y + cs / 2 + 1); ctx.shadowBlur = 0;
    }
  }
  for (const [r, c, d, half] of extra.queue || []) {
    const cx = c * cs + cs / 2, cy = r * cs + cs / 2, ex = cx + DIRS[d][1] * cs / 2, ey = cy + DIRS[d][0] * cs / 2;
    ctx.strokeStyle = half ? COL.gold : "#fff"; ctx.lineWidth = 3;
    ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(ex, ey); ctx.stroke();
    ctx.beginPath(); ctx.arc(ex, ey, 3.5, 0, 7); ctx.fillStyle = ctx.strokeStyle; ctx.fill();
  }
  if (extra.selected) {
    const [r, c] = extra.selected;
    ctx.strokeStyle = extra.half ? COL.gold : "#fff"; ctx.lineWidth = 3; ctx.strokeRect(c * cs + 1.5, r * cs + 1.5, cs - 3, cs - 3);
    if (extra.half) { ctx.fillStyle = COL.gold; ctx.font = `600 ${cs * .3}px sans-serif`; ctx.fillText("50%", c * cs + cs / 2, r * cs + cs * .2); }
  }
  return cs;
}

function scoreLine(names, stats, tick) {
  return `<b class="me">${names[0]}</b> land ${stats[0]} · army ${stats[1]} &nbsp;&nbsp; ` +
    `<b class="bot">${names[1]}</b> land ${stats[2]} · army ${stats[3]} &nbsp;&nbsp; turn ${Math.floor(tick / 2)}`;
}

// ------------------------------------------------------------------ play (runs entirely in the browser: engine.js)
const P = { started: false, history: [], replayT: null, replayTimer: null, s: null, net: null, view: null, queue: [], selected: null, half: false, paused: false, timer: null, cs: 30, label: "", result: null };
const NETS = {};
let META = null, MAPS = null;

async function initPlay() {
  META = await api("data/agents.json");
  $("agent").innerHTML = META.agents.map((a) => `<option value="${a.file}">${a.label}</option>`).join("");
  $("size").innerHTML = META.sizes.map((s) => `<option value="${s}" ${s === 12 ? "selected" : ""}>${s}×${s}</option>`).join("");
  $("start").onclick = startGame;
  // A new opponent / size shows a fresh board right away, unless a game is in progress.
  for (const id of ["agent", "size"]) $(id).onchange = () => { if (!P.started || P.result) loadGame(); };
  $("pause").onclick = togglePause;
  $("board").addEventListener("mousedown", onBoardClick);
  $("pslider").oninput = () => { stopGameReplay(); P.replayT = +$("pslider").value; render(); };
  $("pfog").onchange = render;
  $("pplay").onclick = () => (P.replayTimer ? stopGameReplay() : playGameReplay());
  document.addEventListener("keydown", onKey);
  await loadGame(); // show the board before the first click
}

// "Start" begins the board already shown; "New game" (after one started) loads a fresh board and starts it.
async function startGame() {
  if (!P.s || P.started) await loadGame();
  if (!P.s) return;
  P.started = true;
  $("start").textContent = "New game"; $("pause").disabled = false;
  render(); schedule();
}

async function loadGame() {
  clearTimeout(P.timer); stopGameReplay(); $("pbar").classList.add("hidden");
  $("start").disabled = true; $("banner").classList.add("hidden");
  $("scores").textContent = "Loading…";
  try {
    const file = $("agent").value;
    MAPS = MAPS || await api("data/maps.json");
    NETS[file] = NETS[file] || Engine.loadNet(await api(file));
    const maps = MAPS[$("size").value], map = maps[Math.floor(Math.random() * maps.length)];
    Object.assign(P, { s: Engine.fromMap(map), net: NETS[file], queue: [], selected: null, half: false, paused: false,
      result: null, started: false, replayT: null, label: $("agent").selectedOptions[0].text.split(" ")[0] });
    P.history = [P.s];
    P.selected = [Math.floor(map.generals[0] / map.n), map.generals[0] % map.n];
    $("start").textContent = "Start"; $("pause").disabled = true; $("pause").textContent = "Pause";
    render();
  } catch (e) { $("scores").textContent = "Error: " + e.message; }
  $("start").disabled = false;
}

function render() {
  if (!P.s) return;
  if (P.result && P.replayT !== null) return renderGameReplay();
  const v = P.view = Engine.view(P.s, 0, !!P.result);
  P.cs = drawBoard($("board"), v, { queue: P.queue, selected: P.result ? null : P.selected, half: P.half });
  $("scores").innerHTML = scoreLine(["You", P.label], v.stats, v.tick) + (P.paused ? " &nbsp; <b>PAUSED</b>" : "")
    + (P.started ? "" : " &nbsp; <b>Press Start or make a move to begin</b>");
  if (P.result) {
    const b = $("banner"); b.classList.remove("hidden");
    b.textContent = P.result === "win" ? "You win!" : P.result === "loss" ? "The bot wins" : "Draw (turn limit)";
  }
}

function schedule() {
  clearTimeout(P.timer);
  if (P.s && P.started && !P.result && !P.paused) P.timer = setTimeout(tick, 500 / +$("speed").value);
}

function tick() {
  const s = P.s, legal = Engine.legal(Engine.observe(s, 0));
  let mine = [1, 0, 0, 0, 0];
  while (P.queue.length) { // first legal queued move; illegal ones are dropped, as on generals.io
    const [r, c, d, half] = P.queue.shift();
    if (legal[(d * s.H + r) * s.W + c]) { mine = [0, r, c, d, half ? 1 : 0]; break; }
  }
  P.s = Engine.step(s, [mine, Engine.act(P.net, s, 1)]);
  P.history.push(P.s);
  if (P.s.winner >= 0) P.result = P.s.winner === 0 ? "win" : "loss";
  else if (P.s.time >= META.truncation) P.result = "draw";
  if (P.result) { // game over: offer the replay of this game
    $("pslider").max = P.history.length - 1; $("pslider").value = P.history.length - 1;
    $("ptick").textContent = `${P.history.length - 1}/${P.history.length - 1}`;
    $("pbar").classList.remove("hidden"); $("pause").disabled = true;
  }
  if (!P.queue.length && P.selected && P.s.owner[P.selected[0] * P.s.W + P.selected[1]] !== 0) P.selected = null;
  render(); schedule();
}

// ---- replay of the game just played (full board, or the human's fog with the checkbox)
function renderGameReplay() {
  const t = P.replayT, s = P.history[t], last = P.history.length - 1;
  const v = Engine.view(s, 0, !$("pfog").checked);
  P.cs = drawBoard($("board"), v, {});
  $("banner").classList.toggle("hidden", t !== last);
  $("pslider").value = t; $("ptick").textContent = `${t}/${last}`;
  $("scores").innerHTML = scoreLine(["You", P.label], v.stats, v.tick) + " &nbsp; <b>REPLAY</b>";
}

function playGameReplay() {
  if (P.replayT === null || P.replayT >= P.history.length - 1) P.replayT = 0;
  $("pplay").textContent = "Pause";
  P.replayTimer = setInterval(() => {
    if (P.replayT >= P.history.length - 1) return stopGameReplay();
    P.replayT++; render();
  }, 1000 / 24);
  render();
}
function stopGameReplay() { clearInterval(P.replayTimer); P.replayTimer = null; $("pplay").textContent = "Play"; }

function togglePause() {
  if (!P.s || !P.started || P.result) return;
  P.paused = !P.paused; $("pause").textContent = P.paused ? "Resume" : "Pause"; render(); schedule();
}

function queueMove(d) {
  if (!P.selected || !P.s || P.result) return;
  const [r, c] = P.selected, nr = r + DIRS[d][0], nc = c + DIRS[d][1], v = P.view;
  if (nr < 0 || nc < 0 || nr >= v.h || nc >= v.w || v.terrain[nr * v.w + nc] === 1) return;
  P.queue.push([r, c, d, P.half]); P.half = false; P.selected = [nr, nc];
  if (!P.started) return startGame(); // first move starts the game
  render();
}

function onBoardClick(e) {
  if (!P.s || P.result) return;
  const rect = e.target.getBoundingClientRect(), c = Math.floor((e.clientX - rect.left) / P.cs), r = Math.floor((e.clientY - rect.top) / P.cs);
  const s = P.selected;
  if (s && Math.abs(r - s[0]) + Math.abs(c - s[1]) === 1) return queueMove(DIRS.findIndex(([dr, dc]) => dr === r - s[0] && dc === c - s[1]));
  if (s && r === s[0] && c === s[1]) P.half = !P.half;
  else if (P.view.owner[r * P.view.w + c] === 0) { P.selected = [r, c]; P.half = false; }
  else P.selected = null;
  render();
}

const KEYS = { ArrowUp: 0, w: 0, W: 0, ArrowDown: 1, s: 1, S: 1, ArrowLeft: 2, a: 2, A: 2, ArrowRight: 3, d: 3, D: 3 };
function onKey(e) {
  if (location.hash && location.hash !== "#play") return;
  if (e.target.tagName === "SELECT") return;
  if (e.key in KEYS) { e.preventDefault(); queueMove(KEYS[e.key]); }
  else if (e.key === "e" || e.key === "E") { const m = P.queue.pop(); if (m) P.selected = [m[0], m[1]]; render(); }
  else if (e.key === "q" || e.key === "Q") { P.queue = []; render(); }
  else if (e.key === " ") { e.preventDefault(); togglePause(); }
}

// ------------------------------------------------------------------ training replays (static JSON, per-tick diffs)
const R = { list: null, data: null, t: 0, timer: null };

async function initReplays() {
  if (R.list) return;
  R.list = await api("data/replays/index.json");
  const runs = [...new Set(R.list.map((x) => x.run))];
  $("rrun").innerHTML = runs.map((r) => `<option ${r === "s3_mix18" ? "selected" : ""}>${r}</option>`).join("");
  $("rrun").onchange = fillGames; $("rgame").onchange = loadReplay;
  $("rplay").onclick = () => (R.timer ? stopReplay() : playReplay());
  $("rslider").oninput = () => { R.t = +$("rslider").value; drawReplay(); };
  $("rspeed").onchange = () => { if (R.timer) { stopReplay(); playReplay(); } };
  fillGames();
}

function fillGames() {
  const games = R.list.filter((x) => x.run === $("rrun").value);
  $("rgame").innerHTML = games.map((g) =>
    `<option value="${g.file}">it ${g.iter} vs ${g.opponent} #${g.game}: ${g.result} (${g.length} ticks)</option>`).join("");
  $("rgame").selectedIndex = games.length - 1;
  loadReplay();
}

async function loadReplay() {
  stopReplay();
  $("rscores").textContent = "Loading…";
  const meta = R.list.find((x) => x.run === $("rrun").value && x.file === $("rgame").value);
  const d = await api(`data/replays/${meta.run}/${meta.file.replace(".npz", ".json")}`);
  // rebuild every frame from frame 0 + diffs [cell, army, owner, terrain]*
  const mtn = new Set(d.mountains);
  let a = d.armies.slice(), o = d.owner.slice(), t = d.terrain.map((x, i) => (mtn.has(i) ? 1 : x));
  d.frameData = [{ a, o, t }];
  for (const df of d.diffs) {
    a = a.slice(); o = o.slice(); t = t.slice();
    for (let k = 0; k < df.length; k += 4) { a[df[k]] = df[k + 1]; o[df[k]] = df[k + 2]; t[df[k]] = df[k + 3]; }
    d.frameData.push({ a, o, t });
  }
  R.data = d; R.meta = meta; R.t = 0;
  $("rslider").max = d.frames - 1; drawReplay();
}

function drawReplay() {
  const d = R.data, t = R.t, f = d.frameData[t], stats = [0, 0, 0, 0];
  for (let i = 0; i < f.o.length; i++) if (f.o[i] >= 0) { stats[2 * f.o[i]]++; stats[2 * f.o[i] + 1] += f.a[i]; }
  drawBoard($("rboard"), { h: d.h, w: d.w, armies: f.a, owner: f.o, terrain: f.t });
  $("rslider").value = t; $("rtick").textContent = `${t}/${d.frames - 1}`;
  $("rscores").innerHTML = scoreLine([R.meta.run, R.meta.opponent], stats, t) + (t === d.frames - 1 ? ` &nbsp; <b>${R.meta.result}</b>` : "");
}

function playReplay() {
  if (R.t >= R.data.frames - 1) R.t = 0;
  $("rplay").textContent = "Pause";
  R.timer = setInterval(() => { if (R.t >= R.data.frames - 1) return stopReplay(); R.t++; drawReplay(); }, 1000 / +$("rspeed").value);
}
function stopReplay() { clearInterval(R.timer); R.timer = null; $("rplay").textContent = "Play"; }

// ------------------------------------------------------------------ report (README.md)
let reportLoaded = false;
const REPO = "https://github.com/nmarmi/GeneralsIO-RLBot/blob/main/";
async function initReport() {
  if (reportLoaded) return; reportLoaded = true;
  const md = await (await fetch("REPORT.md")).text();
  const el = $("readme"); el.innerHTML = marked.parse(md);
  el.querySelectorAll("a[href]").forEach((a) => {
    const h = a.getAttribute("href");
    if (h.startsWith("#")) a.onclick = (e) => { e.preventDefault(); document.getElementById(h.slice(1))?.scrollIntoView(); };
    else if (!/^[a-z]+:/.test(h)) { a.href = REPO + h; a.target = "_blank"; }
  });
  el.querySelectorAll("h1,h2,h3,h4").forEach((h) => { h.id = h.textContent.toLowerCase().trim().replace(/[^\w\- ]/g, "").replace(/ /g, "-"); });
}

initPlay();
showTab();
