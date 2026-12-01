// Browser port of the 1v1 classic rules (generals/core/game.py), the fogged observation, our net's
// input features (rlbot/net.py) and its forward pass. Checked against the Python engine move for move
// by tests/rlbot/test_web.py (recorded games replayed here, logits compared on real observations).
// Works in the browser (global `Engine`) and in node (module.exports).
(function (root) {
  "use strict";
  const DR = [-1, 1, 0, 0], DC = [0, 0, -1, 1]; // U D L R

  // ---------------------------------------------------------------- state
  // s = {H, W, armies: Int32Array, owner: Int8Array (-1 none, 0, 1), generals, castles, mountains: Uint8Array,
  //      time, winner (-1 ongoing), eliminated: [bool, bool]}
  function fromMap(m) {
    // m = {n, mountains: [idx], castles: [[idx, army]], generals: [idx0, idx1]}
    const H = m.n, W = m.n, N = H * W;
    const s = { H, W, armies: new Int32Array(N), owner: new Int8Array(N).fill(-1), generals: new Uint8Array(N),
      castles: new Uint8Array(N), mountains: new Uint8Array(N), time: 0, winner: -1, eliminated: [false, false] };
    for (const i of m.mountains) s.mountains[i] = 1;
    for (const [i, a] of m.castles) { s.castles[i] = 1; s.armies[i] = a; }
    m.generals.forEach((i, p) => { s.generals[i] = 1; s.owner[i] = p; s.armies[i] = 1; });
    return s;
  }

  function clone(s) {
    return { ...s, armies: s.armies.slice(), owner: s.owner.slice(), generals: s.generals.slice(),
      castles: s.castles.slice(), eliminated: s.eliminated.slice() };
  }

  // ---------------------------------------------------------------- rules
  const clip = (v, hi) => Math.min(Math.max(v, 0), hi);

  function moveOrder(s, acts) {
    // _determine_move_order for two players.
    const info = acts.map(([pass, r, c, d]) => {
      const dr = r + DR[d], dc = c + DC[d];
      const src = clip(r, s.H - 1) * s.W + clip(c, s.W - 1), dst = clip(dr, s.H - 1) * s.W + clip(dc, s.W - 1);
      return { pass: pass !== 0, r, c, dr, dc, dst, src };
    });
    const key = info.map((m, p) => ({
      pass: m.pass, def: !m.pass && s.owner[m.dst] === p, gen: !m.pass && s.generals[m.dst] === 1,
      army: m.pass ? -1 : s.armies[m.src],
    }));
    // is j ahead of i?
    const ahead = (j, i) => {
      const a = key[j], b = key[i];
      if (a.pass !== b.pass) return !a.pass;
      if (a.def !== b.def) return a.def;
      if (a.gen !== b.gen) return !a.gen;
      if (a.army !== b.army) return a.army > b.army;
      return s.time % 2 === 0 ? j < i : j > i;
    };
    const rank = [0, 1].map((i) => [0, 1].filter((j) => j !== i && ahead(j, i)).length);
    const enters = (j, i) => !info[j].pass && !info[i].pass && info[j].dr === info[i].r && info[j].dc === info[i].c;
    const dep = (j, i) => enters(j, i) && !enters(i, j); // i waits for j
    const blocked = [dep(1, 0), dep(0, 1)];
    const free = [0, 1].filter((i) => !blocked[i]);
    const pool = free.length ? free : [0, 1];
    const first = pool.reduce((a, b) => (rank[b] < rank[a] ? b : a));
    return [first, 1 - first];
  }

  function execute(s, p, [pass, si, sj, d, split]) {
    if (pass === 1) return;
    const H = s.H, W = s.W;
    let di = si + DR[d], dj = sj + DC[d];
    const ok = si >= 0 && si < H && sj >= 0 && sj < W && di >= 0 && di < H && dj >= 0 && dj < W;
    if (!ok) return;
    const src = si * W + sj, dst = di * W + dj;
    const srcArmy = s.armies[src];
    let move = split === 1 ? Math.floor(srcArmy / 2) : srcArmy - 1;
    move = Math.max(0, Math.min(move, srcArmy - 1));
    if (s.owner[src] !== p || !(move > 0 || srcArmy === 1) || s.mountains[dst] || s.eliminated[p]) return;
    const tgtOwner = s.owner[dst], tgtArmy = s.armies[dst];
    const friendly = tgtOwner === p;
    const wins = move > tgtArmy;
    s.armies[dst] = friendly ? tgtArmy + move : Math.abs(tgtArmy - move);
    s.armies[src] -= move;
    if (friendly || wins) s.owner[dst] = p;
    if (wins && !friendly && s.generals[dst] && tgtOwner >= 0) {
      s.generals[dst] = 0; s.castles[dst] = 1;
      eliminate(s, tgtOwner, p);
    }
  }

  function eliminate(s, lost, by) {
    for (let i = 0; i < s.owner.length; i++) {
      if (s.owner[i] !== lost) continue;
      s.armies[i] = Math.floor((s.armies[i] + 1) / 2);
      s.owner[i] = by;
      if (s.generals[i]) { s.generals[i] = 0; s.castles[i] = 1; }
    }
    s.eliminated[lost] = true;
    if (s.winner < 0) s.winner = by;
  }

  // One tick. acts = [[pass, r, c, dir, split], [...]] indexed by player. Returns a new state.
  function step(s0, acts) {
    const s = clone(s0);
    const done = s.winner >= 0;
    for (const p of moveOrder(s, acts)) execute(s, p, acts[p]);
    if (!done) s.time += 1;
    if (s.winner < 0) {
      const growAll = s.time % 50 === 0, growCities = s.time % 2 === 0;
      for (let i = 0; i < s.owner.length; i++) {
        if (s.owner[i] < 0) continue;
        if (growAll) s.armies[i] += 1;
        if (growCities && (s.generals[i] || s.castles[i])) s.armies[i] += 1;
      }
    }
    return s;
  }

  // ---------------------------------------------------------------- observation
  function observe(s, p) {
    const H = s.H, W = s.W, N = H * W, vis = new Uint8Array(N);
    for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) {
      if (s.owner[r * W + c] !== p) continue;
      for (let a = Math.max(0, r - 1); a <= Math.min(H - 1, r + 1); a++)
        for (let b = Math.max(0, c - 1); b <= Math.min(W - 1, c + 1); b++) vis[a * W + b] = 1;
    }
    const o = { H, W, vis, armies: new Int32Array(N), stats: [0, 0, 0, 0], time: s.time };
    for (let i = 0; i < N; i++) {
      if (vis[i]) o.armies[i] = s.armies[i];
      if (s.owner[i] >= 0) { const k = s.owner[i] === p ? 0 : 2; o.stats[k]++; o.stats[k + 1] += s.armies[i]; }
    }
    o.cell = (i) => ({ // what player p sees in cell i
      owner: s.owner[i] === p ? 0 : vis[i] && s.owner[i] >= 0 ? 1 : -1,
      terrain: !vis[i] ? (s.mountains[i] || s.castles[i] ? 5 : 4)
        : s.generals[i] ? 3 : s.castles[i] ? 2 : s.mountains[i] ? 1 : 0,
    });
    o.state = s; o.p = p;
    return o;
  }

  // Board view for drawing: {h, w, armies, owner (0 = viewer), terrain}; full = no fog.
  function view(s, p, full) {
    const o = observe(s, p), N = s.H * s.W, owner = new Array(N), terrain = new Array(N), armies = new Array(N);
    for (let i = 0; i < N; i++) {
      if (full) {
        owner[i] = s.owner[i] < 0 ? -1 : s.owner[i] === p ? 0 : 1;
        terrain[i] = s.generals[i] ? 3 : s.castles[i] ? 2 : s.mountains[i] ? 1 : 0;
        armies[i] = s.armies[i];
      } else {
        const c = o.cell(i); owner[i] = c.owner; terrain[i] = c.terrain; armies[i] = o.armies[i];
      }
    }
    return { h: s.H, w: s.W, armies, owner, terrain, stats: o.stats, tick: s.time };
  }

  // legal[(d * H + r) * W + c] for d in 0..3 (compute_valid_move_mask on the observation)
  function legal(o) {
    const { H, W, state: s, p } = o, m = new Uint8Array(4 * H * W);
    for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) {
      const i = r * W + c;
      if (s.owner[i] !== p || o.armies[i] <= 1) continue;
      for (let d = 0; d < 4; d++) {
        const a = r + DR[d], b = c + DC[d];
        if (a < 0 || b < 0 || a >= H || b >= W) continue;
        const j = a * W + b;
        if (s.mountains[j] && o.vis[j]) continue;
        m[(d * H + r) * W + c] = 1;
      }
    }
    return m;
  }

  // 14 planes (rlbot/net.py:features) as Float32Array (14, H, W)
  function features(o, truncation) {
    const { H, W, state: s, p, vis } = o, N = H * W, x = new Float32Array(14 * N);
    for (let i = 0; i < N; i++) {
      const v = vis[i], struct = s.mountains[i] || s.castles[i];
      x[i] = Math.log1p(o.armies[i]) / 4;
      x[N + i] = s.generals[i] & v;
      x[2 * N + i] = s.castles[i] & v;
      x[3 * N + i] = s.mountains[i] & v;
      x[4 * N + i] = s.owner[i] < 0 && !s.mountains[i] && v ? 1 : 0; // ownership_neutral = passable & unowned
      x[5 * N + i] = s.owner[i] === p ? 1 : 0;
      x[6 * N + i] = s.owner[i] >= 0 && s.owner[i] !== p && v ? 1 : 0;
      x[7 * N + i] = !v && !struct ? 1 : 0;
      x[8 * N + i] = !v && struct ? 1 : 0;
    }
    const sc = [o.stats[0] / N, Math.log1p(o.stats[1]) / 6, o.stats[2] / N, Math.log1p(o.stats[3]) / 6, o.time / truncation];
    sc.forEach((v, k) => x.fill(v, (9 + k) * N, (10 + k) * N));
    return x;
  }

  // ---------------------------------------------------------------- net
  function b64f32(str) {
    const bin = typeof atob === "function" ? atob(str) : Buffer.from(str, "base64").toString("binary");
    const u8 = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
    return new Float32Array(u8.buffer);
  }

  function loadNet(json) {
    const t = {};
    for (const [k, v] of Object.entries(json.tensors)) t[k] = { shape: v.shape, data: b64f32(v.data) };
    return { t, blocks: json.blocks, truncation: json.truncation, channels: json.channels };
  }

  // 3x3 (pad 1) or 1x1 conv, equinox/PyTorch layout w (O, I, k, k), bias (O, 1, 1)
  function conv(x, I, H, W, w, b, relu, residual) {
    const [O, , k] = w.shape, N = H * W, y = new Float32Array(O * N), wd = w.data, half = (k - 1) / 2;
    for (let o = 0; o < O; o++) {
      const yo = y.subarray(o * N, (o + 1) * N);
      yo.fill(b.data[o]);
      for (let i = 0; i < I; i++) {
        const xi = x.subarray(i * N, (i + 1) * N);
        for (let ky = 0; ky < k; ky++) for (let kx = 0; kx < k; kx++) {
          const wv = wd[((o * I + i) * k + ky) * k + kx];
          if (wv === 0) continue;
          const dy = ky - half, dx = kx - half;
          const r0 = Math.max(0, -dy), r1 = Math.min(H, H - dy), c0 = Math.max(0, -dx), c1 = Math.min(W, W - dx);
          for (let r = r0; r < r1; r++) {
            const yrow = r * W, xrow = (r + dy) * W + dx;
            for (let c = c0; c < c1; c++) yo[yrow + c] += wv * xi[xrow + c];
          }
        }
      }
    }
    if (residual) for (let i = 0; i < y.length; i++) y[i] += residual[i];
    if (relu) for (let i = 0; i < y.length; i++) if (y[i] < 0) y[i] = 0;
    return y;
  }

  // (14, H, W) features → flat logits (8 * H * W + 1)
  function logits(net, x, H, W) {
    const t = net.t, C = net.channels, N = H * W;
    let h = conv(x, 14, H, W, t["stem.weight"], t["stem.bias"], true);
    for (let k = 0; k < net.blocks; k++) {
      const a = conv(h, C, H, W, t[`blocks.${k}.c1.weight`], t[`blocks.${k}.c1.bias`], true);
      h = conv(a, C, H, W, t[`blocks.${k}.c2.weight`], t[`blocks.${k}.c2.bias`], true, h);
    }
    const pol = conv(h, C, H, W, t["policy.weight"], t["policy.bias"], false);
    const pooled = new Float32Array(2 * C);
    for (let c = 0; c < C; c++) {
      let sum = 0, mx = -Infinity;
      for (let i = c * N; i < (c + 1) * N; i++) { sum += h[i]; if (h[i] > mx) mx = h[i]; }
      pooled[c] = sum / N; pooled[C + c] = mx;
    }
    let pass = t["pass_head.bias"].data[0];
    for (let i = 0; i < 2 * C; i++) pass += t["pass_head.weight"].data[i] * pooled[i];
    const out = new Float32Array(8 * N + 1);
    out.set(pol); out[8 * N] = pass;
    return out;
  }

  // Sample an action for player p (rlbot/net.py:sample). rand() in [0, 1).
  function act(net, s, p, rand = Math.random) {
    const o = observe(s, p), H = s.H, W = s.W, N = H * W;
    const lg = logits(net, features(o, net.truncation), H, W), m = legal(o);
    let mx = -Infinity;
    for (let i = 0; i < lg.length; i++) {
      if (i < 8 * N && !m[i % (4 * N)]) lg[i] = -Infinity;
      if (lg[i] > mx) mx = lg[i];
    }
    let z = 0;
    for (let i = 0; i < lg.length; i++) z += lg[i] = Math.exp(lg[i] - mx);
    let u = rand() * z, idx = lg.length - 1;
    for (let i = 0; i < lg.length; i++) { u -= lg[i]; if (u < 0 && lg[i] > 0) { idx = i; break; } }
    if (idx === 8 * N) return [1, 0, 0, 0, 0];
    const k = Math.floor(idx / N), cell = idx % N;
    return [0, Math.floor(cell / W), cell % W, k % 4, Math.floor(k / 4)];
  }

  const api = { fromMap, step, observe, view, legal, features, loadNet, logits, act, DR, DC };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.Engine = api;
})(this);
