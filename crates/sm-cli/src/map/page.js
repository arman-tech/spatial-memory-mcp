/* spatial-memory map (B-264): every memory of one project on a survey chart.
   The page reads its JSON data block, draws on a canvas and fetches nothing.
   Memory text reaches the page only through textContent or the canvas, never
   as markup. */
(() => {
  'use strict';

  const $ = (id) => document.getElementById(id);
  const data = JSON.parse($('data').textContent);
  const pts = Array.isArray(data.points) ? data.points : [];
  const N = pts.length;
  const TAU = Math.PI * 2;
  const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  // ---- Regions, largest first; their colours spread by the golden angle ----

  const regions = (data.regions || []).slice().sort((a, b) => b.size - a.size || a.n - b.n);
  const regionAt = new Map();
  regions.forEach((r, g) => regionAt.set(r.n, g));
  const UNCL = regions.length;
  const groupOf = new Int32Array(N);
  const byId = new Map();
  const lists = [];
  for (let g = 0; g <= UNCL; g++) lists.push([]);
  pts.forEach((p, i) => {
    const g = p.r === undefined || p.r === null || !regionAt.has(p.r) ? UNCL : regionAt.get(p.r);
    groupOf[i] = g;
    lists[g].push(i);
    byId.set(p.id, i);
  });
  const members = lists.map((a) => Int32Array.from(a));
  // Unclustered first, then the largest region to the smallest, so small
  // regions stay visible on top.
  const drawOrder = [UNCL];
  for (let g = 0; g < UNCL; g++) drawOrder.push(g);

  // ---- World coordinates: centred, the longer side 1, north up ----

  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const p of pts) {
    if (p.x < minX) minX = p.x;
    if (p.x > maxX) maxX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.y > maxY) maxY = p.y;
  }
  if (!N) minX = maxX = minY = maxY = 0;
  const cx = (minX + maxX) / 2;
  const cy = (minY + maxY) / 2;
  const span = Math.max(maxX - minX, maxY - minY) || 1;
  const extU = Math.max((maxX - minX) / span, 0.2);
  const extV = Math.max((maxY - minY) / span, 0.2);
  const U = new Float32Array(N);
  const V = new Float32Array(N);
  const D = new Float32Array(N);
  let maxD = 1e-9;
  for (let i = 0; i < N; i++) {
    U[i] = (pts[i].x - cx) / span;
    V[i] = -(pts[i].y - cy) / span;
    D[i] = Math.hypot(U[i], V[i]);
    if (D[i] > maxD) maxD = D[i];
  }
  for (let i = 0; i < N; i++) D[i] /= maxD;

  // Each region's extent, and the member nearest its centre for the label.
  const stats = members.map((m) => {
    let su = 0, sv = 0, u0 = Infinity, u1 = -Infinity, v0 = Infinity, v1 = -Infinity;
    for (const i of m) {
      su += U[i];
      sv += V[i];
      if (U[i] < u0) u0 = U[i];
      if (U[i] > u1) u1 = U[i];
      if (V[i] < v0) v0 = V[i];
      if (V[i] > v1) v1 = V[i];
    }
    const n = m.length || 1;
    const mu = su / n, mv = sv / n;
    let anchor = m.length ? m[0] : -1, best = Infinity;
    for (const i of m) {
      const d = (U[i] - mu) ** 2 + (V[i] - mv) ** 2;
      if (d < best) { best = d; anchor = i; }
    }
    return { u0, u1, v0, v1, anchor };
  });

  // ---- A uniform grid over the world, for picking the nearest point ----

  const G = Math.max(1, Math.min(1024, Math.ceil(Math.sqrt(N / 3))));
  const gu0 = -extU / 2, gv0 = -extV / 2, gcw = extU / G, gch = extV / G;
  const cellCol = (u) => Math.min(G - 1, Math.max(0, Math.floor((u - gu0) / gcw)));
  const cellRow = (v) => Math.min(G - 1, Math.max(0, Math.floor((v - gv0) / gch)));
  const cellStart = new Int32Array(G * G + 1);
  const cellItems = new Int32Array(N);
  {
    const cellOf = new Int32Array(N);
    for (let i = 0; i < N; i++) {
      const c = cellCol(U[i]) + G * cellRow(V[i]);
      cellOf[i] = c;
      cellStart[c + 1]++;
    }
    for (let c = 0; c < G * G; c++) cellStart[c + 1] += cellStart[c];
    const next = cellStart.slice(0, G * G);
    for (let i = 0; i < N; i++) cellItems[next[cellOf[i]]++] = i;
  }

  // ---- State ----

  const root = document.documentElement;
  const chart = $('chart');
  const canvas = $('canvas');
  const ctx = canvas.getContext('2d');
  const tip = $('tip');
  const note = $('note');
  const search = $('q');
  const view = { s: 1, tx: 0, ty: 0 };
  let W = 0, H = 0, dpr = 1, fitS = 1;
  let selected = -1, hover = -1, focus = null;
  let matches = null, matchCount = 0, hay = null;
  let reveal = reduceMotion ? 1 : 0;
  let theme = {}, colours = [];
  let lastGrid = { step: 1, xs: [], ys: [] };
  // The pointer's last position on the chart, for the readout; null off it.
  let pointerAt = [null, null];
  let queued = false, anim = null;
  const swatches = [];
  const legend = new Map();

  const minS = () => fitS * 0.25;
  const maxS = () => fitS * 5000;
  const baseR = Math.min(3.6, Math.max(1.1, 2.6 * Math.sqrt(800 / Math.max(N, 1))));
  const radius = () => baseR * Math.min(3, Math.max(1, Math.sqrt(view.s / fitS)));
  const isFore = (i) => (focus === null || groupOf[i] === focus) && (matches === null || matches[i] === 1);
  const sx = (i) => U[i] * view.s + view.tx;
  const sy = (i) => V[i] * view.s + view.ty;
  const toDataX = (px) => ((px - view.tx) / view.s) * span + cx;
  const toDataY = (py) => cy - ((py - view.ty) / view.s) * span;
  const fromDataX = (x) => ((x - cx) / span) * view.s + view.tx;
  const fromDataY = (y) => (-(y - cy) / span) * view.s + view.ty;

  function regionName(g) {
    if (g === UNCL) return 'Unclustered';
    return regions[g].label || `Region ${regions[g].n}`;
  }

  function firstLine(p) {
    const t = p.title || (p.text || '').split('\n').find((l) => l.trim()) || '';
    return t.length > 110 ? `${t.slice(0, 109)}…` : t;
  }

  function fmtTime(iso) {
    if (!iso) return '';
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return String(iso);
    const p2 = (n) => String(n).padStart(2, '0');
    return `${d.getFullYear()}-${p2(d.getMonth() + 1)}-${p2(d.getDate())} ${p2(d.getHours())}:${p2(d.getMinutes())}`;
  }

  function fmtNum(v, step) {
    const digits = Math.max(0, Math.min(6, -Math.floor(Math.log10(step) + 1e-9)));
    return (Math.abs(v) < step / 2 ? 0 : v).toFixed(digits);
  }

  // ---- Theme ----

  function readTheme() {
    const cs = getComputedStyle(root);
    const v = (name) => cs.getPropertyValue(name).trim();
    theme = {
      paper: v('--paper'),
      ink: v('--ink'),
      ink2: v('--ink-2'),
      ink3: v('--ink-3'),
      grid: v('--grid'),
      gridMajor: v('--grid-major'),
      accent: v('--accent'),
      dark: v('--mode') === 'dark',
      ui: v('--ui') || 'sans-serif',
      mono: v('--mono') || 'monospace',
    };
    colours = [];
    for (let g = 0; g < UNCL; g++) {
      const h = ((g * 137.508 + 24) % 360).toFixed(1);
      colours.push(theme.dark ? `hsl(${h}, 62%, 66%)` : `hsl(${h}, 58%, 37%)`);
    }
    colours.push(theme.ink3);
    for (const s of swatches) s.el.style.background = colours[s.g];
    if (selected >= 0) $('note-swatch').style.background = colours[groupOf[selected]];
  }

  const THEME_KEY = 'spatial-memory-map-theme';
  const MODES = ['auto', 'light', 'dark'];
  let mode = 'auto';
  try {
    const m = window.localStorage.getItem(THEME_KEY);
    if (MODES.includes(m)) mode = m;
  } catch (e) {
    // Storage can be unavailable for a file page; the default stands.
  }

  function applyMode() {
    if (mode === 'auto') delete root.dataset.theme;
    else root.dataset.theme = mode;
    $('theme').textContent = mode[0].toUpperCase() + mode.slice(1);
    readTheme();
    requestDraw();
  }

  // ---- Drawing ----

  function requestDraw() {
    if (queued) return;
    queued = true;
    requestAnimationFrame(() => {
      queued = false;
      draw();
    });
  }

  function niceStep(target) {
    const p = Math.pow(10, Math.floor(Math.log10(target)));
    const m = target / p;
    return (m < 1.5 ? 1 : m < 3.5 ? 2 : m < 7.5 ? 5 : 10) * p;
  }

  function gridLines() {
    const step = niceStep((110 * span) / view.s);
    const xs = [], ys = [];
    for (let k = Math.ceil(toDataX(0) / step); k <= Math.floor(toDataX(W) / step); k++) xs.push(k);
    for (let k = Math.ceil(toDataY(H) / step); k <= Math.floor(toDataY(0) / step); k++) ys.push(k);
    return { step, xs, ys };
  }

  function drawGrid() {
    const g = gridLines();
    lastGrid = g;
    ctx.lineWidth = 1;
    for (const major of [false, true]) {
      ctx.strokeStyle = major ? theme.gridMajor : theme.grid;
      ctx.beginPath();
      for (const k of g.xs) {
        if ((k % 5 === 0) !== major) continue;
        const x = Math.round(fromDataX(k * g.step)) + 0.5;
        ctx.moveTo(x, 0);
        ctx.lineTo(x, H);
      }
      for (const k of g.ys) {
        if ((k % 5 === 0) !== major) continue;
        const y = Math.round(fromDataY(k * g.step)) + 0.5;
        ctx.moveTo(0, y);
        ctx.lineTo(W, y);
      }
      ctx.stroke();
    }
  }

  function drawPoints() {
    const r = radius();
    const square = r < 1.8;
    const dim = focus !== null || matches !== null;
    const sweep = reveal < 1 ? 1 - Math.pow(1 - reveal, 3) : 1;
    ctx.lineWidth = 0.8;
    ctx.strokeStyle = theme.paper;
    const pass = (fore) => {
      for (const g of drawOrder) {
        const m = members[g];
        if (!m.length) continue;
        ctx.fillStyle = colours[g];
        ctx.beginPath();
        let drawn = 0;
        for (let k = 0; k < m.length; k++) {
          const i = m[k];
          if (dim && isFore(i) !== fore) continue;
          if (D[i] > sweep) continue;
          const x = U[i] * view.s + view.tx;
          const y = V[i] * view.s + view.ty;
          if (x < -r || y < -r || x > W + r || y > H + r) continue;
          if (square) {
            ctx.rect(x - r, y - r, 2 * r, 2 * r);
          } else {
            ctx.moveTo(x + r, y);
            ctx.arc(x, y, r, 0, TAU);
          }
          drawn++;
        }
        if (!drawn) continue;
        ctx.fill();
        if (!square && drawn < 4000) ctx.stroke();
      }
    };
    if (dim) {
      ctx.globalAlpha = 0.14;
      pass(false);
    }
    ctx.globalAlpha = 1;
    pass(true);
    if (matches !== null && matchCount > 0 && matchCount <= 4000) {
      ctx.strokeStyle = theme.accent;
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      for (let i = 0; i < N; i++) {
        if (!matches[i] || (focus !== null && groupOf[i] !== focus) || D[i] > sweep) continue;
        const x = sx(i), y = sy(i);
        if (x < -9 || y < -9 || x > W + 9 || y > H + 9) continue;
        ctx.moveTo(x + r + 2.5, y);
        ctx.arc(x, y, r + 2.5, 0, TAU);
      }
      ctx.stroke();
    }
    if (reveal < 1) {
      // The survey sweep: a faint ring at the edge of what is charted so far.
      ctx.strokeStyle = theme.accent;
      ctx.globalAlpha = 0.35 * (1 - reveal);
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(view.tx, view.ty, sweep * maxD * view.s, 0, TAU);
      ctx.stroke();
      ctx.globalAlpha = 1;
    }
  }

  function drawLabels() {
    if (UNCL < 2 || reveal < 1) return;
    const r = radius();
    ctx.font = `600 11px ${theme.ui}`;
    if ('letterSpacing' in ctx) ctx.letterSpacing = '1.5px';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.lineJoin = 'round';
    const placed = [];
    for (let g = 0; g < UNCL; g++) {
      const st = stats[g];
      if (st.anchor < 0) continue;
      const extent = Math.max(st.u1 - st.u0, st.v1 - st.v0) * view.s;
      if (g >= 8 && extent < 60 && focus !== g) continue;
      const x = sx(st.anchor);
      const y = sy(st.anchor) - r - 10;
      if (x < 0 || x > W || y < 0 || y > H) continue;
      let text = regionName(g).toUpperCase();
      if (text.length > 34) text = `${text.slice(0, 33)}…`;
      const w = ctx.measureText(text).width + 8;
      const box = [x - w / 2, y - 9, x + w / 2, y + 9];
      if (placed.some((b) => b[0] < box[2] && box[0] < b[2] && b[1] < box[3] && box[1] < b[3])) continue;
      placed.push(box);
      ctx.globalAlpha = focus !== null && focus !== g ? 0.3 : 1;
      ctx.lineWidth = 4;
      ctx.strokeStyle = theme.paper;
      ctx.strokeText(text, x, y);
      ctx.fillStyle = theme.ink;
      ctx.fillText(text, x, y);
    }
    ctx.globalAlpha = 1;
    if ('letterSpacing' in ctx) ctx.letterSpacing = '0px';
  }

  function drawMarks() {
    const r = radius();
    if (hover >= 0 && hover !== selected) {
      ctx.strokeStyle = theme.ink;
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.arc(sx(hover), sy(hover), r + 3.5, 0, TAU);
      ctx.stroke();
    }
    if (selected < 0) return;
    // A position fix: dashed bearings to the neatline and a double ring.
    const x = sx(selected), y = sy(selected);
    const lx = Math.round(x) + 0.5, ly = Math.round(y) + 0.5;
    const gap = r + 11;
    ctx.strokeStyle = theme.accent;
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(0, ly);
    ctx.lineTo(x - gap, ly);
    ctx.moveTo(x + gap, ly);
    ctx.lineTo(W, ly);
    ctx.moveTo(lx, 0);
    ctx.lineTo(lx, y - gap);
    ctx.moveTo(lx, y + gap);
    ctx.lineTo(lx, H);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ctx.arc(x, y, r + 4.5, 0, TAU);
    ctx.stroke();
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(x, y, r + 8.5, 0, TAU);
    ctx.stroke();
  }

  function drawTicks() {
    const g = lastGrid;
    ctx.strokeStyle = theme.ink2;
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (const k of g.xs) {
      const x = Math.round(fromDataX(k * g.step)) + 0.5;
      const len = k % 5 === 0 ? 9 : 5;
      ctx.moveTo(x, 0);
      ctx.lineTo(x, len);
      ctx.moveTo(x, H);
      ctx.lineTo(x, H - len);
    }
    for (const k of g.ys) {
      const y = Math.round(fromDataY(k * g.step)) + 0.5;
      const len = k % 5 === 0 ? 9 : 5;
      ctx.moveTo(0, y);
      ctx.lineTo(len, y);
      ctx.moveTo(W, y);
      ctx.lineTo(W - len, y);
    }
    ctx.stroke();
    ctx.font = `10px ${theme.mono}`;
    ctx.lineWidth = 3;
    ctx.lineJoin = 'round';
    ctx.strokeStyle = theme.paper;
    ctx.fillStyle = theme.ink3;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    for (const k of g.xs) {
      const x = fromDataX(k * g.step);
      if (x < 48 || x > W - 48) continue;
      const t = fmtNum(k * g.step, g.step);
      ctx.strokeText(t, x + 3, 11);
      ctx.fillText(t, x + 3, 11);
    }
    ctx.textBaseline = 'bottom';
    for (const k of g.ys) {
      const y = fromDataY(k * g.step);
      if (y < 30 || y > H - 24) continue;
      const t = fmtNum(k * g.step, g.step);
      ctx.strokeText(t, 11, y - 2);
      ctx.fillText(t, 11, y - 2);
    }
  }

  function draw() {
    if (!W) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.globalAlpha = 1;
    ctx.fillStyle = theme.paper;
    ctx.fillRect(0, 0, W, H);
    drawGrid();
    drawPoints();
    drawLabels();
    drawMarks();
    drawTicks();
    // A fly, a key or a resize changes the zoom without moving the pointer.
    readout(pointerAt[0], pointerAt[1]);
  }

  // ---- The view ----

  function fitView() {
    const s = Math.min((W * 0.86) / extU, (H * 0.86) / extV);
    return { s, tx: W / 2, ty: H / 2 };
  }

  function fitBox(u0, u1, v0, v1) {
    const pad = extU * 0.04;
    let s = Math.min((W * 0.8) / Math.max(u1 - u0, pad), (H * 0.8) / Math.max(v1 - v0, pad));
    s = Math.min(maxS(), Math.max(minS(), s));
    return { s, tx: W / 2 - ((u0 + u1) / 2) * s, ty: H / 2 - ((v0 + v1) / 2) * s };
  }

  function flyTo(target) {
    if (reduceMotion || !W) {
      Object.assign(view, target);
      requestDraw();
      return;
    }
    const from = { ...view };
    const c0u = (W / 2 - from.tx) / from.s, c0v = (H / 2 - from.ty) / from.s;
    const c1u = (W / 2 - target.tx) / target.s, c1v = (H / 2 - target.ty) / target.s;
    const l0 = Math.log(from.s), l1 = Math.log(target.s);
    const t0 = performance.now();
    const token = {};
    anim = token;
    const step = (now) => {
      if (anim !== token) return;
      const k = Math.min(1, (now - t0) / 420);
      const e = 1 - Math.pow(1 - k, 3);
      const s = Math.exp(l0 + (l1 - l0) * e);
      view.s = s;
      view.tx = W / 2 - (c0u + (c1u - c0u) * e) * s;
      view.ty = H / 2 - (c0v + (c1v - c0v) * e) * s;
      draw();
      if (k < 1) requestAnimationFrame(step);
      else anim = null;
    };
    requestAnimationFrame(step);
  }

  function zoomAt(px, py, factor) {
    anim = null;
    const s = Math.min(maxS(), Math.max(minS(), view.s * factor));
    const f = s / view.s;
    view.tx = px - (px - view.tx) * f;
    view.ty = py - (py - view.ty) * f;
    view.s = s;
    requestDraw();
  }

  function centreOn(i) {
    const s = Math.max(view.s, fitS * 2.5);
    const wide = W > 900;
    const fx = wide ? W * 0.64 : W / 2;
    const fy = wide ? H / 2 : H * 0.3;
    flyTo({ s, tx: fx - U[i] * s, ty: fy - V[i] * s });
  }

  function resize() {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    if (!W) {
      W = w;
      H = h;
      const f = fitView();
      Object.assign(view, f);
      fitS = f.s;
    } else {
      view.tx += (w - W) / 2;
      view.ty += (h - H) / 2;
      W = w;
      H = h;
      fitS = fitView().s;
    }
    draw();
  }

  // ---- Picking, the tooltip and the note ----

  function pick(px, py, rpx) {
    if (!N) return -1;
    const u = (px - view.tx) / view.s, v = (py - view.ty) / view.s, rw = rpx / view.s;
    const lim = rw * rw;
    const c0 = cellCol(u - rw), c1 = cellCol(u + rw), r0 = cellRow(v - rw), r1 = cellRow(v + rw);
    const dim = focus !== null || matches !== null;
    let best = -1, bestD = Infinity;
    for (let row = r0; row <= r1; row++) {
      for (let col = c0; col <= c1; col++) {
        const c = col + G * row;
        for (let k = cellStart[c]; k < cellStart[c + 1]; k++) {
          const i = cellItems[k];
          let d = (U[i] - u) ** 2 + (V[i] - v) ** 2;
          if (d > lim) continue;
          // A highlighted point wins over a dimmed one in reach.
          if (dim && !isFore(i)) d = d * 4 + lim;
          if (d < bestD) { bestD = d; best = i; }
        }
      }
    }
    return best;
  }

  function placeTip(x, y) {
    const w = tip.offsetWidth, h = tip.offsetHeight;
    let left = x + 14, top = y + 16;
    if (left + w > W - 6) left = x - w - 14;
    if (top + h > H - 6) top = y - h - 14;
    tip.style.left = `${Math.max(6, left)}px`;
    tip.style.top = `${Math.max(6, top)}px`;
  }

  function showTip(i, x, y) {
    if (i < 0) {
      tip.hidden = true;
      return;
    }
    const p = pts[i];
    const kind = document.createElement('span');
    kind.className = 'kind';
    kind.textContent = [p.type, regionName(groupOf[i])].filter(Boolean).join(' · ');
    const text = document.createElement('span');
    text.textContent = firstLine(p) || 'No text: this memory changed after the map was read';
    tip.replaceChildren(kind, text);
    tip.hidden = false;
    placeTip(x, y);
  }

  function fillNote(i) {
    const p = pts[i];
    $('note-swatch').style.background = colours[groupOf[i]];
    $('note-kind').textContent = [p.type, p.status, p.origin].filter(Boolean).join(' · ') || 'memory';
    const title = $('note-title');
    title.textContent = p.title || '';
    title.hidden = !p.title;
    const text = $('note-text');
    if (typeof p.text === 'string') {
      text.textContent = p.text;
      text.classList.remove('none');
    } else {
      text.textContent = 'This memory changed after the map was read. Run spatial-memory map again to read it here.';
      text.classList.add('none');
    }
    text.scrollTop = 0;
    const tags = $('note-tags');
    tags.replaceChildren();
    for (const t of p.tags || []) {
      const li = document.createElement('li');
      li.textContent = t;
      tags.append(li);
    }
    tags.hidden = !(p.tags && p.tags.length);
    $('note-region').textContent = regionName(groupOf[i]);
    $('note-source').textContent = p.source || '—';
    const c = fmtTime(p.created), u = fmtTime(p.updated);
    $('note-dates').textContent = c && u && u !== c ? `${c} · revised ${u}` : c || '—';
    $('note-id').textContent = p.id;
    $('note-copy').textContent = 'Copy';
    note.hidden = false;
  }

  function select(i, fly) {
    selected = i;
    if (i < 0) {
      note.hidden = true;
    } else {
      fillNote(i);
      if (fly) centreOn(i);
    }
    requestDraw();
  }

  function readout(px, py) {
    pointerAt = [px, py];
    const z = view.s / fitS;
    const zoom = `×${z.toFixed(z < 10 ? 1 : 0)}`;
    $('readout').textContent =
      px === null ? zoom : `x ${fmtNum(toDataX(px), lastGrid.step / 10)}  y ${fmtNum(toDataY(py), lastGrid.step / 10)}  ·  ${zoom}`;
  }

  // ---- The legend ----

  function toggleFocus(g) {
    focus = focus === g ? null : g;
    for (const [k, e] of legend) {
      e.btn.setAttribute('aria-pressed', String(k === focus));
      if (e.central) e.central.hidden = k !== focus;
    }
    if (focus !== null && members[focus].length) {
      const st = stats[focus];
      flyTo(fitBox(st.u0, st.u1, st.v0, st.v1));
    }
    requestDraw();
  }

  function buildLegend() {
    const ol = $('regions');
    const entries = [];
    for (let g = 0; g < UNCL; g++) entries.push(g);
    if (members[UNCL].length) entries.push(UNCL);
    const most = Math.max(1, ...entries.map((g) => members[g].length));
    entries.forEach((g, k) => {
      const li = document.createElement('li');
      li.style.animationDelay = `${Math.min(k, 24) * 24}ms`;
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'region';
      btn.setAttribute('aria-pressed', 'false');
      const sw = document.createElement('span');
      sw.className = 'swatch';
      swatches.push({ el: sw, g });
      const name = document.createElement('span');
      name.className = 'name';
      name.textContent = regionName(g);
      name.title = name.textContent;
      if (g === UNCL || !regions[g].label) name.classList.add('unnamed');
      const size = document.createElement('span');
      size.className = 'size';
      size.textContent = members[g].length.toLocaleString();
      const bar = document.createElement('span');
      bar.className = 'bar';
      const fill = document.createElement('i');
      fill.style.width = `${(100 * members[g].length) / most}%`;
      bar.append(fill);
      btn.append(sw, name, size, bar);
      btn.addEventListener('click', () => toggleFocus(g));
      li.append(btn);
      let central = null;
      const ids = g < UNCL ? regions[g].central || [] : [];
      const known = ids.map((id) => byId.get(id)).filter((i) => i !== undefined);
      if (known.length) {
        central = document.createElement('ul');
        central.className = 'central';
        central.hidden = true;
        const head = document.createElement('li');
        head.className = 'label';
        head.textContent = 'Most central';
        central.append(head);
        for (const i of known) {
          const item = document.createElement('li');
          const b = document.createElement('button');
          b.type = 'button';
          b.textContent = firstLine(pts[i]) || pts[i].id;
          b.title = b.textContent;
          b.addEventListener('click', () => select(i, true));
          item.append(b);
          central.append(item);
        }
        li.append(central);
      }
      legend.set(g, { btn, central });
      ol.append(li);
    });
  }

  function fillHeader() {
    document.title = `${data.project} · memory map`;
    $('project').textContent = data.project;
    $('fact-memories').textContent = N.toLocaleString();
    $('fact-regions').textContent = (data.clustered ? UNCL : Math.min(UNCL, 1)).toLocaleString();
    $('fact-unclustered').textContent = members[UNCL].length.toLocaleString();
    $('surveyed').textContent = `Surveyed ${fmtTime(data.made)} · run ${data.run}`;
    const notes = [];
    if (!N) notes.push('This project has no memories on the map.');
    else if (!data.clustered) notes.push('Fewer than 30 memories: the whole project is one region.');
    const missing = data.missing || 0;
    if (missing > 0) {
      const one = missing === 1;
      notes.push(
        `${missing.toLocaleString()} ${one ? 'memory' : 'memories'} changed while the map was read and ${one ? 'is' : 'are'} shown without text. Run spatial-memory map again.`,
      );
    }
    const el = $('notice');
    el.textContent = notes.join(' ');
    el.hidden = !notes.length;
  }

  // ---- Search ----

  function runSearch(raw) {
    const q = raw.trim().toLowerCase();
    if (!q) {
      matches = null;
      matchCount = 0;
      $('count').textContent = '';
    } else {
      if (!hay) {
        hay = pts.map((p) =>
          [p.title || '', p.text || '', (p.tags || []).join(' '), p.type || '', p.id].join('\n').toLowerCase(),
        );
      }
      const terms = q.split(/\s+/);
      matches = new Uint8Array(N);
      matchCount = 0;
      for (let i = 0; i < N; i++) {
        if (terms.every((t) => hay[i].includes(t))) {
          matches[i] = 1;
          matchCount++;
        }
      }
      $('count').textContent = `${matchCount.toLocaleString()} of ${N.toLocaleString()}`;
    }
    requestDraw();
  }

  function flyToMatches() {
    if (!matches || !matchCount) return;
    let u0 = Infinity, u1 = -Infinity, v0 = Infinity, v1 = -Infinity, only = -1;
    for (let i = 0; i < N; i++) {
      if (!matches[i]) continue;
      only = i;
      if (U[i] < u0) u0 = U[i];
      if (U[i] > u1) u1 = U[i];
      if (V[i] < v0) v0 = V[i];
      if (V[i] > v1) v1 = V[i];
    }
    if (matchCount === 1) select(only, true);
    else flyTo(fitBox(u0, u1, v0, v1));
  }

  let searchTimer = 0;
  search.addEventListener('input', () => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => runSearch(search.value), 120);
  });
  search.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') {
      clearTimeout(searchTimer);
      runSearch(search.value);
      flyToMatches();
    }
  });

  // ---- Pointer, wheel and keys ----

  const pointers = new Map();
  let drag = null, pinch = null;

  const spread = () => {
    const [a, b] = [...pointers.values()];
    return { d: Math.hypot(a.x - b.x, a.y - b.y) || 1, x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
  };

  canvas.addEventListener('pointerdown', (e) => {
    // Only the main button pans: a right press opens a menu, and where the
    // menu opens on the press the release never reaches the page.
    if (e.pointerType === 'mouse' && e.button !== 0) return;
    anim = null;
    canvas.setPointerCapture(e.pointerId);
    pointers.set(e.pointerId, { x: e.offsetX, y: e.offsetY });
    if (pointers.size === 1) {
      drag = { x0: e.offsetX, y0: e.offsetY, x: e.offsetX, y: e.offsetY, moved: false };
    } else if (pointers.size === 2) {
      drag = null;
      pinch = spread();
    }
  });

  canvas.addEventListener('pointermove', (e) => {
    const x = e.offsetX, y = e.offsetY;
    // A mouse moving with no button held has lost its release (to a menu,
    // a dialog or another window): end the drag rather than pan.
    if (e.pointerType === 'mouse' && e.buttons === 0 && pointers.has(e.pointerId)) {
      release(e, false);
    }
    if (pointers.has(e.pointerId)) pointers.set(e.pointerId, { x, y });
    if (pinch && pointers.size === 2) {
      const now = spread();
      view.tx += now.x - pinch.x;
      view.ty += now.y - pinch.y;
      zoomAt(now.x, now.y, now.d / pinch.d);
      pinch = now;
      return;
    }
    if (drag) {
      if (!drag.moved && Math.abs(x - drag.x0) + Math.abs(y - drag.y0) > 4) {
        drag.moved = true;
        canvas.classList.add('dragging');
        hover = -1;
        tip.hidden = true;
      }
      if (drag.moved) {
        view.tx += x - drag.x;
        view.ty += y - drag.y;
        drag.x = x;
        drag.y = y;
        requestDraw();
      }
      readout(x, y);
      return;
    }
    const i = pick(x, y, 10);
    if (i !== hover) {
      hover = i;
      showTip(i, x, y);
      requestDraw();
    } else if (i >= 0) {
      placeTip(x, y);
    }
    readout(x, y);
  });

  const release = (e, click) => {
    pointers.delete(e.pointerId);
    if (pointers.size < 2) pinch = null;
    if (drag && click && !drag.moved) {
      const i = pick(e.offsetX, e.offsetY, 12);
      select(i, false);
    }
    if (!pointers.size) {
      drag = null;
      canvas.classList.remove('dragging');
    }
  };
  canvas.addEventListener('pointerup', (e) => release(e, true));
  canvas.addEventListener('pointercancel', (e) => release(e, false));
  // After a release this finds nothing left to end.
  canvas.addEventListener('lostpointercapture', (e) => release(e, false));
  canvas.addEventListener('pointerleave', () => {
    if (drag) return;
    hover = -1;
    tip.hidden = true;
    readout(null, null);
    requestDraw();
  });

  canvas.addEventListener(
    'wheel',
    (e) => {
      e.preventDefault();
      const unit = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? 400 : 1;
      zoomAt(e.offsetX, e.offsetY, Math.exp(-e.deltaY * unit * 0.0015));
      readout(e.offsetX, e.offsetY);
    },
    { passive: false },
  );

  canvas.addEventListener('dblclick', (e) => zoomAt(e.offsetX, e.offsetY, 2));

  document.addEventListener('keydown', (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const typing = e.target === search;
    if (e.key === '/' && !typing) {
      e.preventDefault();
      search.focus();
      search.select();
      return;
    }
    if (e.key === 'Escape') {
      if (typing && search.value) {
        search.value = '';
        runSearch('');
      } else if (selected >= 0) {
        select(-1, false);
      } else if (focus !== null) {
        toggleFocus(focus);
      } else if (matches !== null) {
        search.value = '';
        runSearch('');
      } else if (typing) {
        search.blur();
      }
      return;
    }
    if (typing) return;
    const step = 80;
    switch (e.key) {
      case 'f':
      case 'F':
      case '0':
        flyTo(fitView());
        break;
      case '+':
      case '=':
        zoomAt(W / 2, H / 2, 1.5);
        break;
      case '-':
      case '_':
        zoomAt(W / 2, H / 2, 1 / 1.5);
        break;
      case 'ArrowLeft':
        if (e.target !== canvas) return;
        view.tx += step;
        requestDraw();
        break;
      case 'ArrowRight':
        if (e.target !== canvas) return;
        view.tx -= step;
        requestDraw();
        break;
      case 'ArrowUp':
        if (e.target !== canvas) return;
        view.ty += step;
        requestDraw();
        break;
      case 'ArrowDown':
        if (e.target !== canvas) return;
        view.ty -= step;
        requestDraw();
        break;
      default:
        return;
    }
    e.preventDefault();
  });

  $('note-close').addEventListener('click', () => select(-1, false));
  $('note-copy').addEventListener('click', () => {
    const btn = $('note-copy');
    const id = $('note-id');
    const done = (word) => {
      btn.textContent = word;
      setTimeout(() => {
        btn.textContent = 'Copy';
      }, 1400);
    };
    const fallback = () => {
      const range = document.createRange();
      range.selectNodeContents(id);
      const sel = window.getSelection();
      sel.removeAllRanges();
      sel.addRange(range);
      done('Selected');
    };
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(id.textContent).then(() => done('Copied'), fallback);
    } else {
      fallback();
    }
  });
  $('theme').addEventListener('click', () => {
    mode = MODES[(MODES.indexOf(mode) + 1) % MODES.length];
    try {
      window.localStorage.setItem(THEME_KEY, mode);
    } catch (e) {
      // Not remembered; the page still switches.
    }
    applyMode();
  });
  window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => {
    if (mode === 'auto') {
      readTheme();
      requestDraw();
    }
  });

  // ---- Start ----

  fillHeader();
  buildLegend();
  applyMode();
  new ResizeObserver(resize).observe(canvas);
  readout(null, null);
  if (reveal < 1) {
    const t0 = performance.now();
    const tick = (now) => {
      // A frame's timestamp can precede t0, which would make the sweep negative.
      reveal = Math.min(1, Math.max(0, (now - t0) / 700));
      draw();
      if (reveal < 1) requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }
})();
