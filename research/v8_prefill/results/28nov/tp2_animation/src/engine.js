// Shared player for the two-Mac animations: stage lanes, packets, a to-scale timeline of segments, captions, transport.
// A segment is [step, kind, screenSeconds, realMilliseconds]. realMilliseconds = 0 marks a pause (the clock stops),
// except for kinds listed in cfg.free (intro/outro frames that are not part of the measured timeline).
const NS = 'http://www.w3.org/2000/svg';
const $ = id => document.getElementById(id);
const clamp = (v, a = 0, b = 1) => Math.max(a, Math.min(b, v));
const seg = (p, a, b) => clamp((p - a) / (b - a));
const mk = (tag, attrs, parent) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); parent && parent.appendChild(e); return e; };

function makePlayer(cfg) {
  // ---- lanes ----
  const laneG = $('lanes'), lanes = {};
  const LX = { 0: 110, 1: 670 }, LW = 270, LY = { GPU: 242, ANE: 296, CPU: 350 };
  for (const r of [0, 1]) for (const l of ['GPU', 'ANE', 'CPU']) {
    const ox = r ? 614 : 54;
    mk('text', { class: 't', x: ox, y: LY[l] + 15, 'font-size': 13, 'font-weight': 600 }, laneG).textContent = l;
    mk('rect', { class: 'trk', x: LX[r], y: LY[l], width: LW, height: 20, rx: 5 }, laneG);
    const fill = mk('rect', { class: 'fill r' + r, x: LX[r], y: LY[l], width: 0, height: 20, rx: 5 }, laneG);
    const lab = mk('text', { class: 'tm', x: LX[r], y: LY[l] + 36, 'font-size': 11.5 }, laneG);
    lanes[r + l] = { fill, lab };
  }
  // ---- packets ----
  const pillG = $('pills'), pills = [], dots = [];
  for (let i = 0; i < 8; i++) {
    const g = mk('g', { class: 'pill', visibility: 'hidden' }, pillG);
    const rc = mk('rect', { x: 0, y: 0, width: 70, height: 20, rx: 10 }, g);
    const tx = mk('text', { x: 35, y: 14, 'text-anchor': 'middle' }, g);
    pills.push({ g, rc, tx });
  }
  for (let i = 0; i < 16; i++) dots.push(mk('circle', { r: 4, cx: 0, cy: 0, class: 'dot', visibility: 'hidden' }, pillG));

  const api = {
    clamp, seg,
    lane(r, l, frac, text, mode) {
      const o = lanes[r + l];
      o.fill.setAttribute('width', (LW * clamp(frac)).toFixed(1));
      o.fill.setAttribute('class', 'fill r' + r + (mode ? ' ' + mode : ''));
      o.lab.textContent = text || '';
    },
    // rank 0 crosses left->right above the cable, rank 1 right->left below it; p in (0,1)
    pill(i, r, p, text) {
      if (!(p > 0 && p < 1)) return;
      const P = pills[i], w = Math.max(54, text.length * 7.4 + 16);
      const x = r ? 600 - p * 200 - w / 2 : 400 + p * 200 - w / 2;
      P.rc.setAttribute('width', w); P.tx.setAttribute('x', w / 2); P.tx.textContent = text;
      P.g.setAttribute('class', 'pill r' + r); P.g.setAttribute('visibility', 'visible');
      P.g.setAttribute('transform', `translate(${x.toFixed(1)},${r ? 461 : 433})`);
    },
    exchange(i0, p, text) { api.pill(i0, 0, p, text); api.pill(i0 + 1, 1, p, text); },
    dot(i, r, p) {
      const d = dots[i]; d.setAttribute('class', 'dot r' + r); d.setAttribute('visibility', 'visible');
      d.setAttribute('cx', (r ? 600 - p * 200 : 400 + p * 200).toFixed(1)); d.setAttribute('cy', r ? 466 : 448);
    },
    now(w, a, b, c) { $('nowW').textContent = w; $('nowA').textContent = a || ''; $('nowB').textContent = b || ''; $('nowC').textContent = c || ''; },
    flashUntil: -1,
  };

  // ---- timeline ----
  let S0 = 0, R0 = 0;
  const SEGS = cfg.segs.map(([step, kind, sdur, rdur]) => { const o = { step, kind, sdur, rdur, s0: S0, r0: R0 }; S0 += sdur; R0 += rdur; return o; });
  const T = S0; api.SEGS = SEGS; api.T = T; api.R = R0;
  $('scrub').max = T.toFixed(2);

  // ---- steps list + caption ----
  const beatBtns = cfg.steps.map((st, i) => {
    const bt = document.createElement('button'); bt.type = 'button'; bt.textContent = `${i + 1}. ${st.name}`;
    bt.addEventListener('click', () => { const s = SEGS.find(x => x.step === i); t = s.s0 + 0.001; prevT = t; render(t); });
    $('beats').appendChild(bt); return bt;
  });

  let lastStep = -1, prevT = 0;
  function render(t) {
    for (const r of [0, 1]) for (const l of ['GPU', 'ANE', 'CPU']) api.lane(r, l, 0, l === 'CPU' ? '' : 'idle');
    pills.forEach(p => p.g.setAttribute('visibility', 'hidden'));
    dots.forEach(d => d.setAttribute('visibility', 'hidden'));
    let si = SEGS.findIndex(s => t >= s.s0 && t < s.s0 + s.sdur); if (si < 0) si = SEGS.length - 1;
    const s = SEGS[si], p = clamp((t - s.s0) / s.sdur);
    const free = cfg.free.has(s.kind), hold = s.rdur === 0 && !free;
    const real = s.r0 + p * s.rdur;
    cfg.draw(s, p, t, real, api, prevT);
    $('cable').setAttribute('class', 'cable' + (t < api.flashUntil ? ' flash' : ''));
    $('clock').innerHTML = cfg.clock(s, p, t, real);
    $('clock').classList.toggle('held', hold);
    $('slow').innerHTML = hold ? 'paused <small>clock stopped</small>' : cfg.speed(s);
    $('slow').classList.toggle('held', hold);
    $('paused').setAttribute('visibility', hold ? 'visible' : 'hidden');
    if (s.step !== lastStep) {
      lastStep = s.step; const st = cfg.steps[s.step];
      $('ctitle').textContent = st.name; $('ctext').textContent = st.text; $('cnums').textContent = st.nums;
      beatBtns.forEach((bt, i) => bt.classList.toggle('on', i === s.step));
    }
    $('stime').textContent = `${t.toFixed(1)} / ${T.toFixed(1)} s`;
    $('scrub').value = t;
    prevT = t;
  }

  // ---- transport ----
  const reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  let t = reduce ? cfg.restT : 0, playing = !reduce, last = null, speed = 1;
  function setPlaying(v) { playing = v; $('play').textContent = v ? 'Pause' : 'Play'; last = null; }
  function frame(now) {
    if (playing) {
      if (last !== null) { t += (now - last) / 1000 * speed; if (t >= T) { t = 0; prevT = 0; } }
      last = now; render(t);
    }
    requestAnimationFrame(frame);
  }
  $('play').addEventListener('click', () => setPlaying(!playing));
  $('restart').addEventListener('click', () => { t = 0; prevT = 0; render(t); setPlaying(true); });
  $('speed').addEventListener('change', e => { speed = parseFloat(e.target.value) || 1; });
  $('scrub').addEventListener('input', e => { t = parseFloat(e.target.value) || 0; prevT = t; setPlaying(false); render(t); });
  document.addEventListener('keydown', e => { if (e.code === 'Space' && e.target === document.body) { e.preventDefault(); setPlaying(!playing); } });
  render(t); setPlaying(playing);
  requestAnimationFrame(frame);
}
