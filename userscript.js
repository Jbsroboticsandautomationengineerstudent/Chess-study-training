// ==UserScript==
// @name         Stockfish 19 / Maia 3 / JerichBrylle-18 Chess Board Assistant
// @namespace    https://github.com/Jbsroboticsandautomationengineerstudent/Chess-study-training
// @version      1.8.0
// @description  Switchable Stockfish 19, Maia 3, and JerichBrylle-18 board analysis
// @match        https://www.chess.com/*
// @match        https://chess.com/*
// @run-at       document-idle
// @inject-into  content
// @require      https://cdnjs.cloudflare.com/ajax/libs/chess.js/0.10.3/chess.min.js
// @require      https://cdn.jsdelivr.net/npm/onnxruntime-web@1.27.0/dist/ort.webgpu.min.js
// @connect      unpkg.com
// @connect      huggingface.co
// @connect      cas-bridge.xethub.hf.co
// @connect      cdn-lfs.hf.co
// @connect      raw.githubusercontent.com
// @grant        GM_xmlhttpRequest
// @grant        GM_getValue
// @grant        GM_setValue
// ==/UserScript==

(async () => {
  'use strict';

  if (window.top !== window || document.getElementById('maia-web-panel')) return;
  const ENGINE_BASE = 'https://unpkg.com/stockfish@19.0.1/bin/';
  const ENGINE_SCRIPT = `${ENGINE_BASE}stockfish-19-single.js`;
  const ENGINE_WASM = `${ENGINE_BASE}stockfish-19-single.wasm`;
  const ENGINE_CACHE = 'stockfish-19-assets-v1';
  const MAIA_MODEL_URL = 'https://huggingface.co/cstr/maia3-onnx-int32/resolve/main/maia3_79m_int32.onnx';
  const MAIA_MODEL_MIN_BYTES = 300_000_000;
  const ORT_DIST = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.27.0/dist/';
  const RESEARCH_DEPTH = 18;
  const STOCKFISH_NATIVE_MIN_ELO = 1320;
  const STOCKFISH_MAX_ELO = 3190;
  // Fitted from one January 2024 Lichess 5+0 shard; see web/models and tools/.
  // These are Lichess rating-conditioned choices, not Chess.com Elo estimates.
  const LICHESS_FIT_DEPTH = 6;
  const LICHESS_BETA = [0.447964, 0.521270, 0.623040, 0.596721,
    0.598167, 0.698540, 0.650618, 0.781472];
  const MAX_BOARD_ARROWS = 10;
  const STRONGEST_COLOR = '#00008A';
  const TOP_MOVE_COLORS = [STRONGEST_COLOR, '#3273b7', '#7fa7d1'];
  const REVIEW_PALETTE = {
    Brilliant: {color: '#28c0a0', icon: '!!'}, Great: {color: '#7098c0', icon: '!'},
    Best: {color: '#80b050', icon: '★'}, Excellent: {color: '#84b450', icon: '👍'},
    Good: {color: '#90b878', icon: '✓'}, Book: {color: '#c8a078', icon: '📖'},
    Inaccuracy: {color: '#e8c040', icon: '?!'}, Mistake: {color: '#f0a060', icon: '?'},
    Miss: {color: '#e87868', icon: '×'}, Blunder: {color: '#e84838', icon: '??'}
  };
  const CATEGORY_ORDER = ['Great', 'Best', 'Excellent', 'Good', 'Book',
    'Inaccuracy', 'Mistake', 'Miss', 'Blunder', 'Brilliant'];
  const REVIEW_RULES = {
    Brilliant: 'Unavailable: needs validated sacrifice analysis',
    Great: 'Best move; at least 150 cp ahead of the second choice, which is below -100 cp',
    Best: 'Evaluation loss up to 10 cp', Excellent: 'Evaluation loss up to 35 cp',
    Good: 'Evaluation loss up to 80 cp', Book: 'Curated first-move opening repertoire',
    Inaccuracy: 'Evaluation loss up to 160 cp', Mistake: 'Evaluation loss up to 300 cp',
    Miss: 'A winning +150 cp position falls to 0 or worse after a 160-300 cp loss',
    Blunder: 'Evaluation loss greater than 300 cp'
  };
  const MAIA_REVIEW_RULES = {
    Brilliant: 'Unavailable: needs verified sacrifice analysis',
    Great: 'Best evaluated move with a large Maia outcome advantage over second place',
    Best: 'Best evaluated move or model score loss up to 0.5 percentage points',
    Excellent: 'Model score loss up to 2 percentage points',
    Good: 'Model score loss up to 5 percentage points',
    Book: 'Unavailable: needs an opening book',
    Inaccuracy: 'Model score loss up to 10 percentage points',
    Mistake: 'Model score loss up to 20 percentage points',
    Miss: 'A 15–20 percentage-point loss misses a promising Maia outcome',
    Blunder: 'Model score loss greater than 20 percentage points'
  };
  const ChessClass = typeof Chess !== 'undefined' ? Chess : window.Chess;
  const ortApi = typeof ort !== 'undefined' ? ort : window.ort;
  if (!ChessClass) {
    console.error('[Stockfish 19] chess.js did not load. Check the userscript manager and CDN access.');
    return;
  }

  function readSetting(name) {
    const key = `chess-assistant-${name}`;
    try {
      if (typeof GM_getValue === 'function') {
        const value = GM_getValue(key, null);
        if (typeof value === 'string') return value;
      }
    } catch { /* Use page storage if the manager has no value store. */ }
    try { return localStorage.getItem(key); }
    catch { return null; }
  }
  function saveSetting(name, value) {
    const key = `chess-assistant-${name}`;
    try {
      if (typeof GM_setValue === 'function')
        Promise.resolve(GM_setValue(key, String(value))).catch(() => {});
    } catch { /* Keep using page storage. */ }
    try { localStorage.setItem(key, String(value)); }
    catch { /* Private browsing may disable page storage. */ }
  }

  const START_PLACEMENT = new ChessClass().fen().split(' ')[0];
  let board = null;
  let game = null;
  let worker = null;
  let workerUrl = '';
  let wasmBlobUrl = '';
  let engineReady = false;
  let engineStarting = false;
  let engineError = '';
  let engineCached = false;
  let cacheAvailable = true;
  let engineMode = (() => { const s = readSetting('engine'); return s === 'maia' ? 'maia' : s === 'jb18' ? 'jb18' : 'stockfish'; })();
  let engineGeneration = 0;
  let maiaGeneration = 0;
  let maiaSession = null;
  let maiaLoading = null;
  let maiaDownloadController = null;
  let maiaRun = null;
  let maiaValueTask = null;
  const maiaValueCache = new Map();
  let maiaError = '';
  let maiaBackend = '';
  let maiaRating = Math.max(600, Math.min(2600, Number(readSetting('maia-rating') ?? 2600) || 2600));
  let inferenceId = 0;
  let depth = Math.max(10, Math.min(25, Number(readSetting('stockfish-depth') ?? 11) || 11));
  let stockfishElo = Math.max(600, Math.min(STOCKFISH_MAX_ELO,
    Number(readSetting('stockfish-elo') ?? STOCKFISH_MAX_ELO) || STOCKFISH_MAX_ELO));
  let stockfishAutoPlan = null;
  let autoPlay = readSetting('maia-autoplay') === 'true';
  let autoNextBot = readSetting('maia-auto-next-bot') === 'true';
  let autoPlayedFen = '';
  let autoPlayTimer = 0;
  let autoPlayToken = 0;
  let nextBotTimer = 0;
  let nextBotAttempted = false;
  let activeSearch = null;
  let pendingSearch = null;
  let researchJob = null;
  let researchResult = null;
  let reviewSignature = '';
  let lastRouteMode = null;
  let categoryListSignature = '';
  let liveReview = [];
  const liveCategoryByFen = new Map();
  let livePending = null;
  let lastSearchResult = null;
  let showResearchResult = false;
  let openingName = '';
  let lastFen = '';
  let lastBoard = '';
  let missedBoard = '';
  let missedCount = 0;
  let scanTimer = 0;
  let flipOverride = readSetting('flip') === 'true';
  let shownMoves = [];
  let shownValue = null;
  let streamerMode = false;
  let streamPopup = null;
  let streamChannel = null;
  let popupChannel = null;
  let lastStreamSignature = '';
  let lastBoardOrientation = false;
  let skinBoard = null;
  let skinCheckedAt = 0;
  let boardSkin = {light: '#eeeed2', dark: '#769656', pieces: {}};
  const seenPositions = new Map();

  // =====================================================================
  // JerichBrylle-18 Engine — ported from iOS Tweak.xm
  // Uses Stockfish.js as calculation backend, applies JB-18 personality,
  // brain, instinct, gambit, and book systems on top via Boltzmann selection
  // =====================================================================
  const JB18_REPO_BASE = 'https://raw.githubusercontent.com/Jbsroboticsandautomationengineerstudent/Chess-study-training/main/jb18/';
  const JB18_CACHE_NAME = 'jb18-data-v1';
  const JB18_PVAL = [0, 1, 3, 3, 5, 9, 0];
  const JB18_PSCALE = [1.7349, 2.0972, 0.2103, 0.4348, 2.8804, 0.2674, 0.1934];
  const JB18_BASES = [
    [0.26, 0.10, 0.10, 0.08, 0.22, 0.06, 0.18],
    [0.16, 0.10, 0.28, 0.18, 0.10, 0.12, 0.06],
    [0.10, 0.26, 0.10, 0.22, 0.10, 0.06, 0.16],
  ];
  const JB18_INSP_TILT = [
    [0.08,-0.05,0.10,-0.03,0.15,0.05,0.20],[0.00,0.00,0.12,-0.05,0.25,0.10,0.15],
    [-0.03,0.05,0.08,-0.02,0.18,0.08,0.12],[0.02,0.03,0.15,0.05,0.20,0.03,0.10],
    [0.10,-0.02,0.08,-0.08,0.12,0.00,0.18],[0.06,0.10,0.12,0.15,-0.05,0.08,-0.03],
    [0.04,0.12,0.05,0.10,-0.02,0.06,0.00],[0.12,0.15,-0.05,0.08,-0.08,0.02,-0.05],
    [0.15,0.12,0.08,0.10,-0.10,0.05,-0.08],[0.10,0.18,0.06,0.12,-0.12,0.08,-0.03],
    [0.03,-0.05,0.08,0.05,0.22,0.10,0.12],[-0.05,-0.08,0.15,-0.03,0.25,0.12,0.18],
  ];
  const JB18_INSP_RISK = [0.15,0.25,0.20,0.18,0.10,-0.10,-0.05,-0.15,-0.10,-0.12,0.20,0.30];
  let jb18Elo = Math.max(400, Math.min(2800, Number(readSetting('jb18-elo') ?? 2800) || 2800));
  let jb18OpeningBook = null;
  let jb18MasterBook = null;
  let jb18Instinct = null;
  let jb18BooksLoading = false;
  let jb18BooksLoaded = false;
  let jb18Error = '';
  let jb18SearchActive = false;
  let jb18LastFen = '';
  const jb18Brain = {
    confidence: 0, frustration: 0, fear: 0, excitement: 0, lastEval: 0,
    plan: 6, planSince: 0, moveCount: 0, playGambit: false,
    inspTilt: new Float64Array(7), inspRisk: 0,
    oppAggression: 0.3, oppGreed: 0.3, frustCarry: 0,
    moodAlpha: [0.40, 0.35, 0.25],
  };

  function jb18InterpolateElo(elo) {
    const anchors = [400, 1200, 1987, 2400, 2700, 2800];
    const depths  = [1, 2, 4, 8, 12, 16];
    const deltas  = [400, 110, 25, 18, 15, 15];
    const pBlinks = [0.10, 0.12, 0.05, 0.01, 0.002, 0.0015];
    const dBlinks = [700, 450, 220, 150, 120, 110];
    const times   = [80, 150, 250, 400, 600, 800];
    if (elo <= anchors[0]) return { depth: depths[0], window: deltas[0], pBlink: pBlinks[0], deltaBlink: dBlinks[0], timeMs: times[0] };
    if (elo >= anchors[5]) return { depth: depths[5], window: deltas[5], pBlink: pBlinks[5], deltaBlink: dBlinks[5], timeMs: times[5] };
    let i = 0;
    while (i < 4 && anchors[i + 1] < elo) i++;
    const t = (elo - anchors[i]) / (anchors[i + 1] - anchors[i]);
    return {
      depth: Math.round(depths[i] + t * (depths[i + 1] - depths[i])),
      window: Math.round(deltas[i] + t * (deltas[i + 1] - deltas[i])),
      pBlink: pBlinks[i] + t * (pBlinks[i + 1] - pBlinks[i]),
      deltaBlink: Math.round(dBlinks[i] + t * (dBlinks[i + 1] - dBlinks[i])),
      timeMs: Math.max(200, Math.round(times[i] + t * (times[i + 1] - times[i]))),
    };
  }

  function jb18ParseBoard(fen) {
    const b = { sq: new Int8Array(64), turn: 1, epSq: -1, kSq: [-1, -1] };
    const parts = fen.split(' ');
    let rank = 7, file = 0;
    for (const ch of parts[0]) {
      if (ch === '/') { rank--; file = 0; }
      else if (ch >= '1' && ch <= '8') file += Number(ch);
      else {
        const s = rank * 8 + file;
        const map = { p: 1, n: 2, b: 3, r: 4, q: 5, k: 6 };
        const pt = map[ch.toLowerCase()] || 0;
        if (pt) {
          b.sq[s] = ch === ch.toUpperCase() ? pt : -pt;
          if (pt === 6) b.kSq[ch === ch.toUpperCase() ? 1 : 0] = s;
        }
        file++;
      }
    }
    b.turn = parts[1] === 'b' ? -1 : 1;
    if (parts[3] && parts[3] !== '-') {
      const ef = parts[3].charCodeAt(0) - 97, er = Number(parts[3][1]) - 1;
      if (ef >= 0 && ef < 8 && er >= 0 && er < 8) b.epSq = er * 8 + ef;
    }
    return b;
  }

  function jb18PieceAttacks(b, from, pt, side, to) {
    const df = (to & 7) - (from & 7), dr = (to >> 3) - (from >> 3);
    switch (pt) {
      case 1: return dr === side && (df === 1 || df === -1);
      case 2: return (Math.abs(df) === 1 && Math.abs(dr) === 2) || (Math.abs(df) === 2 && Math.abs(dr) === 1);
      case 6: return Math.abs(df) <= 1 && Math.abs(dr) <= 1 && (df || dr);
      case 3: {
        if (Math.abs(df) !== Math.abs(dr) || !df) return false;
        const sf = df > 0 ? 1 : -1, sr = dr > 0 ? 1 : -1;
        let f = (from & 7) + sf, r = (from >> 3) + sr;
        while (f !== (to & 7) || r !== (to >> 3)) { if (b.sq[r * 8 + f]) return false; f += sf; r += sr; }
        return true;
      }
      case 4: {
        if (df && dr) return false;
        const sf = Math.sign(df), sr = Math.sign(dr);
        let f = (from & 7) + sf, r = (from >> 3) + sr;
        while (f !== (to & 7) || r !== (to >> 3)) { if (b.sq[r * 8 + f]) return false; f += sf; r += sr; }
        return true;
      }
      case 5: return jb18PieceAttacks(b, from, 3, side, to) || jb18PieceAttacks(b, from, 4, side, to);
      default: return false;
    }
  }

  function jb18SqAttackedBy(b, sq, side) {
    for (let s = 0; s < 64; s++) {
      const p = b.sq[s];
      if ((p > 0 ? 1 : p < 0 ? -1 : 0) === side && jb18PieceAttacks(b, s, Math.abs(p), side, sq)) return true;
    }
    return false;
  }

  function jb18DoMove(b, from, to, promo) {
    const a = { sq: new Int8Array(b.sq), turn: -b.turn, epSq: -1, kSq: [b.kSq[0], b.kSq[1]] };
    const pt = Math.abs(a.sq[from]);
    const side = a.sq[from] > 0 ? 1 : -1;
    if (pt === 1 && to === b.epSq) a.sq[(from >> 3) * 8 + (to & 7)] = 0;
    a.sq[to] = a.sq[from]; a.sq[from] = 0;
    if (promo) a.sq[to] = promo * side;
    if (pt === 6 && Math.abs((to & 7) - (from & 7)) === 2) {
      let rf, rt;
      if ((to & 7) > (from & 7)) { rf = (from >> 3) * 8 + 7; rt = (from >> 3) * 8 + 5; }
      else { rf = (from >> 3) * 8; rt = (from >> 3) * 8 + 3; }
      a.sq[rt] = a.sq[rf]; a.sq[rf] = 0;
    }
    if (pt === 6) a.kSq[side === 1 ? 1 : 0] = to;
    return a;
  }

  function jb18CentreDist(sq) { return 1.0 - (Math.abs(3.5 - (sq & 7)) + Math.abs(3.5 - (sq >> 3))) / 7.0; }

  function jb18GamePhase(b) {
    let npm = 0;
    for (let s = 0; s < 64; s++) { const pt = Math.abs(b.sq[s]); if (pt >= 2 && pt <= 5) npm += JB18_PVAL[pt]; }
    return npm > 26 ? 0 : 1;
  }

  function jb18InstFeatures(b, from, to, promo) {
    const f = new Float64Array(22);
    const pt = Math.abs(b.sq[from]);
    const side = b.sq[from] > 0 ? 1 : -1;
    let capPt = 0;
    if (b.sq[to] && (b.sq[to] > 0 ? 1 : -1) === -side) capPt = Math.abs(b.sq[to]);
    if (pt === 1 && to === b.epSq) capPt = 1;
    if (capPt) { f[0] = 1.0; f[1] = (JB18_PVAL[capPt] - (jb18SqAttackedBy(b, to, -side) ? JB18_PVAL[pt] : 0)) / 9.0; }
    if (promo) f[3] = 1.0;
    if (pt === 6 && Math.abs((to & 7) - (from & 7)) === 2) f[4] = 1.0;
    if (pt >= 1 && pt <= 6) f[4 + pt] = 1.0;
    f[11] = jb18CentreDist(to);
    const back = side === 1 ? 0 : 7;
    if ((pt === 2 || pt === 3) && (from >> 3) === back) f[12] = 1.0;
    let dr = (to >> 3) - (from >> 3); if (side === -1) dr = -dr;
    f[13] = dr > 0 ? dr / 7.0 : 0;
    if (dr < 0) f[14] = 1.0;
    if (capPt && JB18_PVAL[capPt] === JB18_PVAL[pt] && pt !== 1) f[21] = 1.0;
    if (pt === 6) f[19] = jb18CentreDist(to) - jb18CentreDist(from);
    const after = jb18DoMove(b, from, to, promo);
    const movePt = promo || pt;
    const oppK = b.kSq[(-side + 1) / 2];
    if (oppK >= 0 && jb18SqAttackedBy(after, oppK, side)) f[2] = 1.0;
    if (oppK >= 0) {
      let cnt = 0;
      for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) {
        const kf = (oppK & 7) + dx, kr = (oppK >> 3) + dy;
        if (kf >= 0 && kf < 8 && kr >= 0 && kr < 8 && jb18PieceAttacks(after, to, movePt, side, kr * 8 + kf)) cnt++;
      }
      f[15] = cnt / 4.0;
    }
    if (pt !== 6 && jb18SqAttackedBy(after, to, -side)) {
      let low = false;
      for (let s = 0; s < 64 && !low; s++) {
        const ap = after.sq[s], as2 = ap > 0 ? 1 : ap < 0 ? -1 : 0;
        if (as2 === -side) {
          const apt = Math.abs(ap);
          if (JB18_PVAL[apt] < JB18_PVAL[pt] && jb18PieceAttacks(after, s, apt, -side, to)) low = true;
        }
      }
      if (low || !jb18SqAttackedBy(after, to, side)) f[16] = JB18_PVAL[pt] / 9.0;
    }
    if (pt === 1) {
      let passed = true;
      for (let df2 = -1; df2 <= 1 && passed; df2++) {
        const pf = (to & 7) + df2; if (pf < 0 || pf >= 8) continue;
        if (side === 1) { for (let r = (to >> 3) + 1; r < 8 && passed; r++) if (after.sq[r * 8 + pf] === -1) passed = false; }
        else { for (let r = (to >> 3) - 1; r >= 0 && passed; r--) if (after.sq[r * 8 + pf] === 1) passed = false; }
      }
      if (passed) f[18] = 1.0;
    }
    { let cnt = 0;
      for (let s = 0; s < 64; s++) {
        const sp = after.sq[s];
        if ((sp > 0 ? 1 : sp < 0 ? -1 : 0) === -side && jb18PieceAttacks(after, to, movePt, side, s)) cnt++;
      }
      f[20] = cnt / 4.0;
    }
    return f;
  }

  function jb18KingZoneAttacks(b, kingSide) {
    const kSq = b.kSq[kingSide === 1 ? 1 : 0];
    if (kSq < 0) return 0;
    let cnt = 0;
    const opp = -kingSide;
    for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) {
      const f = (kSq & 7) + dx, r = (kSq >> 3) + dy;
      if (f >= 0 && f < 8 && r >= 0 && r < 8 && jb18SqAttackedBy(b, r * 8 + f, opp)) cnt++;
    }
    return cnt;
  }

  function jb18BrainAmplitude(elo) { return 1.0 - 0.75 * Math.max(0, Math.min(1, (elo - 400) / 2400)); }

  function jb18BrainNewGame() {
    const carry = jb18Brain.frustCarry;
    Object.assign(jb18Brain, {
      confidence: 0, fear: 0, excitement: 0, lastEval: 0,
      frustration: 0.5 * carry * 0.2, plan: 6, planSince: 0, moveCount: 0,
      playGambit: Math.random() < 0.75, moodAlpha: [0.40, 0.35, 0.25],
    });
    for (let i = 0; i < 7; i++) {
      let sum = 0;
      for (let m = 0; m < 12; m++) sum += JB18_INSP_TILT[m][i];
      jb18Brain.inspTilt[i] = sum / 12;
    }
    let riskSum = 0;
    for (let m = 0; m < 12; m++) riskSum += JB18_INSP_RISK[m];
    jb18Brain.inspRisk = riskSum / 12;
    jb18Brain.oppAggression = 0.8 * jb18Brain.oppAggression + 0.2 * 0.3;
    jb18Brain.oppGreed = 0.8 * jb18Brain.oppGreed + 0.2 * 0.3;
  }

  function jb18BrainFeel(b, side, vNow) {
    const prev = jb18Brain.moveCount > 0 ? jb18Brain.lastEval : vNow;
    const drop = prev - vNow;
    jb18Brain.frustration *= 0.55;
    if (drop >= 120 && Math.abs(prev) < 2000)
      jb18Brain.frustration = Math.min(1.0, jb18Brain.frustration + Math.min(1.0, drop / 400));
    const danger = jb18KingZoneAttacks(b, side);
    jb18Brain.fear = 0.6 * jb18Brain.fear + 0.4 * Math.min(1, Math.max(0, (danger - 2) / 5));
    const myAttack = jb18KingZoneAttacks(b, -side);
    const rising = vNow - prev;
    jb18Brain.excitement = 0.6 * jb18Brain.excitement + 0.4 * Math.min(1, Math.max(0, (myAttack - 2) / 5 + Math.max(0, rising) / 300));
    jb18Brain.confidence = 0.7 * jb18Brain.confidence + 0.3 * Math.tanh(vNow / 300);
    jb18Brain.lastEval = vNow;
    jb18Brain.frustCarry = jb18Brain.frustration;
    jb18Brain.moveCount++;
  }

  function jb18BrainUpdatePlan(b, side, v, ply) {
    if (jb18Brain.plan < 6 && ply - jb18Brain.planSince < 14 && Math.abs(v - jb18Brain.lastEval) < 150) return;
    let npm = 0;
    for (let s = 0; s < 64; s++) { const pt = Math.abs(b.sq[s]); if (pt >= 2 && pt <= 5) npm += JB18_PVAL[pt]; }
    const oppK = b.kSq[(-side + 1) / 2];
    let hasPasser = false;
    for (let s = 0; s < 64 && !hasPasser; s++) {
      const p = b.sq[s]; if (!p) continue;
      const pSide = p > 0 ? 1 : -1;
      if (Math.abs(p) !== 1 || pSide !== side) continue;
      const r = s >> 3, f = s & 7;
      const adv = side === 1 ? r : (7 - r);
      if (adv < 3) continue;
      let passed = true;
      for (let df = -1; df <= 1 && passed; df++) {
        const pf = f + df; if (pf < 0 || pf >= 8) continue;
        if (side === 1) { for (let pr = r + 1; pr < 8 && passed; pr++) if (b.sq[pr * 8 + pf] === -1) passed = false; }
        else { for (let pr = r - 1; pr >= 0 && passed; pr--) if (b.sq[pr * 8 + pf] === 1) passed = false; }
      }
      if (passed) hasPasser = true;
    }
    let plan;
    if (npm <= 14) plan = hasPasser ? 2 : 3;
    else if (v >= 180) plan = 4;
    else if (v <= -150) plan = 5;
    else if (oppK >= 0) { const kf = oppK & 7; plan = kf >= 5 ? 0 : kf <= 2 ? 1 : 6; }
    else plan = 6;
    if (plan !== jb18Brain.plan) jb18Brain.planSince = ply;
    jb18Brain.plan = plan;
  }

  function jb18BrainRisk(elo) {
    const A = jb18BrainAmplitude(elo);
    let r = 0.6 * jb18Brain.excitement + 0.5 * jb18Brain.frustration - 0.6 * jb18Brain.fear
      + 0.35 * (0.5 - jb18Brain.oppAggression) - 0.25 * Math.max(0, jb18Brain.oppAggression - 0.5) * 2;
    r += jb18Brain.inspRisk;
    return Math.max(-1, Math.min(1, A * r + (1 - A) * 0.3 * r));
  }

  function jb18BrainTauMult(elo) { return 1.0 + jb18BrainAmplitude(elo) * 0.6 * jb18Brain.frustration; }

  function jb18BrainBlinkMult(elo, ply) {
    const A = jb18BrainAmplitude(elo), fat = Math.max(0, Math.min(1, (ply - 80) / 120));
    return Math.max(0.7, Math.min(2.5, 1.0 + A * (0.8 * jb18Brain.frustration + 0.5 * jb18Brain.fear + 0.6 * fat)));
  }

  function jb18BrainPlanBonus(b, from, to, side, vBest) {
    const pt = Math.abs(b.sq[from]);
    const oppK = b.kSq[(-side + 1) / 2];
    switch (jb18Brain.plan) {
      case 0: case 1: {
        if (oppK < 0 || pt === 6) return 0;
        const d0 = Math.max(Math.abs((from & 7) - (oppK & 7)), Math.abs((from >> 3) - (oppK >> 3)));
        const d1 = Math.max(Math.abs((to & 7) - (oppK & 7)), Math.abs((to >> 3) - (oppK >> 3)));
        return d1 < d0 ? 1.0 : 0.0;
      }
      case 2: {
        if (pt === 1) { const adv = side === 1 ? (from >> 3) : (7 - (from >> 3)); if (adv >= 3) return 1.0; }
        if (pt === 4) return 0.6;
        return 0;
      }
      case 3: {
        if (pt !== 6) return 0;
        const d0 = Math.abs(3.5 - (from & 7)) + Math.abs(3.5 - (from >> 3));
        const d1 = Math.abs(3.5 - (to & 7)) + Math.abs(3.5 - (to >> 3));
        return d1 < d0 ? 1.0 : 0.0;
      }
      case 4: {
        let capPt = 0;
        if (b.sq[to] && (b.sq[to] > 0 ? 1 : -1) === -side) capPt = Math.abs(b.sq[to]);
        return (capPt >= 2 && JB18_PVAL[capPt] >= JB18_PVAL[pt]) ? 1.0 : 0.0;
      }
      case 5: {
        const af = jb18DoMove(b, from, to, 0);
        const oK = b.kSq[(-side + 1) / 2];
        const chk = oK >= 0 && jb18SqAttackedBy(af, oK, side);
        let cpt = 0;
        if (b.sq[to] && (b.sq[to] > 0 ? 1 : -1) === -side) cpt = Math.abs(b.sq[to]);
        return (chk || cpt) ? 0.6 : 0.0;
      }
      case 6: {
        if (pt >= 2 && pt <= 4) {
          let a0 = 0, a1 = 0;
          const af = jb18DoMove(b, from, to, 0);
          for (let s = 0; s < 64; s++) { if (jb18PieceAttacks(b, from, pt, side, s)) a0++; if (jb18PieceAttacks(af, to, pt, side, s)) a1++; }
          return a1 >= a0 + 3 ? 1.0 : 0.0;
        }
        return 0;
      }
      default: return 0;
    }
  }

  function jb18BrainDrawFeeling(vBest) {
    if (vBest >= -40) return -0.3;
    if (vBest <= -150) return 0.3;
    return 0;
  }

  function jb18PersonalityJ(b, from, to, promo, side, evalScore) {
    const pt = Math.abs(b.sq[from]);
    let capPt = 0;
    if (b.sq[to] && (b.sq[to] > 0 ? 1 : -1) === -side) capPt = Math.abs(b.sq[to]);
    if (pt === 1 && to === b.epSq) capPt = 1;
    const af = jb18DoMove(b, from, to, promo);
    const oppK = b.kSq[(-side + 1) / 2], myK = b.kSq[(side + 1) / 2];
    const chk = oppK >= 0 && jb18SqAttackedBy(af, oppK, side);
    let myAtt = 0, opAtt = 0;
    if (oppK >= 0) for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) {
      const f = (oppK & 7) + dx, r = (oppK >> 3) + dy;
      if (f >= 0 && f < 8 && r >= 0 && r < 8 && jb18SqAttackedBy(af, r * 8 + f, side)) myAtt++;
    }
    if (myK >= 0) for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) {
      const f = (myK & 7) + dx, r = (myK >> 3) + dy;
      if (f >= 0 && f < 8 && r >= 0 && r < 8 && jb18SqAttackedBy(af, r * 8 + f, -side)) opAtt++;
    }
    const cTo = jb18CentreDist(to), cFr = jb18CentreDist(from);
    let dr = (to >> 3) - (from >> 3); if (side === -1) dr = -dr;
    const back = side === 1 ? 0 : 7;
    const dev = (pt === 2 || pt === 3) && (from >> 3) === back;
    const castle = pt === 6 && Math.abs((to & 7) - (from & 7)) === 2;
    const quiet = !capPt && !chk;
    const behind = evalScore < -100 ? Math.min(1, (-evalScore - 100) / 300) : 0;
    let pcs = 0; for (let s = 0; s < 64; s++) if (b.sq[s]) pcs++;
    const cx = Math.min(1, pcs / 28);
    const raw = [
      (myAtt - opAtt) / 10,
      (capPt ? (JB18_PVAL[capPt] - JB18_PVAL[pt]) / 9 : 0) + (cTo - cFr) * 0.5,
      quiet ? cx * 0.8 : 0,
      (dr > 0 ? dr / 7 : 0) + (castle ? 0.5 : 0) + (dev ? 0.3 : 0),
      myAtt / 4 + (capPt && !jb18SqAttackedBy(b, to, side) ? 0.5 : 0),
      behind * ((chk ? 1 : 0) + (capPt ? 0.5 : 0)),
      (dev ? 0.5 : 0) + (dr > 0 ? dr / 14 : 0) + (chk ? 0.3 : 0),
    ];
    let J = 0;
    for (let i = 0; i < 7; i++) {
      const hat = Math.tanh(raw[i] / (2 * JB18_PSCALE[i]));
      const w = (JB18_BASES[0][i] * jb18Brain.moodAlpha[0] + JB18_BASES[1][i] * jb18Brain.moodAlpha[1] + JB18_BASES[2][i] * jb18Brain.moodAlpha[2])
        * (1 + jb18Brain.inspTilt[i]);
      J += w * hat;
    }
    return J;
  }

  function jb18FenToEPD(fen) {
    let spaces = 0;
    for (let i = 0; i < fen.length; i++) {
      if (fen[i] === ' ') { spaces++; if (spaces === 4) return fen.substring(0, i); }
    }
    return fen;
  }

  const JB18_GAMBIT = [
    ["2kr1b1r/ppp2ppp/2n1b3/q5N1/3p4/5N2/PPP2PPP/R1BQR1K1 w - -","g5e6"],
    ["2kr1b1r/ppp3pp/2n1p3/q7/3p4/5N2/PPP2PPP/R1BQR1K1 w - -","e1e6"],
    ["r1b1k1nr/pppp1ppp/2n2q2/b7/2B1P3/1Qp2N2/P4PPP/RNB2RK1 w kq -","e4e5"],
    ["r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq -","d2d4"],
    ["rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq -","g1f3"],
    ["rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq -","e7e5"],
    ["rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -","e2e4"],
    ["r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq -","d2d4"],
    ["rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq -","b8c6"],
    ["r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq -","f1c4"],
    ["r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq -","g8f6"],
    ["r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/3P1N2/PPP2PPP/RNBQK2R b KQkq -","f8e7"],
    ["r1bqkb1r/pppp1ppp/2n2n2/4p3/2BPP3/5N2/PPP2PPP/RNBQK2R b KQkq -","e5d4"],
    ["r1bqkb1r/pppp1ppp/2n2n2/8/2BpP3/5N2/PPP2PPP/RNBQK2R w KQkq -","e1g1"],
    ["r1bqkb1r/pppp1ppp/2n2n2/8/2BpP3/5N2/PPP2PPP/RNBQ1RK1 b kq -","f6e4"],
    ["r1bqkb1r/pppp1ppp/2n5/8/2Bpn3/5N2/PPP2PPP/RNBQ1RK1 w kq -","f1e1"],
    ["r1bqkb1r/pppp1ppp/2n5/8/2Bpn3/5N2/PPP2PPP/RNBQR1K1 b kq -","d7d5"],
    ["r1bqkb1r/ppp2ppp/2n5/3p4/2Bpn3/5N2/PPP2PPP/RNBQR1K1 w kq -","c4d5"],
    ["rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq -","g8f6"],
    ["rnbqkbnr/pppppppp/8/8/2P5/8/PP1PPPPP/RNBQKBNR b KQkq -","g8f6"],
    ["rnbqkb1r/pppppppp/5n2/8/2PP4/8/PP2PPPP/RNBQKBNR b KQkq -","c7c5"],
    ["rnbqkb1r/pppppppp/5n2/8/2P5/2N5/PP1PPPPP/R1BQKBNR b KQkq -","c7c5"],
    ["rnbqkb1r/pp1ppppp/5n2/2p5/2PP4/5N2/PP2PPPP/RNBQKB1R b KQkq -","c5d4"],
  ];

  function jb18GambitLookup(fen) {
    if (!jb18Brain.playGambit) return '';
    const epd = jb18FenToEPD(fen);
    for (const [gepd, uci] of JB18_GAMBIT) if (epd === gepd) return uci;
    return '';
  }

  function jb18BookLookup(fen) {
    if (!jb18OpeningBook && !jb18MasterBook) return '';
    const epd = jb18FenToEPD(fen);
    const combined = {};
    for (const book of [jb18OpeningBook, jb18MasterBook]) {
      if (!book) continue;
      const node = book[epd];
      if (!node || typeof node !== 'object') continue;
      for (const [uci, entry] of Object.entries(node)) {
        if (uci === '@names' || typeof entry !== 'object') continue;
        if (combined[uci]) {
          combined[uci].n += (entry.n || 0);
          combined[uci].sharp += (entry.sharp || 0);
        } else {
          combined[uci] = { n: entry.n || 0, sharp: entry.sharp || 0 };
        }
      }
    }
    const keys = Object.keys(combined);
    if (!keys.length) return '';
    const candidates = keys.map(uci => {
      const e = combined[uci];
      const pop = Math.log(1 + e.n) / Math.log(11);
      const sharpRatio = Math.min(1, e.sharp / Math.max(1, e.n));
      const taste = 1.2 * pop + 0.3 * sharpRatio;
      const noise = (Math.random() - 0.5) * 0.08;
      return { uci, score: taste + noise };
    });
    const maxScore = Math.max(...candidates.map(c => c.score));
    let sum = 0;
    for (const c of candidates) { c.prob = Math.exp((c.score - maxScore) * 12); sum += c.prob; }
    let r = Math.random() * sum;
    for (const c of candidates) { r -= c.prob; if (r <= 0) return c.uci; }
    return candidates[candidates.length - 1].uci;
  }

  async function jb18LoadBooks() {
    if (jb18BooksLoaded || jb18BooksLoading) return;
    jb18BooksLoading = true;
    setStatus('JB-18 · Loading book data…');
    try {
      const load = async (name) => {
        const url = `${JB18_REPO_BASE}${name}`;
        try {
          const cached = await cachedAsset(url);
          if (cached) return JSON.parse(await cached.text());
        } catch { /* cache miss */ }
        setStatus(`JB-18 · Downloading ${name}…`);
        const blob = await downloadAsset(url);
        await saveEngineAsset(url, blob);
        return JSON.parse(await blob.text());
      };
      const [openings, masterbook, instinct] = await Promise.all([
        load('jb18_openings.json'), load('jb18_masterbook.json'), load('jb18_instinct.json')
      ]);
      jb18OpeningBook = openings?.tree || openings;
      jb18MasterBook = masterbook?.tree || masterbook;
      jb18Instinct = instinct;
      jb18BooksLoaded = true;
      jb18BooksLoading = false;
      jb18Error = '';
      setStatus('JB-18 · Books loaded. Scanning board…');
    } catch (err) {
      jb18BooksLoading = false;
      jb18Error = `JB-18 book load failed: ${err.message}`;
      setStatus(jb18Error);
    }
  }

  function jb18SelectMove(scoredMoves, fen, elo) {
    if (!scoredMoves.length) return null;
    const ep = jb18InterpolateElo(elo);
    const ply = Number(fen.split(' ')[5] || 1) * 2 - (fen.split(' ')[1] === 'w' ? 2 : 1);
    const isNewGame = ply <= 1;
    if (isNewGame) jb18BrainNewGame();

    const gambitMove = jb18GambitLookup(fen);
    if (gambitMove) {
      const match = scoredMoves.find(m => m.uci === gambitMove);
      if (match) return match;
    }

    const bookMove = jb18BookLookup(fen);
    if (bookMove) {
      const match = scoredMoves.find(m => m.uci === bookMove);
      if (match) return match;
    }

    const bestScore = scoredMoves[0].cp;
    const instBoard = jb18ParseBoard(fen);
    const instPhase = jb18GamePhase(instBoard);
    const brainSide = instBoard.turn;
    const hasInstinct = jb18Instinct && jb18Instinct.w;
    const instW = hasInstinct ? jb18Instinct.w : [[],[]];

    jb18BrainFeel(instBoard, brainSide, bestScore);
    jb18BrainUpdatePlan(instBoard, brainSide, bestScore, ply);

    let persScale = Math.max(0, (2600 - elo) / 1200);
    persScale = persScale * persScale;

    const blinkP = persScale * ep.pBlink * jb18BrainBlinkMult(elo, ply);
    if (blinkP > 0 && Math.random() < blinkP && scoredMoves.length > 1) {
      const blinkPool = scoredMoves.filter(m => m.cp < bestScore - ep.window && m.cp >= bestScore - ep.deltaBlink);
      if (blinkPool.length) return blinkPool[Math.floor(Math.random() * blinkPool.length)];
    }

    const tau = (0.08 + 0.04 * jb18Brain.moodAlpha[2]) * jb18BrainTauMult(elo);
    const brainA = jb18BrainAmplitude(elo);
    const brainRiskVal = jb18BrainRisk(elo);
    const instAlpha = hasInstinct ? 0.4 : 0;

    const eligible = scoredMoves.filter(m => m.cp >= bestScore - ep.window);
    if (eligible.length <= 1 || tau < 0.001) return scoredMoves[0];

    const maxS = eligible[0].cp;
    const probs = [];
    let sumP = 0;
    for (const e of eligible) {
      let from = -1, to = -1, pm = 0;
      if (e.uci.length >= 4) {
        from = (e.uci.charCodeAt(1) - 49) * 8 + (e.uci.charCodeAt(0) - 97);
        to = (e.uci.charCodeAt(3) - 49) * 8 + (e.uci.charCodeAt(2) - 97);
        if (e.uci.length >= 5) pm = { q: 5, r: 4, b: 3, n: 2 }[e.uci[4]] || 0;
      }

      let instLogit = 0;
      if (hasInstinct && from >= 0) {
        const feat = jb18InstFeatures(instBoard, from, to, pm);
        for (let fi = 0; fi < 22; fi++) instLogit += instW[instPhase][fi] * feat[fi];
      }

      const persJ = from >= 0 ? jb18PersonalityJ(instBoard, from, to, pm, brainSide, bestScore) : 0;
      const planB = from >= 0 ? jb18BrainPlanBonus(instBoard, from, to, brainSide, bestScore) : 0;
      const drawF = jb18BrainDrawFeeling(bestScore);
      const brainJ = 0.10 * (0.5 + 0.5 * brainA) * planB + 0.06 * brainRiskVal * persJ + 0.25 * drawF;

      let baitJ = 0;
      if (from >= 0 && ep.depth >= 6 && e.cp >= bestScore - 10) {
        const afterBait = jb18DoMove(instBoard, from, to, pm);
        const movePt = pm || Math.abs(instBoard.sq[from]);
        if (movePt !== 6 && jb18SqAttackedBy(afterBait, to, -brainSide) && !jb18SqAttackedBy(afterBait, to, brainSide)) {
          const hangVal = JB18_PVAL[movePt] * 100;
          if (hangVal >= 250 || (hangVal >= 100 && ply < 24)) {
            const wBait = 0.12 * (1 + 0.6 * jb18Brain.moodAlpha[2] + 0.4 * jb18Brain.moodAlpha[0]);
            baitJ = wBait * Math.tanh(hangVal / 300);
          }
        }
      }

      const exponent = (e.cp - maxS) / (tau * 100) + persScale * (instAlpha * instLogit + 0.3 * persJ + brainJ + baitJ);
      const p = Math.exp(exponent);
      probs.push(p);
      sumP += p;
    }

    let r = Math.random() * sumP;
    for (let i = 0; i < eligible.length; i++) {
      r -= probs[i];
      if (r <= 0) return eligible[i];
    }
    return eligible[eligible.length - 1];
  }

  let jb18Generation = 0;
  let jb18PendingFen = null;

  function jb18RequestAnalysis(fen) {
    if (engineMode !== 'jb18' || !game || fen === jb18LastFen) return;
    jb18LastFen = fen;
    if (!jb18BooksLoaded && !jb18BooksLoading) void jb18LoadBooks();

    clearTimeout(autoPlayTimer);
    autoPlayToken++;
    showStockfishAutoPlan(null);

    if (!game.moves().length) { setStatus('No legal moves in this position.'); return; }

    if (!engineReady && !engineStarting) {
      jb18PendingFen = fen;
      void startJB18Engine();
      return;
    }
    if (!engineReady) { jb18PendingFen = fen; return; }

    jb18PendingFen = null;
    jb18SearchActive = true;
    const gen = ++jb18Generation;
    const ep = jb18InterpolateElo(jb18Elo);
    const searchDepth = Math.max(ep.depth, 11);
    const legal = game.moves({ verbose: true }).map(m => `${m.from}${m.to}${m.promotion || ''}`);
    const multipv = Math.min(legal.length, 20);

    configureStockfishStrength();
    worker.postMessage('setoption name UCI_LimitStrength value false');
    worker.postMessage(`setoption name MultiPV value ${multipv}`);
    worker.postMessage(`position fen ${fen}`);
    worker.postMessage(`go depth ${searchDepth}`);
    setStatus(`JB-18 · analyzing depth ${searchDepth}…`);

    const lines = new Map();
    let finished = false;

    const originalOnMessage = worker.onmessage;
    worker.onmessage = event => {
      if (gen !== jb18Generation || engineMode !== 'jb18') {
        worker.onmessage = originalOnMessage;
        return;
      }
      for (const line of String(event.data).split(/\r?\n/)) {
        if (!line.trim()) continue;
        if (line.startsWith('info ') && !finished) {
          const score = /\bscore (cp|mate) (-?\d+)/.exec(line);
          if (!score || /\b(?:upperbound|lowerbound)\b/.test(line)) continue;
          const foundDepth = Number(/\bdepth (\d+)/.exec(line)?.[1] || 0);
          const rank = Number(/\bmultipv (\d+)/.exec(line)?.[1] || 1);
          const pv = /\bpv ([a-h][1-8][a-h][1-8][qrbn]?)/.exec(line)?.[1];
          if (!pv || !legal.includes(pv)) continue;
          const cp = score[1] === 'cp' ? Number(score[2]) : (score[1] === 'mate' ? (Number(score[2]) > 0 ? 9999 : -9999) : 0);
          const wdl = /\bwdl (\d+) (\d+) (\d+)/.exec(line);
          const prev = lines.get(rank);
          if (!prev || foundDepth >= prev.depth) lines.set(rank, { uci: pv, cp, depth: foundDepth, wdl: wdl ? wdl.slice(1).map(Number) : null });
          if (rank === 1) {
            showValue({ cp, wdl: wdl ? wdl.slice(1).map(Number) : null }, game.turn() === 'b');
            setStatus(`JB-18 · depth ${foundDepth}/${searchDepth}`);
          }
          continue;
        }
        if (line.startsWith('bestmove ') && !finished) {
          finished = true;
          jb18SearchActive = false;
          worker.onmessage = originalOnMessage;

          const allMoves = [...lines.values()].sort((a, b) => b.cp - a.cp);
          if (!allMoves.length) { clearPrediction(); setStatus('JB-18 returned no moves.'); return; }

          const selected = jb18SelectMove(allMoves, fen, jb18Elo);
          if (!selected) { clearPrediction(); return; }

          const best = allMoves[0];
          shownMoves = [{ uci: selected.uci, label: `${selected.cp >= 0 ? '+' : ''}${selected.cp} cp`,
            metric: 'JB-18 · engine score', rank: 1, color: STRONGEST_COLOR, icon: null, category: 'Best', opacity: 1 }];

          if (multiArrowPage()) {
            for (let i = 0; i < Math.min(allMoves.length, MAX_BOARD_ARROWS); i++) {
              const m = allMoves[i];
              if (m.uci === selected.uci) continue;
              const loss = Math.max(0, best.cp - m.cp);
              const cat = qualityFromLoss(loss, best.cp, m.cp, false).category;
              const visual = REVIEW_PALETTE[cat];
              shownMoves.push({ uci: m.uci, label: `${m.cp >= 0 ? '+' : ''}${m.cp} cp`,
                metric: `${cat} · engine score`, rank: shownMoves.length + 1,
                color: visual?.color || '#9ebcda', icon: visual?.icon, category: cat,
                opacity: Math.max(0.42, 1 - shownMoves.length * 0.07) });
            }
          }

          movesEl.replaceChildren();
          for (const move of shownMoves) {
            const item = document.createElement('li');
            item.textContent = `${move.uci} · ${move.metric} ${move.label}`;
            if (move.color) item.style.color = move.color;
            movesEl.appendChild(item);
          }

          showValue({ cp: best.cp, wdl: best.wdl }, game.turn() === 'b');
          stockfishAutoPlan = { fen, uci: selected.uci, cp: selected.cp, category: 'Best' };
          drawArrows();
          maybeAutoPlay(fen, selected.uci);
          setStatus(`JB-18 · depth ${allMoves[0]?.depth || searchDepth} · ${game.turn() === 'b' ? 'Black' : 'White'} to move`);
          publishStreamState();
          return;
        }
      }
    };
  }

  async function startJB18Engine() {
    if (engineStarting || engineReady) {
      if (engineReady && jb18PendingFen) jb18RequestAnalysis(jb18PendingFen);
      return;
    }
    const generation = ++engineGeneration;
    if (worker) worker.terminate();
    if (workerUrl) URL.revokeObjectURL(workerUrl);
    if (wasmBlobUrl) URL.revokeObjectURL(wasmBlobUrl);
    worker = null; workerUrl = wasmBlobUrl = '';
    engineReady = engineStarting = false;
    activeSearch = pendingSearch = null;
    lastFen = '';
    engineStarting = true;
    engineError = '';
    engineCached = false;
    setStatus('JB-18 · Loading Stockfish 19 backend…');
    try {
      const scriptAsset = await loadEngineAsset(ENGINE_SCRIPT, 'script');
      if (generation !== engineGeneration || engineMode !== 'jb18') return;
      const wasmAsset = await loadEngineAsset(ENGINE_WASM, 'WASM', (loaded, total) => {
        if (generation !== engineGeneration || engineMode !== 'jb18') return;
        const progress = Number.isFinite(total) && total > 0 ? `${Math.min(100, Math.floor(100 * loaded / total))}%` : `${(Math.max(0, loaded) / 1e6).toFixed(1)} MB`;
        setStatus(`JB-18 · Downloading backend WASM: ${progress}`);
      });
      if (generation !== engineGeneration || engineMode !== 'jb18') return;
      engineCached = scriptAsset.cached && wasmAsset.cached;
      setStatus('JB-18 · Starting Stockfish backend…');
      workerUrl = URL.createObjectURL(new Blob([scriptAsset.blob], { type: 'text/javascript' }));
      wasmBlobUrl = URL.createObjectURL(new Blob([wasmAsset.blob], { type: 'application/wasm' }));
      worker = new Worker(`${workerUrl}#${encodeURIComponent(wasmBlobUrl)}`);
      worker.onmessage = event => {
        if (generation !== engineGeneration || engineMode !== 'jb18') return;
        for (const line of String(event.data).split(/\r?\n/)) {
          if (line === 'info WillOutputEngineDownloadProgress') {
            const channel = new MessageChannel();
            channel.port1.onmessage = progress => {
              if (engineReady) { channel.port1.close(); return; }
              setStatus(`JB-18 · Loading backend WASM: ${Math.min(100, Math.round(100 * (progress.data?.percent || 0)))}%`);
              if ((progress.data?.percent || 0) >= 1) channel.port1.close();
            };
            worker.postMessage({ progressPort: channel.port2 }, [channel.port2]);
          } else if (line.trim() === 'uciok') {
            worker.postMessage('setoption name Hash value 32');
            worker.postMessage('setoption name MultiPV value 1');
            worker.postMessage('setoption name Skill Level value 20');
            worker.postMessage('setoption name UCI_LimitStrength value false');
            worker.postMessage('setoption name UCI_ShowWDL value true');
            worker.postMessage('isready');
          } else if (line.trim() === 'readyok') {
            engineStarting = false;
            engineReady = true;
            engineError = '';
            setStatus('JB-18 ready. Scanning board…');
            if (jb18PendingFen) jb18RequestAnalysis(jb18PendingFen);
            else scan();
          }
        }
      };
      worker.onerror = event => {
        if (generation !== engineGeneration) return;
        engineStarting = engineReady = false;
        engineError = `JB-18 backend failed: ${event.message || 'worker error'}`;
        setStatus(engineError);
        worker?.terminate(); worker = null;
        if (workerUrl) URL.revokeObjectURL(workerUrl);
        if (wasmBlobUrl) URL.revokeObjectURL(wasmBlobUrl);
        workerUrl = wasmBlobUrl = '';
      };
      worker.postMessage('setoption name CanOutputEngineDownloadProgress');
      worker.postMessage('uci');
    } catch (error) {
      if (generation !== engineGeneration) return;
      engineStarting = engineReady = false;
      engineError = `JB-18 backend failed: ${error.message}`;
      setStatus(engineError);
    }
  }

  const style = document.createElement('style');
  style.textContent = `
    #maia-web-panel{position:fixed;top:90px;right:16px;z-index:2147483646;
      width:min(320px,calc(100vw - 24px));box-sizing:border-box;background:#15212c;
      color:#f7f9fb;border:1px solid #496276;border-radius:12px;
      box-shadow:0 14px 36px #0009;font:13px/1.4 system-ui,-apple-system,sans-serif;
      display:flex;flex-direction:column;max-height:calc(100vh - 100px);overflow:hidden}
    #maia-web-panel *{box-sizing:border-box}
    #maia-web-head{padding:11px 13px;background:linear-gradient(115deg,#253d4e,#1c2c3c);
      border-bottom:2px solid #37b9aa;border-radius:11px 11px 0 0;letter-spacing:.02em;
      font-weight:700;cursor:grab;touch-action:none;user-select:none;display:flex;justify-content:space-between}
    #maia-web-panel .body{padding:10px 12px;overflow-y:auto;min-height:0}
    #maia-web-panel .review-card{margin:8px 0;padding:9px;border:1px solid #50657b;border-radius:8px;background:#213144}
    #maia-web-panel .review-card strong{font-size:12px;letter-spacing:.02em}
    #maia-web-panel .review-scores{display:flex;justify-content:space-between;gap:8px;margin-top:5px;font-variant-numeric:tabular-nums}
    #maia-web-review-details,#maia-web-review-current{font-size:11px;color:#c8d8e6;margin-top:4px}
    #maia-web-panel .review-legend{display:flex;flex-wrap:wrap;gap:4px;margin-top:7px}
    #maia-web-panel .review-chip{font-size:10px;padding:2px 5px;border-radius:4px;color:#0e1921;font-weight:700}
    #maia-web-panel .review-chip[aria-disabled="true"]{opacity:.45}
    #maia-web-board-review{position:fixed;z-index:2147483644;pointer-events:none;box-sizing:border-box;
      padding:6px 10px;border:1px solid #59708a;border-radius:7px;background:#17212de9;color:#f7f9fb;
      font:600 12px/1.3 system-ui,-apple-system,sans-serif;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;
      box-shadow:0 3px 12px #0006}
    #maia-web-panel .row{display:flex;align-items:center;gap:7px;margin-bottom:7px}
    #maia-web-panel [hidden]{display:none!important}
    #maia-web-panel select,#maia-web-panel input,#maia-web-panel button{
      color:#fff;background:#33485d;border:1px solid #708296;border-radius:5px;padding:4px 6px;font:inherit}
    #maia-web-panel button{cursor:pointer}
    #maia-web-panel button:hover{border-color:#79adbb;background:#3b5668}
    #maia-web-panel button:focus-visible,#maia-web-panel select:focus-visible,
    #maia-web-panel input:focus-visible{outline:2px solid #55d7c4;outline-offset:2px}
    #maia-web-depth,#maia-web-rating{width:auto;min-width:0;flex:1;accent-color:#24dc83}
    #maia-web-depth-label,#maia-web-rating-label{min-width:25px;text-align:right;font-variant-numeric:tabular-nums}
    #maia-web-panel input{width:100%;font:11px/1.4 ui-monospace,monospace}
    #maia-web-status{color:#c6d5e4;min-height:32px;margin:5px 0;white-space:pre-wrap}
    #maia-web-opening{color:#a9dbc2;font-size:12px;min-height:18px;margin:3px 0}
    #maia-web-moves{margin:6px 0 8px;padding-left:21px;font:14px/1.6 ui-monospace,monospace}
    #maia-web-fen{overflow-wrap:anywhere;color:#a9b9c9;font:10px/1.3 ui-monospace,monospace}
    #maia-web-value{margin:7px 0 9px}
    #maia-web-value-label{display:flex;justify-content:space-between;margin-bottom:3px;color:#dbe7f1;font-size:11px}
    #maia-web-value-bar{display:flex;height:12px;overflow:hidden;border:1px solid #708296;border-radius:5px;background:#33485d}
    #maia-web-value-bar span{height:100%;min-width:0}
    #maia-web-white{background:#f5f5ed} #maia-web-draw{background:#cfb951} #maia-web-black{background:#242b35}
    #maia-web-arrow{position:fixed;z-index:2147483645;pointer-events:none;overflow:visible}
    #maia-web-research{margin:8px 0 0;border-top:1px solid #50657b;padding-top:8px}
    #maia-web-research summary{cursor:pointer;font-weight:700}
    #maia-web-research textarea{width:100%;min-height:85px;margin:7px 0;color:#fff;background:#33485d;border:1px solid #708296;border-radius:5px;font:11px/1.4 ui-monospace,monospace}
    #maia-web-research .row input{flex:1;width:0;min-width:0}
    #maia-web-research .row select{max-width:95px}
    #maia-web-research-note{font-size:11px;color:#c6d5e4;white-space:pre-wrap}
    #maia-web-category-list{display:grid;gap:3px;font:12px/1.4 ui-monospace,monospace}
    #maia-web-category-list .category-row{display:flex;align-items:center;gap:7px;min-height:22px}
    #maia-web-category-list .category-name{min-width:77px;font-weight:700}
    #maia-web-category-list .category-result{color:#c6d5e4;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
    #maia-web-category-list .category-row[data-available="false"]{opacity:.7}
    #maia-web-arrow-note{font-size:11px;color:#aebfd0;margin:3px 0 8px}
    #maia-web-stockfish-cycle{font-size:12px;color:#b9d8f5;margin:3px 0 7px}
    @media(max-width:600px){#maia-web-panel{top:68px;right:8px}}
  `;
  document.documentElement.appendChild(style);

  const panel = document.createElement('div');
  panel.id = 'maia-web-panel';
  panel.innerHTML = `
    <div id="maia-web-head"><span>Stockfish 19</span><span>drag</span></div>
    <div class="body">
      <div class="row"><button id="maia-web-human" title="Switch between Maia 3 and Stockfish 19">Enable human moves: OFF</button></div>
      <div class="row" id="maia-web-stockfish-settings"><label for="maia-web-depth">Depth</label><input id="maia-web-depth" type="range" min="10" max="25" value="11"><span id="maia-web-depth-label">11</span></div>
      <div class="row" id="maia-web-stockfish-elo-row"><label for="maia-web-stockfish-elo">Target Elo</label><input id="maia-web-stockfish-elo" type="range" min="600" max="3190" step="10" value="3190"><span id="maia-web-stockfish-elo-label">3190</span></div>
      <div class="row" id="maia-web-stockfish-strength" title="Below 1320 uses an experimental Lichess 5+0 move-choice fit at fixed depth 6.">Native 1320–3190 · below 1320 Lichess 5+0 sample</div>
      <div id="maia-web-stockfish-cycle" hidden></div>
      <div class="row" id="maia-web-maia-settings" hidden><label for="maia-web-rating">Maia rating</label><input id="maia-web-rating" type="range" min="600" max="2600" step="100" value="2600"><span id="maia-web-rating-label">2600</span></div>
      <div class="row" id="maia-web-maia-note" hidden>Maia 79M · one prediction pass; no search depth</div>
      <div class="row" id="maia-web-auto-row"><button id="maia-web-autoplay">Auto-play: OFF</button>
        <select id="maia-web-auto-side" aria-label="Your side for arrows and auto-play"><option value="bottom">Bottom side</option><option value="w">White</option><option value="b">Black</option></select></div>
      <div class="row" id="maia-web-next-row" hidden><button id="maia-web-next">Auto next bot game: OFF</button></div>
      <div class="row"><button id="maia-web-flip" title="Reverse arrow orientation">Flip</button></div>
      <div id="maia-web-status">Finding board…</div>
      <div id="maia-web-opening">Opening: —</div>
      <div id="maia-web-review-card" class="review-card" hidden><strong>Move review</strong>
        <div id="maia-web-review-scores" class="review-scores"></div>
        <div id="maia-web-review-details"></div>
        <div id="maia-web-review-current"></div><div id="maia-web-category-lines"></div>
        <div id="maia-web-review-legend" class="review-legend"></div></div>
      <ol id="maia-web-moves"></ol>
      <div id="maia-web-category-list"></div>
      <div id="maia-web-arrow-note" hidden></div>
      <div id="maia-web-value"><div id="maia-web-value-label"><span>White win —</span><span>Draw —</span><span>Black win —</span></div>
        <div id="maia-web-value-bar" role="img" aria-label="Estimated win probabilities"><span id="maia-web-white"></span><span id="maia-web-draw"></span><span id="maia-web-black"></span></div></div>
      <div class="row"><button id="maia-web-retry">Retry engine</button>
        <button id="maia-web-rescan">Rescan board</button></div>
      <div class="row"><button id="maia-web-streamer">Streamer Mode: OFF</button></div>
      <div class="row"><input id="maia-web-paste" placeholder="Paste full FEN if joining midgame" aria-label="Full FEN"></div>
      <div class="row"><button id="maia-web-use-fen">Use FEN</button></div>
      <div id="maia-web-fen"></div>
      <details id="maia-web-research"><summary>Post-game move research</summary>
        <textarea id="maia-web-pgn" placeholder="Paste a completed game's PGN"></textarea>
        <div class="row"><select id="maia-web-research-side" aria-label="Side to analyze"><option value="both">Both sides</option><option value="w">White moves</option><option value="b">Black moves</option></select>
          <input id="maia-web-s" type="number" min="0" step="any" placeholder="Fitted s" aria-label="Fitted sensitivity s">
          <input id="maia-web-c" type="number" min="0" step="any" placeholder="Fitted c" aria-label="Fitted consistency c"></div>
        <div class="row"><button id="maia-web-research-run">Analyze PGN</button><button id="maia-web-research-cancel" disabled>Cancel</button></div>
        <div class="row"><button id="maia-web-research-download" disabled>Download JSON</button></div>
        <div id="maia-web-research-note">Fixed depth 18; every legal move. Review accuracy is calculated from evaluation loss. Fitted s,c are required for move probabilities.</div>
      </details>
    </div>`;
  document.documentElement.appendChild(panel);
  const statusEl = panel.querySelector('#maia-web-status');
  const depthEl = panel.querySelector('#maia-web-depth');
  const depthLabelEl = panel.querySelector('#maia-web-depth-label');
  const stockfishEloEl = panel.querySelector('#maia-web-stockfish-elo');
  const stockfishEloLabelEl = panel.querySelector('#maia-web-stockfish-elo-label');
  const stockfishCycleEl = panel.querySelector('#maia-web-stockfish-cycle');
  const humanButton = panel.querySelector('#maia-web-human');
  const ratingEl = panel.querySelector('#maia-web-rating');
  const ratingLabelEl = panel.querySelector('#maia-web-rating-label');
  const autoButton = panel.querySelector('#maia-web-autoplay');
  const nextButton = panel.querySelector('#maia-web-next');
  const autoSideEl = panel.querySelector('#maia-web-auto-side');
  const openingEl = panel.querySelector('#maia-web-opening');
  const movesEl = panel.querySelector('#maia-web-moves');
  const categoryListEl = panel.querySelector('#maia-web-category-list');
  const arrowNoteEl = panel.querySelector('#maia-web-arrow-note');
  const fenEl = panel.querySelector('#maia-web-fen');
  const researchNoteEl = panel.querySelector('#maia-web-research-note');
  const reviewCard = panel.querySelector('#maia-web-review-card');
  const reviewScores = panel.querySelector('#maia-web-review-scores');
  const reviewDetails = panel.querySelector('#maia-web-review-details');
  const reviewCurrent = panel.querySelector('#maia-web-review-current');
  const categoryLinesEl = panel.querySelector('#maia-web-category-lines');
  const reviewLegend = panel.querySelector('#maia-web-review-legend');
  const valueLabels = panel.querySelectorAll('#maia-web-value-label span');
  const valueSegments = ['#maia-web-white', '#maia-web-draw', '#maia-web-black'].map(selector => panel.querySelector(selector));

  const arrow = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  arrow.id = 'maia-web-arrow';
  arrow.setAttribute('viewBox', '0 0 100 100');
  document.documentElement.appendChild(arrow);
  arrow.style.display = 'none';
  const boardReview = document.createElement('div');
  boardReview.id = 'maia-web-board-review';
  boardReview.hidden = true;
  document.documentElement.appendChild(boardReview);
  const svgNS = 'http://www.w3.org/2000/svg';

  function setStatus(message) {
    const displayed = studyReviewPage() ? String(message).replace(/Stockfish 19|Stockfish/g, 'Precision search')
      .replace(/Maia 79M|Maia/g, 'Human model') : message;
    if (statusEl.textContent !== displayed) {
      statusEl.textContent = displayed;
      publishStreamState();
    }
  }
  function clearPrediction() {
    inferenceId++;
    clearTimeout(autoPlayTimer);
    autoPlayToken++;
    clearTimeout(nextBotTimer);
    nextBotTimer = 0;
    if (activeSearch && worker) {
      activeSearch.stale = true;
      worker.postMessage('stop');
    }
    pendingSearch = null;
    lastFen = '';
    movesEl.replaceChildren();
    categoryListEl.replaceChildren();
    categoryListSignature = '';
    arrowNoteEl.hidden = true;
    shownMoves = [];
    stockfishAutoPlan = null;
    stockfishCycleEl.textContent = '';
    shownValue = null;
    valueLabels.forEach((label, index) => { label.textContent = `${['White win', 'Draw', 'Black win'][index]} —`; });
    valueSegments.forEach(segment => { segment.style.width = '0%'; });
    panel.querySelector('#maia-web-value-bar').setAttribute('aria-label', 'Win probabilities unavailable');
    arrow.replaceChildren();
    arrow.style.display = 'none';
    publishStreamState();
  }
  function keepArrowAligned() {
    alignBoardReview();
    if (streamerMode || !board || arrow.style.display === 'none') return;
    const r = board.getBoundingClientRect();
    arrow.style.left = `${r.left}px`;
    arrow.style.top = `${r.top}px`;
    arrow.style.width = `${r.width}px`;
    arrow.style.height = `${r.height}px`;
  }
  function isBlackView() {
    if (!board) return false;
    return boardViewBlack() !== flipOverride;
  }
  function boardViewBlack() {
    return Boolean(board?.closest('.flipped, .orientation-black, [data-orientation="black"]'));
  }
  function squarePoint(square, black = isBlackView()) {
    const file = square.charCodeAt(0) - 97;
    const rank = Number(square[1]) - 1;
    return {x: (black ? 7 - file : file) * 12.5 + 6.25,
            y: (black ? rank : 7 - rank) * 12.5 + 6.25};
  }
  function makeReviewBadge(doc, move) {
    const badge = doc.createElementNS(svgNS, 'svg');
    badge.setAttribute('viewBox', '0 0 32 32');
    badge.setAttribute('aria-label', move.category || `Suggestion ${move.rank || ''}`.trim());
    const circle = doc.createElementNS(svgNS, 'circle');
    for (const [name, value] of Object.entries({cx: 16, cy: 16, r: 15,
      fill: move.color || REVIEW_PALETTE[move.category]?.color || '#789'}))
      circle.setAttribute(name, value);
    circle.setAttribute('stroke', '#ffffff55');
    circle.setAttribute('stroke-width', '1');
    badge.appendChild(circle);
    if (move.category === 'Book' || move.category === 'Excellent') {
      const path = doc.createElementNS(svgNS, 'path');
      path.setAttribute('d', move.category === 'Book'
        ? 'M5 9c4-1.5 7-.7 11 1.5C20 8.3 23 7.5 27 9v15c-4-1.5-7-.8-11 1.5C12 23.2 9 22.5 5 24z M16 10.5v15'
        : 'M10 14h3l3-6c.5-1.4 2.5-1 2.5.6V14h5c1.6 0 2.5 1.2 2.1 2.7l-2.3 8c-.2.8-1 1.3-1.9 1.3H10z M5 14h4v12H5z');
      path.setAttribute('fill', move.category === 'Book' ? 'none' : '#fff');
      path.setAttribute('stroke', '#fff');
      path.setAttribute('stroke-width', move.category === 'Book' ? '2' : '1');
      path.setAttribute('stroke-linejoin', 'round');
      badge.appendChild(path);
    } else {
      const text = doc.createElementNS(svgNS, 'text');
      const symbol = move.icon || REVIEW_PALETTE[move.category]?.icon || String(move.rank || '');
      for (const [name, value] of Object.entries({x: 16, y: 22, 'text-anchor': 'middle',
        'font-size': symbol.length > 1 ? 16 : 21, 'font-weight': 800,
        'font-family': 'system-ui,sans-serif', fill: '#fff'})) text.setAttribute(name, value);
      text.textContent = symbol;
      badge.appendChild(text);
    }
    return badge;
  }
  function paintMoveArrow(svg, doc, move, blackView) {
    const a = squarePoint(move.uci.slice(0, 2), blackView);
    const b = squarePoint(move.uci.slice(2, 4), blackView);
    const dx = b.x - a.x, dy = b.y - a.y;
    const length = Math.hypot(dx, dy);
    if (!length) return false;
    const ux = dx / length, uy = dy / length;
    const endX = b.x - ux * 3.2, endY = b.y - uy * 3.2;
    const line = doc.createElementNS(svgNS, 'line');
    const color = move.color || '#00008A';
    const opacity = move.opacity ?? 1;
    for (const [name, value] of Object.entries({x1: a.x, y1: a.y, x2: endX, y2: endY,
      stroke: color, 'stroke-opacity': opacity, 'stroke-width': move.rank === 1 ? 2.1 : 1.7,
      'stroke-linecap': 'round'})) line.setAttribute(name, value);
    svg.appendChild(line);
    const tip = doc.createElementNS(svgNS, 'polygon');
    const wingX = -uy * 2.1, wingY = ux * 2.1;
    tip.setAttribute('points', `${b.x},${b.y} ${b.x - ux * 4.3 + wingX},${b.y - uy * 4.3 + wingY} ${b.x - ux * 4.3 - wingX},${b.y - uy * 4.3 - wingY}`);
    tip.setAttribute('fill', color);
    tip.setAttribute('fill-opacity', opacity);
    svg.appendChild(tip);
    if (move.icon || move.rank) {
      const badge = makeReviewBadge(doc, move);
      for (const [name, value] of Object.entries({x: b.x + 1.1, y: b.y - 5.7,
        width: 3.4, height: 3.4, opacity})) badge.setAttribute(name, value);
      svg.appendChild(badge);
    }
    const label = doc.createElementNS(svgNS, 'text');
    label.setAttribute('x', b.x);
    label.setAttribute('y', b.y + 4.6);
    label.setAttribute('text-anchor', 'middle');
    label.setAttribute('font-size', '3.1');
    label.setAttribute('font-weight', '700');
    label.setAttribute('font-family', 'system-ui,sans-serif');
    label.setAttribute('fill', '#fff');
    if (move.label) {
      const background = doc.createElementNS(svgNS, 'rect');
      for (const [name, value] of Object.entries({x: b.x - 5.5, y: b.y + 1.4,
        width: 11, height: 4.3, rx: 1, fill: '#10251b', opacity: 0.9 * opacity}))
        background.setAttribute(name, value);
      svg.appendChild(background);
    }
    label.textContent = move.label || '';
    label.setAttribute('opacity', opacity);
    svg.appendChild(label);
    return true;
  }
  function visibleColor(color) {
    return Boolean(color && color !== 'transparent' &&
      !/^rgba\([^)]*,\s*0(?:\.0+)?\s*\)$/.test(color));
  }
  function captureBoardSkin() {
    if (!board) return boardSkin;
    if (board === skinBoard && Date.now() - skinCheckedAt < 1500) return boardSkin;
    skinBoard = board;
    skinCheckedAt = Date.now();
    const skin = {light: boardSkin.light, dark: boardSkin.dark, pieces: {}};
    for (const el of board.querySelectorAll('.piece')) {
      const code = [...el.classList].find(name => /^[wb][prnbqk]$/.test(name));
      if (!code || skin.pieces[code]) continue;
      let visual = null;
      for (const source of [el, el.firstElementChild].filter(Boolean)) {
        for (const pseudo of [null, '::before', '::after']) {
          let style;
          try { style = getComputedStyle(source, pseudo); }
          catch { continue; }
          const image = style.backgroundImage && style.backgroundImage !== 'none' ? style.backgroundImage : '';
          const maskValue = style.maskImage || style.webkitMaskImage;
          const mask = maskValue && maskValue !== 'none' ? maskValue : '';
          if (!image && !mask) continue;
          visual = {
            backgroundImage: image, backgroundSize: style.backgroundSize,
            backgroundPosition: style.backgroundPosition, backgroundRepeat: style.backgroundRepeat,
            maskImage: mask, maskSize: style.maskSize || style.webkitMaskSize,
            maskPosition: style.maskPosition || style.webkitMaskPosition,
            maskRepeat: style.maskRepeat || style.webkitMaskRepeat,
            backgroundColor: style.backgroundColor,
            color: style.color, filter: style.filter,
            sourceSize: source.getBoundingClientRect().width || el.getBoundingClientRect().width || board.getBoundingClientRect().width / 8
          };
          break;
        }
        if (visual) break;
      }
      if (!visual) {
        const image = el.querySelector('img');
        if (image?.currentSrc || image?.src) visual = {
          backgroundImage: `url("${image.currentSrc || image.src}")`, backgroundSize: '100% 100%',
          backgroundPosition: 'center', backgroundRepeat: 'no-repeat', maskImage: '',
          filter: 'none', sourceSize: el.getBoundingClientRect().width || board.getBoundingClientRect().width / 8
        };
      }
      if (visual) skin.pieces[code] = visual;
    }
    const squareColors = {light: new Map(), dark: new Map()};
    for (const el of board.querySelectorAll('.square, .light, .dark, [class*="square-"]')) {
      if (el.classList.contains('piece') || el.closest('.piece')) continue;
      let kind = el.classList.contains('light') ? 'light' : el.classList.contains('dark') ? 'dark' : null;
      if (!kind) {
        const square = [...el.classList].map(name => /^square-([1-8])([1-8])$/.exec(name)).find(Boolean);
        if (square) kind = (Number(square[1]) + Number(square[2])) % 2 ? 'light' : 'dark';
      }
      if (!kind) continue;
      const color = getComputedStyle(el).backgroundColor;
      if (visibleColor(color)) squareColors[kind].set(color, (squareColors[kind].get(color) || 0) + 1);
    }
    for (const kind of ['light', 'dark']) {
      const colors = [...squareColors[kind]];
      if (colors.length) skin[kind] = colors.sort((a, b) => b[1] - a[1])[0][0];
    }
    const boardStyle = getComputedStyle(board);
    for (const el of (squareColors.light.size && squareColors.dark.size ? [] :
      [board, board.querySelector('wc-chess-board, chess-board')].filter(Boolean))) {
      for (const pseudo of [null, '::before']) {
        let style;
        try { style = getComputedStyle(el, pseudo); }
        catch { continue; }
        if (!style.backgroundImage || style.backgroundImage === 'none') continue;
        skin.boardBackgroundImage = style.backgroundImage;
        skin.boardBackgroundSize = style.backgroundSize;
        skin.boardBackgroundPosition = style.backgroundPosition;
        skin.sourceBoardSize = el.getBoundingClientRect().width;
        break;
      }
      if (skin.boardBackgroundImage) break;
    }
    const variables = {
      light: ['--light-square-color', '--board-color-light', '--board-light', '--light-square', '--color-board-light'],
      dark: ['--dark-square-color', '--board-color-dark', '--board-dark', '--dark-square', '--color-board-dark']
    };
    for (const kind of ['light', 'dark']) {
      for (const name of variables[kind]) {
        const color = boardStyle.getPropertyValue(name).trim();
        if (visibleColor(color) && CSS.supports('color', color)) { skin[kind] = color; break; }
      }
    }
    boardSkin = skin;
    return skin;
  }
  function scaleCssPixels(value, factor) {
    return String(value || '').replace(/(-?\d+(?:\.\d+)?)px/g,
      (_, size) => `${(Number(size) * factor).toFixed(2)}px`);
  }
  function renderMiniBoard(doc, fen, blackView, moves, skin, recentMove = null) {
    const pieces = new Map();
    const ranks = fen?.split(' ')[0]?.split('/') || [];
    if (ranks.length === 8) {
      ranks.forEach((rank, row) => {
        let file = 0;
        for (const symbol of rank) {
          if (/^[1-8]$/.test(symbol)) file += Number(symbol);
          else pieces.set(`${file++}${8 - row}`, symbol);
        }
      });
    }
    const glyph = {K: '♔', Q: '♕', R: '♖', B: '♗', N: '♘', P: '♙',
      k: '♚', q: '♛', r: '♜', b: '♝', n: '♞', p: '♟'};
    const miniBoard = doc.getElementById('mini-board');
    miniBoard.style.backgroundImage = skin?.boardBackgroundImage || '';
    miniBoard.style.backgroundSize = skin?.boardBackgroundImage ?
      (skin.boardBackgroundSize === 'auto' || skin.boardBackgroundSize === 'auto auto' ?
        '100% 100%' : scaleCssPixels(skin.boardBackgroundSize, 240 / (skin.sourceBoardSize || 240))) : '';
    miniBoard.style.backgroundPosition = skin?.boardBackgroundImage ?
      scaleCssPixels(skin.boardBackgroundPosition, 240 / (skin.sourceBoardSize || 240)) : '';
    doc.querySelectorAll('#mini-board .square').forEach((cell, index) => {
      const row = Math.floor(index / 8), col = index % 8;
      const file = blackView ? 7 - col : col;
      const rank = blackView ? row + 1 : 8 - row;
      const piece = pieces.get(`${file}${rank}`);
      const symbol = cell.firstElementChild;
      cell.style.backgroundColor = skin?.boardBackgroundImage ? 'transparent' :
        (row + col) % 2 ? skin?.dark || '#769656' : skin?.light || '#eeeed2';
      symbol.removeAttribute('style');
      const code = piece ? `${piece === piece.toUpperCase() ? 'w' : 'b'}${piece.toLowerCase()}` : '';
      const visual = skin?.pieces?.[code];
      if (visual) {
        const scale = 30 / (visual.sourceSize || 30);
        symbol.textContent = '';
        symbol.className = '';
        symbol.style.width = '100%';
        symbol.style.height = '100%';
        symbol.style.backgroundImage = visual.backgroundImage;
        symbol.style.backgroundSize = scaleCssPixels(visual.backgroundSize, scale);
        symbol.style.backgroundPosition = scaleCssPixels(visual.backgroundPosition, scale);
        symbol.style.backgroundRepeat = visual.backgroundRepeat;
        symbol.style.maskImage = visual.maskImage;
        symbol.style.webkitMaskImage = visual.maskImage;
        symbol.style.maskSize = scaleCssPixels(visual.maskSize, scale);
        symbol.style.webkitMaskSize = scaleCssPixels(visual.maskSize, scale);
        symbol.style.maskPosition = scaleCssPixels(visual.maskPosition, scale);
        symbol.style.webkitMaskPosition = scaleCssPixels(visual.maskPosition, scale);
        symbol.style.maskRepeat = visual.maskRepeat;
        symbol.style.webkitMaskRepeat = visual.maskRepeat;
        symbol.style.backgroundColor = visual.maskImage ? (visibleColor(visual.backgroundColor) ? visual.backgroundColor : visual.color) : '';
        symbol.style.filter = visual.filter;
      } else {
        symbol.textContent = glyph[piece] || '';
        symbol.className = piece ? (piece === piece.toUpperCase() ? 'white-piece' : 'black-piece') : '';
      }
    });
    const miniArrow = doc.getElementById('mini-arrow');
    miniArrow.replaceChildren();
    if (ranks.length === 8 && Array.isArray(moves))
      for (const move of [...moves].slice(0, 10).reverse()) paintMoveArrow(miniArrow, doc, move, blackView);
    if (ranks.length === 8 && recentMove && !moves?.some(move => move.uci === recentMove.uci))
      paintMoveArrow(miniArrow, doc, recentMove, blackView);
  }
  function engineScoreLabel(evaluation) {
    if (Number.isFinite(evaluation?.cp))
      return `${evaluation.cp >= 0 ? '+' : ''}${evaluation.cp} cp`;
    if (Number.isFinite(evaluation?.mate))
      return `M${evaluation.mate >= 0 ? '+' : ''}${evaluation.mate}`;
    return '';
  }
  function displayArrowMoves(moves = shownMoves) {
    const categories = categoryArrowsForBoard();
    const plan = engineMode === 'stockfish' && stockfishElo < STOCKFISH_NATIVE_MIN_ELO &&
      stockfishAutoPlan?.fen === game?.fen() && stockfishAutoPlan.category
      ? stockfishAutoPlan : null;
    const selected = plan ? {uci: plan.uci, label: engineScoreLabel({cp: plan.cp}),
      metric: 'Lichess sample choice', category: plan.category,
      color: REVIEW_PALETTE[plan.category].color,
      icon: REVIEW_PALETTE[plan.category].icon, opacity: 1} : null;
    const maiaGrades = engineMode === 'maia'
      ? new Map((maiaValueCache.get(maiaValueKey(game?.fen() || ''))?.moves || [])
        .map(move => [move.uci, move])) : null;
    const suggestions = moves.map(move => {
      const grade = maiaGrades?.get(move.uci);
      if (!grade) return move;
      const visual = REVIEW_PALETTE[grade.category];
      return {...move, color: visual.color, icon: visual.icon, category: grade.category, opacity: 1,
        label: `M ${(100 * grade.expected).toFixed(1)}%`, metric: 'Maia expected score'};
    });
    const display = [];
    for (const move of [...(selected ? [selected] : []), ...categories, ...suggestions]) {
      if (display.length >= MAX_BOARD_ARROWS) break;
      if (!display.some(existing => existing.uci === move.uci)) display.push(move);
    }
    const reviewed = reviewMoveForBoard();
    if (reviewed) {
      const same = display.findIndex(move => move.uci === reviewed.uci);
      if (same >= 0) display[same] = reviewed;
      else if (display.length < MAX_BOARD_ARROWS) display.push(reviewed);
      else display[display.length - 1] = reviewed;
    }
    return display;
  }
  function renderCategoryList(categories = categoryArrowsForBoard()) {
    const maiaResult = engineMode === 'maia'
      ? maiaValueCache.get(maiaValueKey(game?.fen() || '')) : null;
    const signature = JSON.stringify([game?.fen(), engineMode, engineReady,
      maiaResult?.moves.length, maiaResult?.complete,
      categories.map(move => [move.category, move.uci, move.label])]);
    if (signature === categoryListSignature) return;
    categoryListSignature = signature;
    categoryListEl.replaceChildren();
    const matches = new Map(categories.map(move => [move.category, move]));
    for (const category of CATEGORY_ORDER) {
      const visual = REVIEW_PALETTE[category];
      const match = matches.get(category);
      const row = document.createElement('div');
      row.className = 'category-row';
      row.dataset.available = match ? 'true' : 'false';
      row.title = engineMode === 'maia' && maiaValueCache.has(maiaValueKey(game?.fen() || ''))
        ? MAIA_REVIEW_RULES[category] : REVIEW_RULES[category];
      const badge = makeReviewBadge(document, {category, ...visual});
      badge.setAttribute('width', '20');
      badge.setAttribute('height', '20');
      badge.setAttribute('aria-hidden', 'true');
      const name = document.createElement('span');
      name.className = 'category-name';
      name.style.color = visual.color;
      name.textContent = category;
      const result = document.createElement('span');
      result.className = 'category-result';
      result.textContent = match ? `${match.uci} · ${match.label}` :
        !game ? 'Waiting for board' :
        category === 'Brilliant' ? 'Sacrifice analysis unavailable' :
        category === 'Book' ? engineMode === 'maia' ? 'Opening book unavailable' :
          'No curated book move here' :
        maiaResult && !maiaResult.complete ? 'Checking remaining moves…' :
        category === 'Blunder' && maiaResult?.complete && maiaResult.moves.length
          ? `Max loss ${(100 * (maiaResult.moves[0].expected -
            maiaResult.moves[maiaResult.moves.length - 1].expected)).toFixed(1)} pp (≤20 pp)` :
        categories.length ? 'No qualifying move' :
        engineMode === 'maia' ? 'Evaluating legal moves…' :
        engineReady ? 'Evaluating legal moves…' : 'Waiting for engine';
      row.append(badge, name, result);
      categoryListEl.appendChild(row);
    }
  }
  function drawArrows(moves = shownMoves) {
    if (streamerMode) {
      arrow.replaceChildren();
      arrow.style.display = 'none';
      return;
    }
    arrow.replaceChildren();
    if (!game || game.turn() !== autoSide()) {
      arrow.style.display = 'none';
      movesEl.hidden = true;
      categoryListEl.hidden = true;
      arrowNoteEl.hidden = !multiArrowPage();
      arrowNoteEl.textContent = 'Waiting for your turn.';
      return;
    }
    movesEl.hidden = false;
    categoryListEl.hidden = false;
    const displayMoves = displayArrowMoves(moves);
    const maiaResult = engineMode === 'maia'
      ? maiaValueCache.get(maiaValueKey(game?.fen() || '')) : null;
    const strongest = moves[0]?.uci ? {...moves[0], color: STRONGEST_COLOR,
      icon: null, category: null, rank: 1, opacity: 1,
      label: engineMode === 'maia' ? `p ${moves[0].label}` : moves[0].label} : null;
    const paintMoves = displayMoves.filter(move => move.category && REVIEW_PALETTE[move.category] &&
      move.uci !== strongest?.uci);
    renderCategoryList();
    arrowNoteEl.hidden = !multiArrowPage();
    arrowNoteEl.textContent = paintMoves.some(move => move.category)
      ? engineMode === 'maia' && maiaResult
        ? maiaResult.complete
          ? 'Blue: strongest Maia policy move (p = move probability). M = Maia expected outcome.'
          : 'Blue: strongest Maia policy move (p = probability). M colors are provisional.'
        : 'Blue: strongest search move. cp = side-to-move score at the displayed search depth.'
      : engineMode === 'jb18'
        ? 'Blue: JB-18 selected move. cp = engine score with personality + master book.'
        : engineMode === 'maia'
        ? 'Blue: strongest Maia policy move (p = probability); checking value categories.'
        : 'Blue: strongest search move. cp = side-to-move score; checking other moves.';
    if (engineMode === 'stockfish' && stockfishElo < STOCKFISH_NATIVE_MIN_ELO &&
        stockfishAutoPlan?.fen === game.fen() && stockfishAutoPlan.category)
      arrowNoteEl.textContent = 'Blue: strongest search move. Colored choice: Lichess 5+0 sample; label is Stockfish score in cp.';
    if (!paintMoves.length && !strongest) {
      arrow.style.display = 'none';
      return;
    }
    let drawn = false;
    if (board) for (const move of [...paintMoves].reverse())
      drawn = paintMoveArrow(arrow, document, move, isBlackView()) || drawn;
    if (board && strongest)
      drawn = paintMoveArrow(arrow, document, strongest, isBlackView()) || drawn;
    if (!drawn) { arrow.style.display = 'none'; return; }
    arrow.style.display = 'block';
    keepArrowAligned();
  }
  function autoPlayablePage() {
    return /^\/(?:play|game|analysis)(?:\/|$)/.test(location.pathname);
  }
  function botGamePage() {
    return /^\/play\/computer(?:\/|$)/.test(location.pathname);
  }
  function botThinkingDelay() {
    if (!botGamePage()) return 0;
    if (engineMode === 'jb18') return Math.round(800 + Math.random() * 600);
    const choices = Math.min(40, game?.moves().length || 20);
    const displayedProbability = engineMode === 'maia' ? parseFloat(shownMoves[0]?.label) : NaN;
    const probability = Number.isFinite(displayedProbability)
      ? Math.max(0, Math.min(1, displayedProbability / 100)) : 0.5;
    const median = 1800 + choices * 35 + (1 - probability) * 1000;
    const u = Math.max(Number.EPSILON, Math.random());
    const z = Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * Math.random());
    return Math.round(Math.max(1800, Math.min(7500, 700 + median * Math.exp(0.3 * z))));
  }
  function autoSide() {
    return autoSideEl.value === 'bottom' ? (boardViewBlack() ? 'b' : 'w') : autoSideEl.value;
  }
  function boardTarget(square) {
    if (!board?.isConnected) return false;
    const point = squarePoint(square, boardViewBlack());
    const rect = board.getBoundingClientRect();
    const x = rect.left + rect.width * point.x / 100;
    const y = rect.top + rect.height * point.y / 100;
    const target = document.elementFromPoint(x, y);
    return target && board.contains(target) ? {target, x, y} : null;
  }
  function boardEvent(position, type, pressed) {
    const options = {bubbles: true, cancelable: true, composed: true,
      clientX: position.x, clientY: position.y, button: 0, buttons: pressed ? 1 : 0};
    if (typeof PointerEvent === 'function')
      position.target.dispatchEvent(new PointerEvent(`pointer${type}`, {...options,
        pointerId: 1, pointerType: 'mouse', isPrimary: true}));
    position.target.dispatchEvent(new MouseEvent(`mouse${type}`, options));
  }
  function clickBoardSquare(square) {
    const position = boardTarget(square);
    if (!position) return false;
    boardEvent(position, 'down', true);
    boardEvent(position, 'up', false);
    position.target.dispatchEvent(new MouseEvent('click', {bubbles: true, cancelable: true,
      composed: true, clientX: position.x, clientY: position.y, button: 0}));
    return true;
  }
  function dragBoardMove(uci) {
    const from = boardTarget(uci.slice(0, 2));
    const to = boardTarget(uci.slice(2, 4));
    if (!from || !to) return false;
    boardEvent(from, 'down', true);
    boardEvent(to, 'move', true);
    boardEvent(to, 'up', false);
    return true;
  }
  function choosePromotion(uci) {
    if (uci.length !== 5) return;
    const code = `${autoSide()}${uci[4]}`;
    for (const element of document.querySelectorAll('.promotion-piece, .promotion-window .piece, .promotion-choices .piece')) {
      if (!element.classList.contains(code) || !element.getClientRects().length) continue;
      element.click();
      return;
    }
  }
  function currentAutoMove() {
    if (engineMode === 'jb18')
      return stockfishAutoPlan?.fen === game?.fen() ? stockfishAutoPlan.uci : null;
    return engineMode === 'stockfish'
      ? stockfishAutoPlan?.fen === game?.fen() ? stockfishAutoPlan.uci : null
      : shownMoves[0]?.uci;
  }
  function maybeAutoPlay(fen, uci) {
    if (!autoPlay || !autoPlayablePage() || researchJob || game?.game_over?.() ||
        activeSearch || pendingSearch || !board ||
        game?.turn() !== autoSide() || autoPlayedFen === fen || currentAutoMove() !== uci ||
        !game.moves({verbose: true}).some(move =>
          `${move.from}${move.to}${move.promotion || ''}` === uci)) return;
    autoPlayedFen = fen; // One attempt per position, even if the site ignores synthetic events.
    const delay = botThinkingDelay();
    const token = ++autoPlayToken;
    if (delay) setStatus(`Move ready · bot pace ${(delay / 1000).toFixed(1)}s`);
    clearTimeout(autoPlayTimer);
    autoPlayTimer = setTimeout(() => {
      autoPlayTimer = 0;
      if (token !== autoPlayToken || !autoPlay || !autoPlayablePage() ||
          researchJob || game?.game_over?.() || game?.fen() !== fen ||
          currentAutoMove() !== uci || !board?.isConnected) return;
      const moved = clickBoardSquare(uci.slice(0, 2)) && clickBoardSquare(uci.slice(2, 4));
      if (!moved) { setStatus('Auto-play could not reach the board. Move manually.'); return; }
      if (uci.length === 5) setTimeout(() => choosePromotion(uci), 50);
      setTimeout(() => {
        if (autoPlay && autoPlayablePage() && game?.fen() === fen &&
            piecesFrom(board) === fen.split(' ')[0]) {
          dragBoardMove(uci);
          if (uci.length === 5) setTimeout(() => choosePromotion(uci), 50);
        }
      }, 450);
      setTimeout(() => {
        scan();
        if (autoPlay && game?.fen() === fen)
          setStatus('Chess.com did not accept the automatic move. Move manually.');
      }, 1200);
    }, delay);
  }
  function visibleBotResult() {
    const selectors = '[data-cy*="game-over"], [data-testid*="game-over"], [class*="game-over"], [class*="gameOver"]';
    return Array.from(document.querySelectorAll(selectors)).some(el => el.getClientRects().length &&
      getComputedStyle(el).visibility !== 'hidden');
  }
  function nextBotGameButton() {
    const label = /^(?:(?:new|next)(?:\s+(?:bot\s+)?game)?(?:\s+\d+\s*(?:s|sec|secs|seconds?|min|mins|minutes?))?|play again|rematch)$/i;
    for (const el of document.querySelectorAll('button, [role="button"], a, [data-cy*="new-game"], [class*="new-game"], [class*="newGame"]')) {
      if (el.closest('#maia-web-panel') || el.disabled || el.getAttribute('aria-disabled') === 'true' ||
          !el.getClientRects().length || getComputedStyle(el).visibility === 'hidden') continue;
      const text = (el.textContent || el.getAttribute('aria-label') || '').replace(/\s+/g, ' ').trim();
      if (label.test(text)) return el;
    }
    return null;
  }
  function maybeStartNextBotGame() {
    if (!autoPlay || !autoNextBot || !botGamePage()) {
      clearTimeout(nextBotTimer);
      nextBotTimer = 0;
      return;
    }
    const finished = Boolean(game?.game_over?.() || visibleBotResult());
    if (!finished) {
      clearTimeout(nextBotTimer);
      nextBotTimer = 0;
      nextBotAttempted = false;
      return;
    }
    if (nextBotAttempted || nextBotTimer) return;
    const button = nextBotGameButton();
    if (!button) return;
    nextBotTimer = setTimeout(() => {
      nextBotTimer = 0;
      if (!autoPlay || !autoNextBot || !botGamePage() || !button.isConnected ||
          !(game?.game_over?.() || visibleBotResult()) || nextBotGameButton() !== button) return;
      nextBotAttempted = true;
      setStatus('Starting next bot game…');
      button.click();
    }, 800);
  }

  // Square coordinates use file X and rank Y, independent of rotation.
  function piecesFrom(boardElement) {
    const pieces = new Map();
    for (const el of boardElement.querySelectorAll('.piece')) {
      const classes = Array.from(el.classList);
      const piece = classes.find(c => /^[wb][prnbqk]$/.test(c));
      const classSquare = classes.map(c => /^square-([1-8])([1-8])$/.exec(c)).find(Boolean);
      const dataSquare = el.getAttribute('data-square');
      const square = /^[1-8]{2}$/.test(dataSquare || '') ? dataSquare :
        classSquare ? `${classSquare[1]}${classSquare[2]}` : null;
      if (!piece || !square) continue;
      if (pieces.has(square)) continue; // Ignore animation duplicates at the same square.
      if ((piece === 'wk' || piece === 'bk') && [...pieces.values()].includes(piece)) continue;
      if (pieces.size >= 32) continue; // A moving piece may briefly exist at two squares.
      pieces.set(square, piece);
    }
    if (!pieces.size) return null;
    if ([...pieces.values()].filter(p => p === 'wk').length !== 1 ||
        [...pieces.values()].filter(p => p === 'bk').length !== 1) return null;
    let placement = '';
    for (let rank = 8; rank >= 1; rank--) {
      let empty = 0;
      for (let file = 1; file <= 8; file++) {
        const p = pieces.get(`${file}${rank}`);
        if (!p) { empty++; continue; }
        if (empty) { placement += empty; empty = 0; }
        placement += p[0] === 'w' ? p[1].toUpperCase() : p[1];
      }
      if (empty) placement += empty;
      if (rank > 1) placement += '/';
    }
    return placement;
  }
  function findBoard() {
    let best = null, bestScore = 0;
    for (const el of document.querySelectorAll('wc-chess-board, chess-board, #board-single, #board-analysis, #game-board, #board, .board, .chess-board, .board-layout-chessboard, [data-cy="board"], [data-test-element="board"], [class*="chessboard"]')) {
      const r = el.getBoundingClientRect();
      if (r.width < 160 || r.height < 160 || r.width / r.height < 0.85 || r.width / r.height > 1.15) continue;
      if (r.bottom < 0 || r.right < 0 || r.top > innerHeight || r.left > innerWidth) continue;
      const area = r.width * r.height;
      const tag = el.tagName.toLowerCase();
      const score = area * (tag === 'wc-chess-board' || tag === 'chess-board' ? 1.2 : 1) * (el.querySelector('.piece') ? 1.2 : 1);
      if (score > bestScore) { best = el; bestScore = score; }
    }
    if (!best) {
      const piece = document.querySelector('.piece');
      for (let el = piece?.parentElement; el && el !== document.body; el = el.parentElement) {
        const r = el.getBoundingClientRect();
        if (r.width >= 160 && r.height >= 160 && r.width / r.height >= 0.85 && r.width / r.height <= 1.15 &&
            r.bottom >= 0 && r.right >= 0 && r.top <= innerHeight && r.left <= innerWidth &&
            el.querySelectorAll('.piece').length >= 2) { best = el; break; }
      }
    }
    return best;
  }
  function tryLoadFen(fen, placement) {
    if (typeof fen !== 'string' || !/^[prnbqkPRNBQK1-8/]+ [wb] /.test(fen.trim())) return null;
    const candidate = new ChessClass();
    try {
      if (!candidate.load(fen.trim())) return null;
      return !placement || candidate.fen().split(' ')[0] === placement ? candidate : null;
    } catch { return null; }
  }
  function boardFen(boardElement) {
    for (const el of [boardElement, boardElement.querySelector('wc-chess-board, chess-board')].filter(Boolean)) {
      let fen;
      try {
        if (typeof el.game?.getFEN === 'function') fen = el.game.getFEN();
        else if (typeof el.game?.fen === 'function') fen = el.game.fen();
        else if (typeof el.game?.fen === 'string') fen = el.game.fen;
      }
      catch { /* Some board versions do not expose a game object. */ }
      fen ||= el.getAttribute('data-fen');
      const loaded = tryLoadFen(fen);
      if (loaded) return loaded;
    }
    return null;
  }
  function siteFen(placement) {
    const selectors = ['[data-fen]', 'input[aria-label*="FEN"]', 'input[placeholder*="FEN"]'];
    for (const selector of selectors) {
      for (const el of document.querySelectorAll(selector)) {
        const fen = el.getAttribute('data-fen') || el.value;
        const loaded = tryLoadFen(fen, placement);
        if (loaded) return loaded;
      }
    }
    return null;
  }
  function nextGame(target) {
    if (!game) return null;
    const matches = [];
    for (const move of game.moves({verbose: true})) {
      const candidate = new ChessClass(game.fen());
      try {
        candidate.move({from: move.from, to: move.to, promotion: move.promotion || 'q'});
        if (candidate.fen().split(' ')[0] === target) matches.push(candidate);
      } catch { /* Ignore a transient or unsupported move. */ }
    }
    return matches.length === 1 ? matches[0] : null;
  }
  function transitionMove(before, after) {
    if (!before || !after) return null;
    const target = after.fen().split(' ').slice(0, 2).join(' ');
    const matches = [];
    for (const move of before.moves({verbose: true})) {
      const candidate = new ChessClass(before.fen());
      try {
        candidate.move({from: move.from, to: move.to, promotion: move.promotion || 'q'});
        if (candidate.fen().split(' ').slice(0, 2).join(' ') === target)
          matches.push(`${move.from}${move.to}${move.promotion || ''}`);
      } catch { /* Ignore transient positions. */ }
    }
    return matches.length === 1 ? matches[0] : null;
  }
  function rememberPosition(position) {
    const placement = position.fen().split(' ')[0];
    const positions = seenPositions.get(placement) || new Set();
    positions.add(position.fen());
    seenPositions.set(placement, positions);
  }
  function seenGame(placement) {
    const positions = seenPositions.get(placement);
    return positions?.size === 1 ? tryLoadFen([...positions][0], placement) : null;
  }
  function readOpeningName() {
    const selectors = ['.opening-name', '.eco-name', '.opening-info-name',
      '[data-cy="opening-name"]', '[data-testid="opening-name"]'];
    for (const selector of selectors) {
      for (const el of document.querySelectorAll(selector)) {
        if (el.closest('#maia-web-panel')) continue;
        const name = el.textContent?.trim().replace(/\s+/g, ' ');
        if (name && name.length <= 100) return name;
      }
    }
    return '';
  }

  function scan() {
    const study = studyReviewPage();
    const routeMode = `${study}:${multiArrowPage()}`;
    if (routeMode !== lastRouteMode) {
      lastRouteMode = routeMode;
      lastFen = '';
      syncEngineUi();
    }
    const currentOpening = readOpeningName();
    if (currentOpening !== openingName) {
      openingName = currentOpening;
      openingEl.textContent = `Opening: ${openingName || '—'}`;
      publishStreamState();
    }
    const found = findBoard();
    if (found !== board) {
      board = found;
      arrow.replaceChildren();
      arrow.style.display = 'none';
    }
    if (!board) { boardReview.hidden = true; if (!engineStarting) setStatus('Scanning Chess.com for a board…'); return; }
    lastBoardOrientation = isBlackView();
    const directFen = boardFen(board);
    const placement = directFen?.fen().split(' ')[0] || piecesFrom(board);
    if (!placement) { boardReview.hidden = true; if (!engineStarting) setStatus('Board found. Waiting for position data…'); return; }
    const fromSite = (directFen?.fen().split(' ')[0] === placement ? directFen : null) || siteFen(placement);
    if (placement !== lastBoard || !game || (fromSite && fromSite.fen() !== game.fen())) {
      const previous = game;
      let next = fromSite;
      if (!next && game && game.fen().split(' ')[0] === placement) next = game;
      if (!next) next = nextGame(placement);
      if (!next) next = seenGame(placement);
      if (!next) {
        const start = new ChessClass();
        if (start.fen().split(' ')[0] === placement) next = start;
      }
      if (!next) {
        missedCount = missedBoard === placement ? missedCount + 1 : 1;
        missedBoard = placement;
        if (missedCount < 3) { setStatus('Board is changing…'); setTimeout(scan, 350); return; }
        game = null; lastBoard = placement; clearPrediction();
        fenEl.textContent = '';
        setStatus('Full FEN unknown. Paste one below, or start a new game from move 1.');
        return;
      }
      missedCount = 0;
      if (botGamePage() && engineMode === 'stockfish' && previous && next &&
          previous.fen() !== next.fen()) {
        if (next.fen().split(' ')[0] === START_PLACEMENT) {
          liveReview = [];
          livePending = null;
          lastSearchResult = null;
          showResearchResult = false;
          reviewSignature = '';
        } else {
          const played = transitionMove(previous, next);
          livePending = played && lastSearchResult?.fen === previous.fen() &&
            Number.isFinite(lastSearchResult.cp) ? {
              fen: previous.fen(), postFen: next.fen(), side: previous.turn(), played,
              best: lastSearchResult.best, bestCp: lastSearchResult.cp,
              depth: lastSearchResult.depth
            } : null;
        }
      }
      game = next; lastBoard = placement; clearPrediction();
      rememberPosition(game);
      drawArrows();
    }
    maybeStartNextBotGame();
    if (!game) return;
    const fen = game.fen();
    if (fenEl.textContent !== fen) fenEl.textContent = fen;
    renderCategoryList();
    if (engineMode === 'jb18') {
      jb18RequestAnalysis(fen);
    } else if (engineMode === 'maia') {
      if (maiaSession) void predictMaia(fen);
      else if (maiaError) setStatus(maiaError);
    } else if (engineReady && !researchJob) requestAnalysis(fen);
    else if (engineError) setStatus(engineError);
    renderReview();
    keepArrowAligned();
    publishStreamState();
  }
  function scheduleScan() {
    clearTimeout(scanTimer);
    scanTimer = setTimeout(scan, 60);
  }

  function boardTokens(fen) {
    const tokens = new Float32Array(64 * 96);
    const [placement, side] = fen.split(' ');
    const channels = {p: 0, n: 1, b: 2, r: 3, q: 4, k: 5};
    placement.split('/').forEach((rankText, row) => {
      let file = 0;
      for (const piece of rankText) {
        if (/^[1-8]$/.test(piece)) { file += Number(piece); continue; }
        const square = (7 - row) * 8 + file++;
        const mappedSquare = side === 'b' ? square ^ 56 : square;
        const isBlack = piece === piece.toLowerCase();
        const mappedBlack = side === 'b' ? !isBlack : isBlack;
        const channel = channels[piece.toLowerCase()] + (mappedBlack ? 6 : 0);
        for (let history = 0; history < 8; history++)
          tokens[mappedSquare * 96 + history * 12 + channel] = 1;
      }
    });
    return tokens;
  }
  function moveIndex(move, blackToMove) {
    const mirror = square => blackToMove ? `${square[0]}${9 - Number(square[1])}` : square;
    const from = mirror(move.from), to = mirror(move.to);
    const ff = from.charCodeAt(0) - 97, fr = Number(from[1]) - 1;
    const tf = to.charCodeAt(0) - 97, tr = Number(to[1]) - 1;
    if (move.promotion) {
      const promotion = 'qrbn'.indexOf(move.promotion);
      return promotion < 0 || fr !== 6 || tr !== 7 ? -1 : 4096 + ff * 32 + tf * 4 + promotion;
    }
    return (fr * 8 + ff) * 64 + (tr * 8 + tf);
  }
  function maiaRatingTensor(name) {
    const index = maiaSession.inputNames.indexOf(name);
    const type = maiaSession.inputMetadata?.[index]?.type || 'tensor(int32)';
    if (type === 'int64' || type === 'tensor(int64)')
      return new ortApi.Tensor('int64', BigInt64Array.of(BigInt(maiaRating)), [1]);
    if (type === 'int32' || type === 'tensor(int32)')
      return new ortApi.Tensor('int32', Int32Array.of(maiaRating), [1]);
    throw new Error(`${name} has unsupported type ${type}`);
  }
  function maiaValueKey(fen) {
    return `${maiaRating}|${fen}`;
  }
  function maiaExpectedAfterMove(logits) {
    if (!logits || logits.length !== 3 || !Array.from(logits).every(Number.isFinite)) return null;
    const largest = Math.max(...logits);
    const weights = Array.from(logits, value => Math.exp(value - largest));
    const total = weights.reduce((sum, value) => sum + value, 0);
    // The successor is the opponent's turn: their loss is the original mover's win.
    return (weights[0] + weights[1] / 2) / total;
  }
  function renderMaiaMoves() {
    const grades = new Map((maiaValueCache.get(maiaValueKey(game?.fen() || ''))?.moves || [])
      .map(move => [move.uci, move]));
    movesEl.replaceChildren();
    for (const move of shownMoves) {
      const item = document.createElement('li');
      const grade = grades.get(move.uci);
      item.textContent = grade
        ? `${move.uci} · ${grade.category} · Maia score ${(100 * grade.expected).toFixed(1)}% · Move probability ${move.label}`
        : `${move.uci} · Move probability ${move.label}`;
      item.style.color = '#e5efff';
      item.style.borderLeft = `3px solid ${grade ? REVIEW_PALETTE[grade.category].color : '#8b98a7'}`;
      item.style.paddingLeft = '6px';
      movesEl.appendChild(item);
    }
  }
  function showMaiaValue(logits, blackToMove) {
    if (!logits || logits.length !== 3 || !Array.from(logits).every(Number.isFinite)) {
      shownValue = null;
      valueLabels.forEach((label, index) => { label.textContent = `${['White win', 'Draw', 'Black win'][index]} —`; });
      valueSegments.forEach(segment => { segment.style.width = '0%'; });
      panel.querySelector('#maia-web-value-bar').setAttribute('aria-label', 'Win probabilities unavailable');
      return;
    }
    const largest = Math.max(...logits);
    const weights = Array.from(logits, value => Math.exp(value - largest));
    const total = weights.reduce((sum, value) => sum + value, 0);
    const [loss, draw, win] = weights.map(value => 100 * value / total);
    shownValue = blackToMove ? [loss, draw, win] : [win, draw, loss];
    valueLabels.forEach((label, index) => {
      label.textContent = `${['White win', 'Draw', 'Black win'][index]} ${shownValue[index].toFixed(1)}%`;
    });
    valueSegments.forEach((segment, index) => { segment.style.width = `${shownValue[index]}%`; });
    panel.querySelector('#maia-web-value-bar').setAttribute('aria-label',
      `Model estimate: white win ${shownValue[0].toFixed(1)}%, draw ${shownValue[1].toFixed(1)}%, black win ${shownValue[2].toFixed(1)}%`);
  }
  async function legacyMaiaModel() {
    try {
      const db = await new Promise((resolve, reject) => {
        const request = indexedDB.open('maia-onnx-cache', 1);
        request.onupgradeneeded = () => request.result.createObjectStore('models');
        request.onsuccess = () => resolve(request.result);
        request.onerror = () => reject(request.error);
      });
      try {
        return await new Promise((resolve, reject) => {
          const request = db.transaction('models', 'readonly').objectStore('models').get(MAIA_MODEL_URL);
          request.onsuccess = () => resolve(request.result instanceof Blob ? request.result : null);
          request.onerror = () => reject(request.error);
        });
      } finally { db.close(); }
    } catch { return null; }
  }
  async function loadMaia() {
    if (engineMode !== 'maia') return;
    if (maiaSession) { scan(); return; }
    if (maiaLoading) {
      await maiaLoading;
      if (engineMode === 'maia' && !maiaSession && !maiaError) return loadMaia();
      return;
    }
    if (!ortApi) { maiaError = 'ONNX Runtime did not load. Check the userscript CDN.'; setStatus(maiaError); return; }
    const generation = maiaGeneration;
    maiaError = '';
    maiaLoading = (async () => {
      ortApi.env.wasm.wasmPaths = ORT_DIST;
      ortApi.env.wasm.numThreads = 1;
      setStatus('Checking saved Maia 79M model…');
      let blob = await cachedAsset(MAIA_MODEL_URL) || await legacyMaiaModel();
      if (generation !== maiaGeneration || engineMode !== 'maia') return;
      if (blob && blob.size < MAIA_MODEL_MIN_BYTES) blob = null;
      if (!blob) {
        setStatus('Downloading Maia 79M model…');
        const controller = new AbortController();
        maiaDownloadController = controller;
        try {
          blob = await downloadAsset(MAIA_MODEL_URL, (loaded, total) => {
            if (generation !== maiaGeneration) return;
            const size = total > 0 && loaded <= total ? total : 313_000_000;
            setStatus(`Downloading Maia 79M: ${Math.min(100, Math.floor(100 * loaded / size))}% (${(loaded / 1e6).toFixed(0)} MB)`);
          }, controller.signal);
        } finally {
          if (maiaDownloadController === controller) maiaDownloadController = null;
        }
        if (blob.size < MAIA_MODEL_MIN_BYTES) throw new Error('Maia model download was incomplete.');
        if (generation === maiaGeneration) {
          setStatus('Saving Maia 79M model…');
          await saveEngineAsset(MAIA_MODEL_URL, blob);
        }
      }
      if (generation !== maiaGeneration || engineMode !== 'maia') return;
      const bytes = await blob.arrayBuffer();
      if (generation !== maiaGeneration || engineMode !== 'maia') return;
      let loaded = null, backend = 'CPU';
      if (navigator.gpu) {
        try {
          setStatus('Initializing Maia 79M on WebGPU…');
          loaded = await ortApi.InferenceSession.create(bytes, {executionProviders: ['webgpu', 'wasm']});
          backend = 'WebGPU';
        } catch (error) { console.warn('[Maia] WebGPU unavailable; using CPU:', error); }
      }
      if (!loaded) {
        setStatus('Initializing Maia 79M on CPU…');
        loaded = await ortApi.InferenceSession.create(bytes, {executionProviders: ['wasm']});
      }
      if (generation !== maiaGeneration || engineMode !== 'maia') { await loaded.release?.(); return; }
      if (!['tokens', 'self_elo', 'oppo_elo'].every(name => loaded.inputNames.includes(name)) ||
          !loaded.outputNames.some(name => name === 'logits_move' || name === 'move_logits')) {
        await loaded.release?.();
        throw new Error('Maia model input/output names do not match its published contract.');
      }
      maiaSession = loaded;
      maiaBackend = backend;
      setStatus(`Maia 79M ready on ${backend}. Scanning board…`);
      lastFen = '';
      scan();
    })().catch(error => {
      if (generation !== maiaGeneration || engineMode !== 'maia') return;
      maiaError = `Maia 79M failed: ${error.message}`;
      setStatus(maiaError);
    }).finally(() => { maiaLoading = null; });
    return maiaLoading;
  }
  async function predictMaia(fen) {
    if (engineMode !== 'maia' || !maiaSession || maiaRun || !game || fen === lastFen) return;
    lastFen = fen;
    const id = ++inferenceId;
    const legal = game.moves({verbose: true});
    if (!legal.length) { setStatus('No legal moves in this position.'); return; }
    let run;
    try {
      const feeds = {
        tokens: new ortApi.Tensor('float32', boardTokens(fen), [1, 64, 96]),
        self_elo: maiaRatingTensor('self_elo'),
        oppo_elo: maiaRatingTensor('oppo_elo')
      };
      setStatus('Maia 79M is predicting…');
      run = maiaSession.run(feeds);
      maiaRun = run;
      const output = await run;
      if (id !== inferenceId || engineMode !== 'maia' || game?.fen() !== fen) return;
      const logits = (output.logits_move || output.move_logits)?.data;
      if (!logits || logits.length < 4352) throw new Error('Expected 4352 Maia move logits.');
      const black = game.turn() === 'b';
      const candidates = legal.map(move => {
        const index = moveIndex(move, black);
        return {uci: `${move.from}${move.to}${move.promotion || ''}`,
          logit: index < 0 ? NaN : Number(logits[index])};
      }).filter(move => Number.isFinite(move.logit));
      if (!candidates.length) throw new Error('No legal move maps to the Maia output.');
      candidates.sort((a, b) => b.logit - a.logit);
      const largest = candidates[0].logit;
      const total = candidates.reduce((sum, move) => sum + Math.exp(move.logit - largest), 0);
      const best = candidates[0];
      shownMoves = candidates.slice(0, multiArrowPage() ? MAX_BOARD_ARROWS : 1).map((candidate, rank) => ({
        uci: candidate.uci, label: `${(100 * Math.exp(candidate.logit - largest) / total).toFixed(1)}%`,
        metric: 'Move probability', rank: rank + 1,
        color: TOP_MOVE_COLORS[rank] || '#9ebcda', opacity: Math.max(0.42, 1 - rank * 0.07)
      }));
      renderMaiaMoves();
      showMaiaValue(output.logits_value?.data, black);
      drawArrows();
      setStatus(`Maia 79M · ${maiaBackend} · rating ${maiaRating} · ${black ? 'Black' : 'White'} to move`);
      publishStreamState();
      maybeAutoPlay(fen, best.uci);
      if (!maiaValueCache.get(maiaValueKey(fen))?.complete) setTimeout(() => {
        if (id === inferenceId && engineMode === 'maia' && game?.fen() === fen)
          void classifyMaiaCandidates(fen, id, [
            ...candidates.slice(0, MAX_BOARD_ARROWS),
            ...candidates.slice(MAX_BOARD_ARROWS).reverse()
          ].map(move => move.uci));
      }, 0);
    } catch (error) {
      if (id === inferenceId && engineMode === 'maia') {
        clearPrediction();
        lastFen = fen;
        setStatus(`Maia inference failed: ${error.message}`);
      }
    } finally {
      if (maiaRun === run) maiaRun = null;
      if (engineMode === 'maia') scan();
    }
  }

  function qualityFromMaiaValue(best, expected, isBest, second = null) {
    const loss = Math.max(0, best - expected);
    if (isBest && Number.isFinite(second) && best >= 0.6 && second <= 0.45 &&
        best - second >= 0.15) return 'Great';
    if (isBest || loss <= 0.005) return 'Best';
    if (loss <= 0.02) return 'Excellent';
    if (loss <= 0.05) return 'Good';
    if (loss > 0.2) return 'Blunder';
    if (best >= 0.7 && expected <= 0.5 && loss >= 0.15) return 'Miss';
    if (loss <= 0.1) return 'Inaccuracy';
    return 'Mistake';
  }
  function saveMaiaValueScores(fen, scored, total, complete) {
    const moves = [...scored].sort((a, b) => b.expected - a.expected);
    const best = moves[0].expected, second = moves[1]?.expected;
    moves.forEach((move, index) => {
      move.category = qualityFromMaiaValue(best, move.expected, index === 0, second);
    });
    const key = maiaValueKey(fen);
    maiaValueCache.delete(key);
    maiaValueCache.set(key, {moves, total, complete});
    if (maiaValueCache.size > 32) maiaValueCache.delete(maiaValueCache.keys().next().value);
    renderMaiaMoves();
    drawArrows();
    publishStreamState();
  }
  async function classifyMaiaCandidates(fen, id, ucis) {
    if (maiaValueTask) {
      try { await maiaValueTask; } catch { /* A previous position may have failed. */ }
    }
    if (id !== inferenceId || engineMode !== 'maia' || game?.fen() !== fen ||
        !maiaSession || maiaValueCache.get(maiaValueKey(fen))?.complete) return;
    const task = (async () => {
      const scored = (maiaValueCache.get(maiaValueKey(fen))?.moves || [])
        .map(move => ({uci: move.uci, expected: move.expected}));
      const done = new Set(scored.map(move => move.uci));
      for (let index = 0; index < ucis.length; index++) {
        if (id !== inferenceId || engineMode !== 'maia' || game?.fen() !== fen || !maiaSession) return;
        const uci = ucis[index];
        if (done.has(uci)) continue;
        const next = new ChessClass(fen);
        const applied = next.move({from: uci.slice(0, 2), to: uci.slice(2, 4),
          promotion: uci[4] || 'q'});
        if (!applied) {
          setStatus('Maia move-value analysis unavailable for this position.');
          return;
        }
        setStatus(`Maia 79M · evaluating move values ${index + 1}/${ucis.length}…`);
        const feeds = {tokens: new ortApi.Tensor('float32', boardTokens(next.fen()), [1, 64, 96]),
          self_elo: maiaRatingTensor('self_elo'), oppo_elo: maiaRatingTensor('oppo_elo')};
        const run = maiaSession.run(feeds);
        maiaRun = run;
        let output;
        try { output = await run; }
        finally { if (maiaRun === run) maiaRun = null; }
        if (id !== inferenceId || engineMode !== 'maia' || game?.fen() !== fen) return;
        const expected = maiaExpectedAfterMove(output.logits_value?.data);
        if (expected === null) {
          setStatus('Maia value output unavailable; category arrows cannot be calculated.');
          return;
        }
        scored.push({uci, expected});
        done.add(uci);
        if (scored.length === Math.min(MAX_BOARD_ARROWS, ucis.length) && ucis.length > scored.length)
          saveMaiaValueScores(fen, scored, ucis.length, false);
        await new Promise(resolve => setTimeout(resolve, 0));
      }
      if (scored.length !== ucis.length || !scored.length) return;
      saveMaiaValueScores(fen, scored, ucis.length, true);
      setStatus(`Maia 79M · ${maiaBackend} · value estimates ready · ${game.turn() === 'b' ? 'Black' : 'White'} to move`);
      publishStreamState();
    })();
    maiaValueTask = task;
    try { await task; }
    catch (error) {
      if (id === inferenceId && engineMode === 'maia')
        setStatus(`Maia move-value analysis unavailable: ${error.message}`);
    } finally {
      if (maiaValueTask === task) maiaValueTask = null;
      if (engineMode === 'maia') scan();
    }
  }

  function scaledValue(pawns) {
    return Math.sign(pawns) * Math.log1p(Math.abs(pawns));
  }
  function moveLaw(values, s, c) {
    if (!values.length || !values.every(Number.isFinite) ||
        values.some((value, index) => index && value > values[index - 1]) ||
        !(s > 0) || !(c > 0)) throw new Error('Sorted pawn values and positive fitted s,c are required.');
    const losses = values.map(value => Math.max(0, scaledValue(values[0]) - scaledValue(value)));
    const weights = losses.map(loss => Math.exp(Math.min(27, Math.pow(loss / s, c))));
    let p = 1 / values.length;
    let converged = values.length === 1;
    if (!converged) {
      for (let iteration = 0; iteration < 100; iteration++) {
        const logP = Math.log(p);
        let g = 0, derivative = 0;
        for (const weight of weights) {
          g += Math.exp(weight * logP);
          derivative += weight * Math.exp((weight - 1) * logP);
        }
        if (Math.abs(g - 1) < 1e-14) { converged = true; break; }
        const next = p - (g - 1) / derivative;
        if (!(next > 0 && next < 1)) break;
        p = next;
      }
    }
    let u = -Math.log(p);
    if (!converged) {
      // Safeguard Newton in log space when the root rounds to p = 1 in double precision.
      let low = 0, high = Math.log(values.length);
      for (let iteration = 0; iteration < 200; iteration++) {
        let g = 0, slope = 0;
        for (const weight of weights) {
          const term = Math.exp(-weight * u);
          g += term;
          slope += weight * term;
        }
        if (Math.abs(g - 1) < 1e-14) break;
        if (g > 1) low = u; else high = u;
        const next = u + (g - 1) / slope;
        u = next > low && next < high ? next : (low + high) / 2;
      }
    }
    const probabilities = weights.map(weight => Math.exp(-weight * u));
    const residual = Math.abs(probabilities.reduce((sum, value) => sum + value, 0) - 1);
    if (residual >= 1e-14) throw new Error(`Move-law normalisation residual ${residual} exceeds tolerance.`);
    return {losses, weights, probabilities, residual};
  }
  function qualityFromLoss(lossCp, bestCp, playedCp, isBest, secondCp = null) {
    let category;
    if (isBest && Number.isFinite(secondCp) && bestCp >= 0 && secondCp <= -100 &&
        bestCp - secondCp >= 150) category = 'Great';
    else if (lossCp <= 10) category = 'Best';
    else if (lossCp <= 35) category = 'Excellent';
    else if (lossCp <= 80) category = 'Good';
    else if (lossCp > 300) category = 'Blunder';
    else if (bestCp >= 150 && playedCp <= 0 && lossCp >= 160) category = 'Miss';
    else if (lossCp <= 160) category = 'Inaccuracy';
    else category = 'Mistake';
    return {category, lossCp, accuracy: 100 * Math.exp(-lossCp / 150)};
  }
  function openingBookCandidates(position = game) {
    if (!position || Number(position.fen().split(' ')[5]) !== 1) return [];
    const legal = new Set(position.moves({verbose: true}).map(move =>
      `${move.from}${move.to}${move.promotion || ''}`));
    let repertoire;
    if (position.turn() === 'w') repertoire = ['e2e4', 'd2d4', 'c2c4', 'g1f3'];
    else if (position.get('e4')?.color === 'w') repertoire = ['e7e5', 'c7c5', 'e7e6', 'c7c6'];
    else if (position.get('d4')?.color === 'w') repertoire = ['d7d5', 'g8f6', 'e7e6'];
    else if (position.get('c4')?.color === 'w') repertoire = ['e7e5', 'g8f6', 'c7c5'];
    else repertoire = ['g8f6', 'd7d5', 'e7e6'];
    return repertoire.filter(move => legal.has(move));
  }
  function weightedChoice(items, weightOf) {
    const total = items.reduce((sum, item) => sum + weightOf(item), 0);
    let ticket = Math.random() * total;
    for (const item of items) {
      ticket -= weightOf(item);
      if (ticket < 0) return item;
    }
    return items[items.length - 1];
  }
  function lichessBeta(rating) {
    const position = Math.max(0, Math.min(LICHESS_BETA.length - 1, (rating - 600) / 100));
    const lower = Math.floor(position);
    const upper = Math.min(LICHESS_BETA.length - 1, lower + 1);
    return LICHESS_BETA[lower] * (1 - (position - lower)) +
      LICHESS_BETA[upper] * (position - lower);
  }
  function chooseStockfishAutoMove(fen, limitedBest, strongest, rootLines = new Map()) {
    const fullMove = Math.max(1, Number(fen.split(' ')[5]) || 1);
    const slot = (fullMove - 1) % 6 + 1;
    const legal = new Set(game.moves({verbose: true}).map(move =>
      `${move.from}${move.to}${move.promotion || ''}`));
    const fallback = legal.has(limitedBest) ? limitedBest : strongest;
    if (stockfishElo < STOCKFISH_NATIVE_MIN_ELO) {
      const scored = [...rootLines.values()].filter(move => legal.has(move.uci) &&
        move.depth >= LICHESS_FIT_DEPTH && Number.isFinite(move.evaluation?.cp));
      if (scored.length !== legal.size ||
          new Set(scored.map(move => move.uci)).size !== legal.size)
        return {fen, slot: null, uci: strongest, kind: 'Full scores unavailable; strongest move'};
      const bestCp = Math.max(...scored.map(move => move.evaluation.cp));
      const beta = lichessBeta(stockfishElo);
      const selected = weightedChoice(scored, move => Math.exp(-beta *
        Math.min(8, Math.max(0, bestCp - move.evaluation.cp) / 100)));
      const lossCp = Math.max(0, bestCp - selected.evaluation.cp);
      const category = qualityFromLoss(lossCp, bestCp, selected.evaluation.cp,
        lossCp === 0, scored.length > 1 ?
          [...scored].sort((a, b) => b.evaluation.cp - a.evaluation.cp)[1].evaluation.cp : undefined).category;
      return {fen, slot: null, uci: selected.uci, cp: selected.evaluation.cp,
        category, kind: `Lichess 5+0 sample · rating ${stockfishElo}`};
    }
    if (slot === 1) {
      const book = openingBookCandidates(game);
      if (book.length) return {fen, slot, uci: book[Math.floor(Math.random() * book.length)], kind: 'Book'};
      return {fen, slot, uci: strongest, kind: 'Best (no opening book at this move)'};
    }
    const position = liveCategoryByFen.get(fen);
    if (!position?.complete || position.moves.length !== position.legalCount ||
        !position.moves.every(move => Number.isFinite(move.cp))) {
      if (slot >= 4) {
        const ranked = [...rootLines.entries()].sort((a, b) => a[0] - b[0])
          .map(([, move]) => move.uci).filter(move => legal.has(move) && move !== strongest);
        const weak = ranked.slice(-Math.max(1, Math.ceil(ranked.length / 4)));
        const alternatives = weak.length ? weak : [...legal].filter(move => move !== strongest);
        if (alternatives.length) return {fen, slot,
          uci: alternatives[Math.floor(Math.random() * alternatives.length)],
          kind: weak.length ? 'Low-ranked (score incomplete)' : 'Random legal (score incomplete)'};
      }
      return {fen, slot, uci: fallback, kind: 'Native choice (full scores unavailable)'};
    }
    const moves = position.moves.filter(move => legal.has(move.uci));
    if (!moves.length) return {fen, slot, uci: fallback, kind: 'Native choice'};
    const bestCp = moves[0].cp, secondCp = moves[1]?.cp;
    const graded = moves.map((move, index) => ({...move, category: qualityFromLoss(
      Math.max(0, bestCp - move.cp), bestCp, move.cp, index === 0, secondCp).category}));
    if (slot <= 3) {
      const good = graded.filter(move => ['Best', 'Great', 'Excellent', 'Good'].includes(move.category));
      if (!good.length) return {fen, slot, uci: strongest, kind: 'Best'};
      const strength = (stockfishElo - 600) / (STOCKFISH_MAX_ELO - 600);
      const chosen = weightedChoice(good, move => {
        const categoryWeight = move.category === 'Best' || move.category === 'Great'
          ? 1 + 3 * strength : move.category === 'Good' ? 1 + 3 * (1 - strength) : 2;
        return categoryWeight * (move.uci === limitedBest ? 1.5 : 1);
      });
      return {fen, slot, uci: chosen.uci, kind: chosen.category};
    }
    const worst = graded.slice(-Math.max(1, Math.ceil(graded.length / 4)));
    const bad = graded.filter(move => move.category === 'Blunder' || move.category === 'Miss');
    const options = new Map();
    for (const move of worst) options.set(move.uci, {...move, kind: 'Low-ranked'});
    for (const move of bad) options.set(move.uci, {...move, kind: move.category});
    const chosen = [...options.values()][Math.floor(Math.random() * options.size)];
    return {fen, slot, uci: chosen?.uci || fallback, kind: chosen?.kind || 'Native choice'};
  }
  function showStockfishAutoPlan(plan) {
    stockfishAutoPlan = plan;
    stockfishCycleEl.textContent = plan
      ? plan.slot === null ? `${plan.kind} · ${plan.uci}` :
        `Auto cycle ${plan.slot}/6 · ${plan.kind} · ${plan.uci}` : '';
    stockfishCycleEl.hidden = engineMode !== 'stockfish' || !plan ||
      (plan.slot !== null && !autoPlay);
  }
  function classifyReviewedMove(result) {
    if (!result.complete || !result.moves?.length) return null;
    const best = result.moves[0];
    const played = result.moves.find(move => move.uci === result.played);
    if (!played || !Number.isFinite(best.cp) || !Number.isFinite(played.cp)) return null;
    const lossCp = Math.max(0, best.cp - played.cp);
    return qualityFromLoss(lossCp, best.cp, played.cp, played.uci === best.uci, result.moves[1]?.cp);
  }
  function studyReviewPage() {
    return /^\/(?:analysis(?:\/|$)|play\/computer(?:\/|$))/.test(location.pathname);
  }
  function multiArrowPage() {
    // A validated board position is the scope; Chess.com can mount it on any route.
    return Boolean(board?.isConnected && game);
  }
  function reviewForBoard() {
    const entries = reviewEntries();
    return game ? entries.find(item => item.fen === game.fen() && item.review) : null;
  }
  function reviewMoveForBoard() {
    if (engineMode === 'maia') return null;
    if (!/^\/analysis(?:\/|$)/.test(location.pathname)) return null;
    const item = reviewForBoard();
    if (!item) return null;
    const visual = REVIEW_PALETTE[item.review.category];
    const evaluated = item.moves?.find(move => move.uci === item.played);
    return {uci: item.played, label: engineScoreLabel(evaluated),
      metric: `${item.review.category} · evaluated move`, color: visual.color,
      icon: visual.icon, category: item.review.category};
  }
  function categoryArrowsForBoard() {
    if (!multiArrowPage() || !game) return [];
    const maia = engineMode === 'maia' ? maiaValueCache.get(maiaValueKey(game.fen())) : null;
    if (engineMode === 'maia' && !maia?.moves?.length) return [];
    if (maia?.moves?.length) {
      const representatives = new Map();
      for (const move of maia.moves) {
        if (representatives.has(move.category)) continue;
        const visual = REVIEW_PALETTE[move.category];
        representatives.set(move.category, {uci: move.uci,
          label: `M ${(100 * move.expected).toFixed(1)}%`, metric: 'Maia expected score',
          color: visual.color, icon: visual.icon, category: move.category});
      }
      return CATEGORY_ORDER.filter(name => representatives.has(name)).map(name => representatives.get(name));
    }
    const position = reviewEntries().find(item => item.fen === game.fen() && item.complete &&
      item.moves?.length === item.legalCount &&
      item.moves.every(move => Number.isFinite(move.cp))) || liveCategoryByFen.get(game.fen());
    if (!position) return [];
    const best = position.moves[0], secondCp = position.moves[1]?.cp;
    const representatives = new Map();
    for (const candidate of position.moves) {
      const loss = Math.max(0, best.cp - candidate.cp);
      const quality = qualityFromLoss(loss, best.cp, candidate.cp,
        candidate.uci === best.uci, secondCp);
      if (representatives.has(quality.category)) continue;
      const visual = REVIEW_PALETTE[quality.category];
      representatives.set(quality.category, {uci: candidate.uci,
        label: engineScoreLabel({cp: candidate.cp}), metric: `${quality.category} · centipawn evaluation`,
        color: visual.color, icon: visual.icon, category: quality.category});
    }
    const book = new Set(openingBookCandidates(game));
    const bookMove = position.moves.find(move => book.has(move.uci));
    if (bookMove) {
      const visual = REVIEW_PALETTE.Book;
      representatives.set('Book', {uci: bookMove.uci, label: engineScoreLabel({cp: bookMove.cp}),
        metric: 'Curated opening move', color: visual.color, icon: visual.icon, category: 'Book'});
    }
    return CATEGORY_ORDER.filter(name => representatives.has(name)).map(name => representatives.get(name));
  }
  function reviewSummary(entries) {
    const summary = {w: {count: 0, sum: 0, lossCp: 0}, b: {count: 0, sum: 0, lossCp: 0}};
    for (const item of entries) {
      if (!item.review || !summary[item.side]) continue;
      summary[item.side].count++;
      summary[item.side].sum += item.review.accuracy;
      summary[item.side].lossCp += item.review.lossCp;
    }
    return summary;
  }
  function reviewEntries() {
    if (researchJob) return researchJob.results;
    if (botGamePage() && !showResearchResult) return liveReview;
    return researchResult?.positions || liveReview;
  }
  function alignBoardReview() {
    if (boardReview.hidden || !board || streamerMode) return;
    const rect = board.getBoundingClientRect();
    boardReview.style.left = `${Math.max(4, rect.left)}px`;
    boardReview.style.top = `${Math.max(4, rect.top - 36)}px`;
    boardReview.style.maxWidth = `${Math.max(180, rect.width)}px`;
  }
  function renderReview() {
    const entries = reviewEntries();
    const available = entries.some(item => item.review);
    reviewCard.hidden = !available || !studyReviewPage();
    boardReview.hidden = !available || !studyReviewPage() || streamerMode || !board;
    if (!available) { reviewSignature = ''; return; }
    const matched = reviewForBoard();
    const current = matched || (botGamePage() ? liveReview[liveReview.length - 1] : null);
    const signature = `${entries.length}|${game?.fen() || ''}|${streamerMode}|${board?.isConnected}|${location.pathname}|${engineMode}`;
    if (signature === reviewSignature) { alignBoardReview(); return; }
    reviewSignature = signature;
    const totals = reviewSummary(entries);
    const score = side => totals[side].count ? `${(totals[side].sum / totals[side].count).toFixed(1)}%` : '—';
    reviewScores.textContent = `White ${score('w')} (${totals.w.count}) · Black ${score('b')} (${totals.b.count})`;
    const completed = totals.w.count + totals.b.count;
    const meanLoss = completed ? (totals.w.lossCp + totals.b.lossCp) / completed : 0;
    reviewDetails.textContent = `${completed}/${entries.length} moves scored · mean loss ${meanLoss.toFixed(0)} cp`;
    reviewCurrent.textContent = current
      ? `${matched ? 'Reviewed move' : 'Last evaluated move'} · ${current.review.category} ${REVIEW_PALETTE[current.review.category].icon} · ${current.played} · ${current.review.lossCp} cp lost${current.review.depth ? ` · depth ${current.review.depth}` : ''}`
      : 'Open a reviewed position to see its move label.';
    reviewCurrent.style.color = current ? REVIEW_PALETTE[current.review.category].color : '';
    categoryLinesEl.replaceChildren();
    for (const move of categoryArrowsForBoard()) {
      const line = document.createElement('div');
      line.style.color = move.color;
      line.textContent = `${move.icon} ${move.category} · ${move.uci} · ${move.label}`;
      categoryLinesEl.appendChild(line);
    }
    const counts = Object.fromEntries(Object.keys(REVIEW_PALETTE).map(name => [name, 0]));
    for (const item of entries) if (item.review) counts[item.review.category]++;
    reviewLegend.replaceChildren();
    for (const [name, visual] of Object.entries(REVIEW_PALETTE)) {
      const chip = document.createElement('span');
      chip.className = 'review-chip';
      chip.style.background = visual.color;
      chip.textContent = `${visual.icon} ${name} ${counts[name]}`;
      chip.title = REVIEW_RULES[name];
      chip.setAttribute('aria-label', `${name}: ${counts[name]}. ${REVIEW_RULES[name]}`);
      chip.setAttribute('aria-disabled', counts[name] ? 'false' : 'true');
      reviewLegend.appendChild(chip);
    }
    boardReview.textContent = `Review accuracy · White ${score('w')} · Black ${score('b')}` +
      (current ? ` · ${current.review.category} ${REVIEW_PALETTE[current.review.category].icon}` : '') +
      (botGamePage() && engineMode === 'maia' ? ' · evaluation paused' : '');
    boardReview.style.borderColor = current ? REVIEW_PALETTE[current.review.category].color : '#59708a';
    alignBoardReview();
    if (categoryArrowsForBoard().length || reviewMoveForBoard()) {
      drawArrows();
      publishStreamState();
    }
  }
  function startPostgameResearch() {
    if (researchJob) return;
    if (engineMode !== 'stockfish') { researchNoteEl.textContent = 'Select Precision style to run the fixed-depth move review.'; return; }
    if (!engineReady || !worker) { researchNoteEl.textContent = 'Precision search must finish loading first.'; return; }
    const pgn = panel.querySelector('#maia-web-pgn').value.trim();
    const side = panel.querySelector('#maia-web-research-side').value;
    const sText = panel.querySelector('#maia-web-s').value.trim();
    const cText = panel.querySelector('#maia-web-c').value.trim();
    if (Boolean(sText) !== Boolean(cText)) {
      researchNoteEl.textContent = 'Enter both fitted s and c, or leave both blank for scaled-loss export.';
      return;
    }
    const s = sText ? Number(sText) : null, c = cText ? Number(cText) : null;
    if (sText && (!(s > 0) || !(c > 0))) {
      researchNoteEl.textContent = 'Fitted s and c must both be positive.';
      return;
    }
    const parsed = new ChessClass();
    try {
      if (!parsed.load_pgn(pgn)) throw new Error('PGN could not be parsed.');
      const history = parsed.history({verbose: true});
      while (parsed.undo()) { /* Return to the PGN's starting FEN, if one was supplied. */ }
      const replay = new ChessClass(parsed.fen());
      const positions = [];
      for (const move of history) {
        if (side === 'both' || replay.turn() === side) positions.push({
          fen: replay.fen(), side: replay.turn(), played: `${move.from}${move.to}${move.promotion || ''}`,
          legal: replay.moves({verbose: true}).map(candidate =>
            `${candidate.from}${candidate.to}${candidate.promotion || ''}`)
        });
        replay.move({from: move.from, to: move.to, promotion: move.promotion || 'q'});
      }
      if (!positions.length) throw new Error('PGN has no moves for the selected side.');
      researchResult = null;
      showResearchResult = true;
      researchJob = {positions, results: [], index: 0, active: null, side, s, c, cancelled: false};
      renderReview();
      panel.querySelector('#maia-web-research-run').disabled = true;
      panel.querySelector('#maia-web-research-cancel').disabled = false;
      panel.querySelector('#maia-web-research-download').disabled = true;
      pendingSearch = null;
      lastFen = '';
      if (activeSearch) { activeSearch.stale = true; worker.postMessage('stop'); }
      else beginPostgamePosition();
    } catch (error) { researchNoteEl.textContent = `Research setup failed: ${error.message}`; }
  }
  function beginPostgamePosition() {
    if (!researchJob || researchJob.active || activeSearch || !worker) return;
    if (researchJob.cancelled || researchJob.index >= researchJob.positions.length) {
      finishPostgameResearch();
      return;
    }
    const position = researchJob.positions[researchJob.index];
    researchJob.active = {position, scores: new Map()};
    researchNoteEl.textContent = `Fixed depth ${RESEARCH_DEPTH}: position ${researchJob.index + 1}/${researchJob.positions.length}, ${position.legal.length} legal moves…`;
    worker.postMessage('setoption name UCI_LimitStrength value false');
    worker.postMessage('setoption name Skill Level value 20');
    worker.postMessage(`setoption name MultiPV value ${position.legal.length}`);
    worker.postMessage(`position fen ${position.fen}`);
    worker.postMessage(`go depth ${RESEARCH_DEPTH}`);
  }
  function postgameEngineLine(line) {
    const active = researchJob?.active;
    if (!active) return false;
    if (line.startsWith('info ')) {
      if (researchJob.cancelled || /\b(?:upperbound|lowerbound)\b/.test(line)) return true;
      const foundDepth = /\bdepth (\d+)/.exec(line);
      const score = /\bscore (cp|mate) (-?\d+)/.exec(line);
      const pv = /\bpv ([a-h][1-8][a-h][1-8][qrbn]?)/.exec(line);
      if (foundDepth && score && pv && active.position.legal.includes(pv[1])) {
        const previous = active.scores.get(pv[1]);
        const found = {uci: pv[1], depth: Number(foundDepth[1]),
          cp: score[1] === 'cp' ? Number(score[2]) : null,
          mate: score[1] === 'mate' ? Number(score[2]) : null};
        if (!previous || found.depth >= previous.depth) active.scores.set(pv[1], found);
      }
      return true;
    }
    if (!line.startsWith('bestmove ')) return false;
    if (!researchJob.cancelled) {
      const moves = active.position.legal.map(uci => active.scores.get(uci) || {uci, depth: 0, cp: null, mate: null});
      const complete = moves.every(move => move.depth >= RESEARCH_DEPTH);
      const centipawnsOnly = moves.every(move => Number.isFinite(move.cp));
      const sorted = centipawnsOnly ? [...moves].sort((a, b) => b.cp - a.cp) : moves;
      const result = {fen: active.position.fen, side: active.position.side, played: active.position.played,
        legalCount: active.position.legal.length, complete, moves: sorted,
        reason: !complete ? 'Missing full-depth evaluation for one or more moves' :
          !centipawnsOnly ? 'Mate scores cannot be converted to pawn values without a stated rule' : null};
      if (complete && centipawnsOnly) {
        const pawnValues = sorted.map(move => move.cp / 100);
        result.scaledLosses = pawnValues.map(value => scaledValue(pawnValues[0]) - scaledValue(value));
        result.moves.forEach((move, index) => { move.delta = result.scaledLosses[index]; });
        if (researchJob.s !== null) {
          try {
            const law = moveLaw(pawnValues, researchJob.s, researchJob.c);
            result.moves.forEach((move, index) => {
              move.weight = law.weights[index];
              move.probability = law.probabilities[index];
            });
            result.normalizationResidual = law.residual;
          } catch (error) { result.reason = `Move law unavailable: ${error.message}`; }
        }
      }
      result.review = classifyReviewedMove(result);
      researchJob.results.push(result);
      renderReview();
      researchJob.index++;
    }
    researchJob.active = null;
    beginPostgamePosition();
    return true;
  }
  function finishPostgameResearch() {
    if (!researchJob) return;
    const job = researchJob;
    researchJob = null;
    if (worker && engineReady) worker.postMessage('setoption name MultiPV value 1');
    panel.querySelector('#maia-web-research-run').disabled = false;
    panel.querySelector('#maia-web-research-cancel').disabled = true;
    if (job.cancelled) researchNoteEl.textContent = 'Post-game research cancelled.';
    else {
      researchResult = {
        engine: 'stockfish@19.0.1 full single-threaded WASM', depth: RESEARCH_DEPTH,
        multipv: 'all legal moves per position', side: job.side,
        calibration: job.s === null ? null : {s: job.s, c: job.c, source: 'user supplied; not verified'},
        eProcess: null,
        eProcessReason: 'Requires fitted joint alternative q, two-regime clock density, rating corridor and held-out calibration.',
        positions: job.results,
        review: {formula: 'Mean of 100 * exp(-centipawn loss / 150) over fully evaluated moves',
          thresholdsCp: {Best: 10, Excellent: 35, Good: 80, Inaccuracy: 160, Mistake: 300},
          summary: reviewSummary(job.results),
          unsupported: ['Brilliant: requires validated sacrifice analysis', 'Book: requires an opening book']}
      };
      panel.querySelector('#maia-web-research-download').disabled = false;
      researchNoteEl.textContent = `Reviewed ${job.results.length} positions at fixed depth ${RESEARCH_DEPTH}. Scores are this project's evaluation-loss metric, not Chess.com accuracy. Brilliant and Book require additional evidence. E_N remains unavailable without calibration.`;
    }
    renderReview();
    lastFen = '';
    scan();
  }

  function configureStockfishStrength() {
    if (!worker) return;
    const nativeRating = stockfishElo >= STOCKFISH_NATIVE_MIN_ELO;
    worker.postMessage(`setoption name UCI_LimitStrength value ${nativeRating}`);
    if (nativeRating) worker.postMessage(`setoption name UCI_Elo value ${stockfishElo}`);
  }
  function beginSearch() {
    if (engineMode !== 'stockfish' || !engineReady || activeSearch || !pendingSearch || !worker || researchJob) return;
    activeSearch = {...pendingSearch,
      depth: stockfishElo < STOCKFISH_NATIVE_MIN_ELO ? LICHESS_FIT_DEPTH : pendingSearch.depth,
      stale: false, evaluation: null, reachedDepth: 0,
      lines: new Map(), categoryDepth: 0,
      multipv: multiArrowPage() ? game.moves().length : 1,
      legal: new Set(game.moves({verbose: true}).map(move => `${move.from}${move.to}${move.promotion || ''}`))};
    pendingSearch = null;
    configureStockfishStrength();
    worker.postMessage(`setoption name MultiPV value ${activeSearch.multipv}`);
    worker.postMessage(`position fen ${activeSearch.fen}`);
    worker.postMessage(`go depth ${activeSearch.depth}`);
    setStatus(`Stockfish 19 · analyzing depth ${activeSearch.depth}…`);
  }
  function requestAnalysis(fen) {
    if (engineMode !== 'stockfish' || !engineReady || !game || researchJob || fen === lastFen) return;
    clearTimeout(autoPlayTimer);
    autoPlayToken++;
    showStockfishAutoPlan(null);
    liveCategoryByFen.delete(fen);
    if (!game.moves().length) {
      lastFen = fen;
      setStatus('No legal moves in this position.');
      return;
    }
    lastFen = fen;
    pendingSearch = {fen, depth};
    if (activeSearch) {
      if (!activeSearch.stale) {
        activeSearch.stale = true;
        worker.postMessage('stop');
      }
    } else beginSearch();
  }
  function refreshLiveCategories(search) {
    if (!multiArrowPage() || search.multipv < 2 || search.lines.size !== search.multipv) return;
    const lines = [...search.lines.values()];
    const commonDepth = Math.min(...lines.map(move => move.depth));
    if (commonDepth < 4 || commonDepth <= search.categoryDepth ||
        !lines.every(move => Number.isFinite(move.evaluation?.cp)) ||
        new Set(lines.map(move => move.uci)).size !== search.multipv) return;
    search.categoryDepth = commonDepth;
    const moves = lines.map(move => ({uci: move.uci, cp: move.evaluation.cp, depth: move.depth}))
      .sort((a, b) => b.cp - a.cp);
    liveCategoryByFen.delete(search.fen);
    liveCategoryByFen.set(search.fen, {fen: search.fen, complete: true,
      legalCount: search.multipv, depth: commonDepth, moves});
    if (liveCategoryByFen.size > 32) liveCategoryByFen.delete(liveCategoryByFen.keys().next().value);
    drawArrows();
    publishStreamState();
  }
  function engineLine(line) {
    if (engineMode !== 'stockfish') return;
    if (line === 'uciok') {
      worker.postMessage('setoption name Hash value 32');
      worker.postMessage('setoption name MultiPV value 1');
      worker.postMessage('setoption name Skill Level value 20');
      configureStockfishStrength();
      worker.postMessage('setoption name UCI_ShowWDL value true');
      worker.postMessage('isready');
      return;
    }
    if (line === 'readyok') {
      engineStarting = false;
      engineReady = true;
      engineError = '';
      if (wasmBlobUrl) { URL.revokeObjectURL(wasmBlobUrl); wasmBlobUrl = ''; }
      setStatus(`Stockfish 19 ready${engineCached ? ' (saved engine)' : ''}. Scanning board…`);
      scan();
      return;
    }
    if (postgameEngineLine(line)) return;
    if (line.startsWith('info ') && activeSearch && !activeSearch.stale && game?.fen() === activeSearch.fen) {
      const score = /\bscore (cp|mate) (-?\d+)/.exec(line);
      if (!score || /\b(?:upperbound|lowerbound)\b/.test(line)) return;
      const wdl = /\bwdl (\d+) (\d+) (\d+)/.exec(line);
      const foundDepth = /\bdepth (\d+)/.exec(line);
      const reachedDepth = foundDepth ? Number(foundDepth[1]) : 0;
      const rank = Number(/\bmultipv (\d+)/.exec(line)?.[1] || 1);
      const pv = /\bpv ([a-h][1-8][a-h][1-8][qrbn]?)/.exec(line)?.[1];
      const evaluation = {cp: score[1] === 'cp' ? Number(score[2]) : null,
        mate: score[1] === 'mate' ? Number(score[2]) : null,
        wdl: wdl ? wdl.slice(1).map(Number) : null};
      if (rank >= 1 && rank <= activeSearch.multipv && pv && activeSearch.legal.has(pv)) {
        const previous = activeSearch.lines.get(rank);
        if (!previous || reachedDepth >= previous.depth)
          activeSearch.lines.set(rank, {uci: pv, depth: reachedDepth, evaluation});
        refreshLiveCategories(activeSearch);
      }
      if (rank !== 1) return;
      if (reachedDepth < activeSearch.reachedDepth) return;
      activeSearch.reachedDepth = reachedDepth;
      activeSearch.evaluation = evaluation;
      showValue(activeSearch.evaluation, game.turn() === 'b');
      setStatus(`Stockfish 19 · depth ${reachedDepth}/${activeSearch.depth} · ${game.turn() === 'b' ? 'Black' : 'White'} to move`);
      publishStreamState();
      return;
    }
    if (!line.startsWith('bestmove ') || !activeSearch) return;
    const finished = activeSearch;
    activeSearch = null;
    if (!finished.stale && !pendingSearch && game?.fen() === finished.fen) {
      const limitedBest = /^bestmove ([a-h][1-8][a-h][1-8][qrbn]?)/.exec(line)?.[1];
      const rootBest = finished.lines.get(1);
      const best = rootBest?.uci || limitedBest;
      const bestEvaluation = rootBest?.evaluation || finished.evaluation;
      const legal = game.moves({verbose: true}).some(move =>
        `${move.from}${move.to}${move.promotion || ''}` === best);
      if (best && legal) {
        const candidates = [{uci: best, rank: 1, evaluation: bestEvaluation}];
        if (multiArrowPage()) for (let rank = 2; rank <= Math.min(MAX_BOARD_ARROWS, finished.multipv); rank++) {
          const alternative = finished.lines.get(rank);
          if (alternative?.depth < finished.reachedDepth || !alternative ||
              candidates.some(move => move.uci === alternative.uci)) continue;
          candidates.push({...alternative, rank});
        }
        const bestCp = bestEvaluation?.cp;
        shownMoves = candidates.map((candidate, index) => {
          const loss = Number.isFinite(bestCp) && Number.isFinite(candidate.evaluation?.cp)
            ? Math.max(0, bestCp - candidate.evaluation.cp) : null;
          const category = index === 0 ? 'Best' : loss === null ? null :
            qualityFromLoss(loss, bestCp, candidate.evaluation.cp, false).category;
          const visual = category ? REVIEW_PALETTE[category] : null;
          return {uci: candidate.uci, label: engineScoreLabel(candidate.evaluation),
            metric: category ? `${category} · engine score` : 'Engine score', rank: index + 1,
            color: multiArrowPage() ? visual?.color || TOP_MOVE_COLORS[index] || '#9ebcda' : undefined,
            icon: multiArrowPage() ? visual?.icon : undefined,
            category,
            opacity: Math.max(0.42, 1 - index * 0.07)};
        });
        movesEl.replaceChildren();
        for (const move of shownMoves) {
          const item = document.createElement('li');
          item.textContent = `${move.uci} · ${move.metric} ${move.label || 'score unavailable'}`;
          if (move.color) item.style.color = move.color;
          movesEl.appendChild(item);
        }
        showValue(bestEvaluation, game.turn() === 'b');
        if (botGamePage() && Number.isFinite(bestEvaluation?.cp)) {
          if (livePending?.postFen === finished.fen && livePending.side !== game.turn()) {
            const lossCp = livePending.played === livePending.best ? 0 :
              Math.max(0, livePending.bestCp + bestEvaluation.cp);
            const playedCp = livePending.bestCp - lossCp;
            liveReview.push({fen: livePending.fen, postFen: finished.fen,
              side: livePending.side, played: livePending.played,
              review: {...qualityFromLoss(lossCp, livePending.bestCp, playedCp,
                livePending.played === livePending.best), depth: Math.min(livePending.depth,
                finished.reachedDepth || finished.depth)}});
            livePending = null;
          }
          lastSearchResult = {fen: finished.fen, cp: bestEvaluation.cp, best,
            depth: finished.reachedDepth || finished.depth};
          renderReview();
        }
        const plan = chooseStockfishAutoMove(finished.fen, limitedBest, best, finished.lines);
        showStockfishAutoPlan(plan);
        drawArrows();
        maybeAutoPlay(finished.fen, plan.uci);
        setStatus(`Stockfish 19 · depth ${finished.reachedDepth || finished.depth} · ${game.turn() === 'b' ? 'Black' : 'White'} to move`);
      } else {
        clearPrediction();
        setStatus(best === undefined ? 'No legal moves.' : 'Stockfish returned an invalid move. Rescanning…');
      }
      publishStreamState();
    }
    if (researchJob) beginPostgamePosition();
    else beginSearch();
  }
  function downloadAsset(url, onProgress, signal) {
    if (signal?.aborted) return Promise.reject(new Error('Download cancelled'));
    if (typeof GM_xmlhttpRequest !== 'function') {
      return fetch(url, {signal}).then(response => {
        if (!response.ok) throw new Error(`HTTP ${response.status} while downloading ${url}`);
        return response.blob();
      });
    }
    return new Promise((resolve, reject) => {
      let request;
      let settled = false;
      const finish = (callback, value) => {
        if (settled) return;
        settled = true;
        signal?.removeEventListener('abort', abort);
        callback(value);
      };
      const abort = () => {
        try { request?.abort?.(); } catch { /* The request may already have ended. */ }
        finish(reject, new Error('Download cancelled'));
      };
      signal?.addEventListener('abort', abort, {once: true});
      request = GM_xmlhttpRequest({
        method: 'GET', url, responseType: 'blob',
        onprogress: event => onProgress?.(event.loaded, event.total),
        onload: response => response.status >= 200 && response.status < 300 && response.response
          ? finish(resolve, response.response)
          : finish(reject, new Error(`HTTP ${response.status} while downloading ${url}`)),
        onerror: () => finish(reject, new Error(`Network error while downloading ${url}`)),
        ontimeout: () => finish(reject, new Error(`Timed out while downloading ${url}`)),
        onabort: () => finish(reject, new Error('Download cancelled'))
      });
      if (signal?.aborted) abort();
    });
  }
  function openEngineCache() {
    return new Promise((resolve, reject) => {
      if (!('indexedDB' in window)) { reject(new Error('IndexedDB unavailable')); return; }
      const request = indexedDB.open(ENGINE_CACHE, 1);
      request.onupgradeneeded = () => request.result.createObjectStore('assets');
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => reject(request.error || new Error('IndexedDB open failed'));
      request.onblocked = () => reject(new Error('IndexedDB upgrade blocked'));
    });
  }
  async function cachedAsset(url) {
    try {
      const db = await openEngineCache();
      return await new Promise((resolve, reject) => {
        const request = db.transaction('assets', 'readonly').objectStore('assets').get(url);
        request.onsuccess = () => { db.close(); resolve(request.result instanceof Blob && request.result.size ? request.result : null); };
        request.onerror = () => { db.close(); reject(request.error); };
      });
    } catch {
      cacheAvailable = false;
      return null;
    }
  }
  async function saveEngineAsset(url, blob) {
    if (!cacheAvailable) return;
    try {
      const db = await openEngineCache();
      await new Promise((resolve, reject) => {
        const transaction = db.transaction('assets', 'readwrite');
        transaction.objectStore('assets').put(blob, url);
        transaction.oncomplete = resolve;
        transaction.onerror = () => reject(transaction.error);
        transaction.onabort = () => reject(transaction.error);
      });
      db.close();
    } catch {
      cacheAvailable = false; // Private mode or storage quota: run the downloaded engine anyway.
    }
  }
  async function loadEngineAsset(url, label, onProgress) {
    const saved = await cachedAsset(url);
    if (saved) return {blob: saved, cached: true};
    if (engineMode === 'stockfish') setStatus(`Downloading Stockfish 19 ${label}…`);
    const blob = await downloadAsset(url, onProgress);
    if (engineMode === 'stockfish') setStatus(`Saving Stockfish 19 ${label} for future visits…`);
    await saveEngineAsset(url, blob);
    return {blob, cached: false};
  }
  function stopStockfishEngine() {
    engineGeneration++;
    worker?.terminate();
    worker = null;
    if (workerUrl) URL.revokeObjectURL(workerUrl);
    if (wasmBlobUrl) URL.revokeObjectURL(wasmBlobUrl);
    workerUrl = wasmBlobUrl = '';
    engineReady = engineStarting = false;
    activeSearch = pendingSearch = null;
  }
  async function startEngine() {
    if (engineMode !== 'stockfish' || engineStarting || engineReady) return;
    const generation = ++engineGeneration;
    if (worker) worker.terminate();
    if (workerUrl) URL.revokeObjectURL(workerUrl);
    if (wasmBlobUrl) URL.revokeObjectURL(wasmBlobUrl);
    worker = null;
    workerUrl = wasmBlobUrl = '';
    engineReady = false;
    engineStarting = true;
    engineError = '';
    engineCached = false;
    activeSearch = pendingSearch = null;
    lastFen = '';
    setStatus('Checking saved Stockfish 19 engine…');
    try {
      const scriptAsset = await loadEngineAsset(ENGINE_SCRIPT, 'script');
      if (generation !== engineGeneration || engineMode !== 'stockfish') return;
      const wasmAsset = await loadEngineAsset(ENGINE_WASM, 'WASM', (loaded, total) => {
        if (generation !== engineGeneration || engineMode !== 'stockfish') return;
        const progress = Number.isFinite(total) && total > 0 && loaded <= total
          ? `${Math.min(100, Math.floor(100 * loaded / total))}%`
          : `${(Math.max(0, loaded) / 1e6).toFixed(1)} MB`;
        setStatus(`Downloading Stockfish 19 WASM: ${progress}`);
      });
      if (generation !== engineGeneration || engineMode !== 'stockfish') return;
      engineCached = scriptAsset.cached && wasmAsset.cached;
      setStatus(engineCached ? 'Loading saved Stockfish 19 engine…' : 'Starting Stockfish 19 engine…');
      workerUrl = URL.createObjectURL(new Blob([scriptAsset.blob], {type: 'text/javascript'}));
      wasmBlobUrl = URL.createObjectURL(new Blob([wasmAsset.blob], {type: 'application/wasm'}));
      // The Stockfish worker accepts a WASM URL in its own URL fragment.
      worker = new Worker(`${workerUrl}#${encodeURIComponent(wasmBlobUrl)}`);
      worker.onmessage = event => {
        if (generation !== engineGeneration || engineMode !== 'stockfish') return;
        for (const line of String(event.data).split(/\r?\n/)) {
          if (line === 'info WillOutputEngineDownloadProgress') {
            const channel = new MessageChannel();
            channel.port1.onmessage = progress => {
              if (engineReady) { channel.port1.close(); return; }
              const percent = Math.min(100, Math.round(100 * (progress.data?.percent || 0)));
              setStatus(`Loading Stockfish 19 WASM: ${percent}%`);
              if (percent >= 100) channel.port1.close();
            };
            worker.postMessage({progressPort: channel.port2}, [channel.port2]);
          } else if (line) engineLine(line.trim());
        }
      };
      worker.onerror = event => {
        if (generation !== engineGeneration || engineMode !== 'stockfish') return;
        engineStarting = engineReady = false;
        engineError = `Stockfish 19 failed to load: ${event.message || 'worker error'}`;
        setStatus(engineError);
        worker?.terminate();
        worker = null;
        if (workerUrl) URL.revokeObjectURL(workerUrl);
        if (wasmBlobUrl) URL.revokeObjectURL(wasmBlobUrl);
        workerUrl = wasmBlobUrl = '';
        if (researchJob) {
          researchJob.cancelled = true;
          finishPostgameResearch();
          researchNoteEl.textContent = engineError;
        }
      };
      worker.postMessage('setoption name CanOutputEngineDownloadProgress');
      worker.postMessage('uci');
    } catch (error) {
      if (generation !== engineGeneration || engineMode !== 'stockfish') return;
      engineStarting = engineReady = false;
      engineError = `Stockfish 19 failed to start: ${error.message}`;
      setStatus(engineError);
      if (workerUrl) URL.revokeObjectURL(workerUrl);
      if (wasmBlobUrl) URL.revokeObjectURL(wasmBlobUrl);
      workerUrl = wasmBlobUrl = '';
    }
  }

  function showValue(evaluation, blackToMove) {
    if (!evaluation) {
      shownValue = null;
      valueLabels.forEach((label, index) => { label.textContent = `${['White win', 'Draw', 'Black win'][index]} —`; });
      valueSegments.forEach(segment => { segment.style.width = '0%'; });
      panel.querySelector('#maia-web-value-bar').setAttribute('aria-label', 'Win probabilities unavailable');
      return;
    }
    let win, draw, loss;
    const wdl = evaluation.wdl;
    const total = Array.isArray(wdl) && wdl.length === 3 &&
      wdl.every(value => Number.isFinite(value) && value >= 0) ? wdl.reduce((sum, value) => sum + value, 0) : 0;
    if (total > 0) {
      [win, draw, loss] = wdl.map(value => 100 * value / total);
    } else if (Number.isFinite(evaluation.mate)) {
      [win, draw, loss] = evaluation.mate > 0 ? [100, 0, 0] : [0, 0, 100];
    } else {
      shownValue = null;
      valueLabels.forEach((label, index) => { label.textContent = `${['White win', 'Draw', 'Black win'][index]} —`; });
      valueSegments.forEach(segment => { segment.style.width = '0%'; });
      panel.querySelector('#maia-web-value-bar').setAttribute('aria-label', 'Win probabilities unavailable');
      return;
    }
    const percentages = blackToMove ? [loss, draw, win] : [win, draw, loss];
    shownValue = percentages;
    valueLabels.forEach((label, index) => { label.textContent = `${['White win', 'Draw', 'Black win'][index]} ${percentages[index].toFixed(1)}%`; });
    valueSegments.forEach((segment, index) => { segment.style.width = `${percentages[index]}%`; });
    panel.querySelector('#maia-web-value-bar').setAttribute('aria-label', `Estimated: white win ${percentages[0].toFixed(1)}%, draw ${percentages[1].toFixed(1)}%, black win ${percentages[2].toFixed(1)}%`);
  }
  function publishStreamState() {
    if (!streamerMode || !streamChannel) return;
    const entries = reviewEntries();
    const totals = reviewSummary(entries);
    const top = game?.turn() === autoSide() ? shownMoves[0] : null;
    const state = {type: 'state', status: statusEl.textContent, opening: openingName,
      fen: game?.fen() || '', blackView: board ? isBlackView() : lastBoardOrientation,
      skin: captureBoardSkin(),
      engineMode, depth: stockfishElo < STOCKFISH_NATIVE_MIN_ELO ? LICHESS_FIT_DEPTH : depth,
      stockfishElo, stockfishCycle: stockfishAutoPlan?.fen === game?.fen()
        ? stockfishAutoPlan : null, maiaRating, autoPlay, autoNextBot, study: studyReviewPage(),
      moves: top ? [{uci: top.uci,
        label: engineMode === 'maia' ? `p ${top.label}` : top.label,
        metric: engineMode === 'maia' ? 'Move probability' : top.metric,
        color: STRONGEST_COLOR, icon: null,
        opacity: 1, rank: 1, category: null}] : [],
      recent: null,
      review: studyReviewPage() && entries.some(item => item.review) ? {
        white: totals.w.count ? totals.w.sum / totals.w.count : null,
        black: totals.b.count ? totals.b.sum / totals.b.count : null} : null,
      value: shownValue ? [...shownValue] : null};
    const signature = JSON.stringify(state);
    if (signature === lastStreamSignature) return;
    lastStreamSignature = signature;
    streamChannel.postMessage(state);
  }
  function stopStreamerMode() {
    if (!streamerMode) return;
    streamerMode = false;
    saveSetting('streamer', 'false');
    try { localStorage.setItem('stockfish-streamer-active', 'false'); }
    catch { /* Private browsing may disable storage. */ }
    lastStreamSignature = '';
    try { streamChannel?.close(); popupChannel?.close(); }
    catch { /* The popup may already be closed. */ }
    streamChannel = popupChannel = null;
    if (streamPopup && !streamPopup.closed) streamPopup.close();
    streamPopup = null;
    panel.style.display = '';
    panel.querySelector('#maia-web-streamer').textContent = 'Streamer Mode: OFF';
    renderReview();
    if (!arrow.isConnected) document.documentElement.appendChild(arrow);
    drawArrows();
  }
  function startStreamerMode() {
    if (streamerMode) return;
    if (typeof BroadcastChannel !== 'function') {
      setStatus('This browser does not support BroadcastChannel.');
      return;
    }
    const popup = window.open('', 'stockfish-streamer-popup', 'popup,width=340,height=640');
    if (!popup) { setStatus('Allow popups for Chess.com, then try Streamer Mode again.'); return; }
    try {
      popup.document.open();
      popup.document.write(`<!doctype html><html><head><meta charset="utf-8"><title>Board Studio Streamer View</title>
        <style>body{margin:0;background:#121c28;color:#f6f8fb;font:14px/1.5 system-ui,-apple-system,sans-serif}
        main{padding:16px}h1{margin:0 0 14px;font-size:18px}.row{display:flex;align-items:center;gap:8px;margin:10px 0}
        button{background:#33485d;color:#fff;border:1px solid #708296;border-radius:6px;padding:7px;font:inherit;cursor:pointer}
        #status{color:#c6d5e4;min-height:40px;margin:12px 0}#opening{color:#a9dbc2;margin:6px 0}
        ol{padding-left:24px;font:16px/1.8 ui-monospace,monospace;min-height:88px}
        #labels{display:flex;justify-content:space-between;font-size:11px;gap:4px}
        #bar{display:flex;height:16px;border:1px solid #708296;border-radius:6px;overflow:hidden;background:#33485d}
        #bar span{min-width:0;height:100%}#white{background:#f5f5ed}#draw{background:#cfb951}#black{background:#242b35}
        #mini-board{position:relative;display:grid;grid-template-columns:repeat(8,1fr);width:240px;height:240px;
          margin:10px auto;border:2px solid #708296;box-sizing:content-box}
        #mini-board .square{display:flex;align-items:center;justify-content:center;font:27px/1 'Segoe UI Symbol',serif}
        #mini-board .light{background:#eeeed2}#mini-board .dark{background:#769656}
        #mini-board .white-piece{color:#fff;text-shadow:0 1px 2px #111,1px 0 #111,-1px 0 #111}
        #mini-board .black-piece{color:#182018;text-shadow:0 1px 1px #fff9}
        #mini-arrow{position:absolute;inset:0;width:100%;height:100%;pointer-events:none;overflow:visible}
        </style></head><body><main><h1>${studyReviewPage() ? 'Board Studio' : engineMode === 'maia' ? 'Maia 79M' : 'Stockfish 19'}</h1><div id="status">Connecting…</div>
        <div id="depth">Depth: 11</div><div id="stockfish-elo"></div><div id="cycle"></div><div id="opening">Opening: —</div><div id="review" hidden></div><div id="mini-board" aria-label="Current chess position"><svg id="mini-arrow" viewBox="0 0 100 100" aria-hidden="true"></svg></div>
        <ol id="moves"></ol><div id="labels"><span>White win —</span><span>Draw —</span><span>Black win —</span></div>
        <div id="bar"><span id="white"></span><span id="draw"></span><span id="black"></span></div>
        <div class="row"><button id="human">${studyReviewPage() ? 'Human style' : 'Enable human moves'}: ${engineMode === 'maia' ? 'ON' : 'OFF'}</button></div>
        <div class="row"><button id="auto">Auto-play: ${autoPlay ? 'ON' : 'OFF'}</button></div>
        <div class="row"><button id="next">Auto next bot game: ${autoNextBot ? 'ON' : 'OFF'}</button></div>
        <div class="row"><button id="off">Streamer Mode: ON · Turn off</button></div></main></body></html>`);
      popup.document.close();
      const miniBoard = popup.document.getElementById('mini-board');
      const miniArrow = popup.document.getElementById('mini-arrow');
      for (let row = 0; row < 8; row++) for (let col = 0; col < 8; col++) {
        const cell = popup.document.createElement('div');
        cell.className = `square ${(row + col) % 2 ? 'dark' : 'light'}`;
        cell.appendChild(popup.document.createElement('span'));
        miniBoard.insertBefore(cell, miniArrow);
      }
      const channelName = `stockfish-streamer-${crypto.randomUUID?.() || Date.now()}`;
      streamChannel = new BroadcastChannel(channelName);
      popupChannel = new popup.BroadcastChannel(channelName);
      streamChannel.onmessage = event => {
        if (event.data?.type === 'off') stopStreamerMode();
        if (event.data?.type === 'engine-toggle') humanButton.click();
        if (event.data?.type === 'auto-toggle') autoButton.click();
        if (event.data?.type === 'next-toggle') nextButton.click();
      };
      popupChannel.onmessage = event => {
        if (event.data?.type !== 'state' || popup.closed) return;
        const state = event.data;
        popup.document.querySelector('h1').textContent = state.study ? 'Board Studio' :
          state.engineMode === 'maia' ? 'Maia 79M · Human moves' : 'Stockfish 19';
        popup.document.getElementById('human').textContent = `${state.study ? 'Human style' : 'Enable human moves'}: ${state.engineMode === 'maia' ? 'ON' : 'OFF'}`;
        popup.document.getElementById('auto').textContent = `Auto-play: ${state.autoPlay ? 'ON' : 'OFF'}`;
        popup.document.getElementById('next').textContent = `Auto next bot game: ${state.autoNextBot ? 'ON' : 'OFF'}`;
        popup.document.getElementById('status').textContent = state.status;
        popup.document.getElementById('depth').textContent = state.engineMode === 'maia'
          ? `${state.study ? 'Human rating' : 'Maia rating'}: ${state.maiaRating} · single pass` : `Depth: ${state.depth}`;
        popup.document.getElementById('stockfish-elo').textContent = state.engineMode === 'stockfish'
          ? state.stockfishElo < STOCKFISH_NATIVE_MIN_ELO
            ? `Lichess 5+0 sample rating: ${state.stockfishElo} · experimental`
            : `Stockfish target Elo: ${state.stockfishElo}` : '';
        popup.document.getElementById('cycle').textContent = state.engineMode === 'stockfish' && state.stockfishCycle &&
          (state.autoPlay || state.stockfishCycle.slot === null)
          ? state.stockfishCycle.slot === null
            ? `${state.stockfishCycle.kind} · ${state.stockfishCycle.uci}`
            : `Auto cycle ${state.stockfishCycle.slot}/6 · ${state.stockfishCycle.kind} · ${state.stockfishCycle.uci}` : '';
        popup.document.getElementById('opening').textContent = `Opening: ${state.opening || '—'}`;
        const reviewLine = popup.document.getElementById('review');
        reviewLine.hidden = !state.review;
        const formatReview = value => value === null ? '—' : `${value.toFixed(1)}%`;
        reviewLine.textContent = state.review ? `Review accuracy · White ${formatReview(state.review.white)} · Black ${formatReview(state.review.black)}` : '';
        renderMiniBoard(popup.document, state.fen, state.blackView, state.moves, state.skin, state.recent);
        const list = popup.document.getElementById('moves');
        list.replaceChildren();
        for (const move of state.moves.slice(0, 1)) {
          const item = popup.document.createElement('li');
          item.textContent = move.label ? `${move.uci} · ${move.metric || 'Score'} ${move.label}` :
            `${move.uci} · WDL unavailable`;
          if (move.color) {
            item.style.color = state.engineMode === 'maia' && !move.category ? '#e5efff' : move.color;
            item.style.borderLeft = `3px solid ${move.color}`;
            item.style.paddingLeft = '6px';
          }
          list.appendChild(item);
        }
        const labels = popup.document.querySelectorAll('#labels span');
        const segments = ['white', 'draw', 'black'].map(id => popup.document.getElementById(id));
        labels.forEach((label, index) => {
          label.textContent = `${['White win', 'Draw', 'Black win'][index]} ${state.value ? `${state.value[index].toFixed(1)}%` : '—'}`;
          segments[index].style.width = state.value ? `${state.value[index]}%` : '0%';
        });
      };
      popup.document.getElementById('human').addEventListener('click', () => popupChannel.postMessage({type: 'engine-toggle'}));
      popup.document.getElementById('auto').addEventListener('click', () => popupChannel.postMessage({type: 'auto-toggle'}));
      popup.document.getElementById('next').addEventListener('click', () => popupChannel.postMessage({type: 'next-toggle'}));
      popup.document.getElementById('off').addEventListener('click', () => popupChannel.postMessage({type: 'off'}));
      streamPopup = popup;
      streamerMode = true;
      boardReview.hidden = true;
      saveSetting('streamer', 'true');
      try { localStorage.setItem('stockfish-streamer-active', 'true'); }
      catch { /* Private browsing may disable storage. */ }
      arrow.replaceChildren();
      arrow.style.display = 'none';
      arrow.remove();
      panel.querySelector('#maia-web-streamer').textContent = 'Streamer Mode: ON';
      panel.style.display = 'none';
      publishStreamState();
      popup.focus();
    } catch (error) {
      if (streamerMode) stopStreamerMode();
      else {
        try { streamChannel?.close(); popupChannel?.close(); popup.close(); }
        catch { /* Keep the main panel usable if popup setup fails. */ }
        streamChannel = popupChannel = null;
      }
      setStatus(`Streamer Mode failed: ${error.message}`);
    }
  }
  function syncEngineUi() {
    const maia = engineMode === 'maia';
    const jb18 = engineMode === 'jb18';
    const study = studyReviewPage();
    humanButton.textContent = jb18 ? 'Engine: JB-18' : `${study ? 'Human style' : 'Enable human moves'}: ${maia ? 'ON' : 'OFF'}`;
    humanButton.title = 'Switch between Stockfish 19, Maia 3, and JerichBrylle-18';
    autoButton.textContent = `Auto-play: ${autoPlay ? 'ON' : 'OFF'}`;
    autoSideEl.setAttribute('aria-label', 'Your side for arrows and auto-play');
    nextButton.textContent = `Auto next bot game: ${autoNextBot ? 'ON' : 'OFF'}`;
    panel.querySelector('#maia-web-auto-row').hidden = false;
    panel.querySelector('#maia-web-next-row').hidden = false;
    panel.querySelector('#maia-web-head span').textContent = study ? 'Board Studio' :
      jb18 ? 'JerichBrylle-18' : maia ? 'Maia 79M · Human moves' : 'Stockfish 19';
    panel.querySelector('#maia-web-stockfish-settings').hidden = maia || jb18;
    panel.querySelector('#maia-web-stockfish-elo-row').hidden = maia || jb18;
    panel.querySelector('#maia-web-stockfish-strength').hidden = maia || jb18;
    stockfishCycleEl.hidden = maia || jb18 || !stockfishAutoPlan ||
      (stockfishAutoPlan.slot !== null && !autoPlay);
    panel.querySelector('#maia-web-maia-settings').hidden = !maia;
    panel.querySelector('#maia-web-maia-note').hidden = !maia;
    panel.querySelector('#maia-web-maia-settings label').textContent = study ? 'Human rating' : 'Maia rating';
    panel.querySelector('#maia-web-maia-note').textContent = study ?
      'Probability model · one pass; no search depth' : 'Maia 79M · one prediction pass; no search depth';
    const fitted = stockfishElo < STOCKFISH_NATIVE_MIN_ELO;
    depthEl.disabled = (!maia && !jb18) ? fitted : true;
    depthEl.min = fitted ? String(LICHESS_FIT_DEPTH) : '10';
    depthEl.value = String(fitted ? LICHESS_FIT_DEPTH : depth);
    depthLabelEl.textContent = String(fitted ? LICHESS_FIT_DEPTH : depth);
    panel.querySelector('#maia-web-stockfish-elo-row label').textContent = fitted
      ? 'Lichess rating' : 'Target Elo';
    panel.querySelector('#maia-web-stockfish-strength').textContent = stockfishElo < STOCKFISH_NATIVE_MIN_ELO
      ? 'Lichess 5+0 sample · Stockfish 19 depth 6 · experimental, not Chess.com Elo'
      : `Native UCI_Elo ${stockfishElo} · six-move cycle overrides some choices`;
    panel.querySelector('#maia-web-retry').textContent = jb18 ? 'Retry JB-18' : maia ? (study ? 'Load model' : 'Load Maia') : 'Retry analysis';
    publishStreamState();
  }
  humanButton.addEventListener('click', () => {
    if (researchJob) { setStatus('Finish or cancel post-game research before switching engines.'); return; }
    const nextMode = engineMode === 'stockfish' ? 'maia' : engineMode === 'maia' ? 'jb18' : 'stockfish';
    const prevMode = engineMode;
    engineMode = nextMode;
    saveSetting('engine', engineMode);
    maiaGeneration++;
    if (prevMode === 'stockfish' || prevMode === 'jb18') stopStockfishEngine();
    if (prevMode === 'maia') {
      maiaDownloadController?.abort();
      maiaDownloadController = null;
      const session = maiaSession;
      maiaSession = null;
      const running = maiaRun;
      const loading = maiaLoading;
      Promise.allSettled([running, loading]).then(() => session?.release?.())
        .catch(error => console.warn('[Maia] Session release failed:', error));
    }
    livePending = null;
    lastSearchResult = null;
    autoPlayedFen = '';
    jb18LastFen = '';
    jb18SearchActive = false;
    clearPrediction();
    syncEngineUi();
    if (nextMode === 'maia') void loadMaia();
    else if (nextMode === 'jb18') { void jb18LoadBooks(); void startJB18Engine(); }
    else { setStatus('Switching to Stockfish 19…'); startEngine().then(() => scan()); }
  });
  ratingEl.addEventListener('input', () => {
    maiaRating = Math.max(600, Math.min(2600, Number(ratingEl.value) || 2600));
    saveSetting('maia-rating', maiaRating);
    ratingLabelEl.textContent = String(maiaRating);
    if (engineMode === 'maia') { autoPlayedFen = ''; clearPrediction(); scan(); }
    publishStreamState();
  });
  panel.querySelector('#maia-web-retry').addEventListener('click', () => {
    if (engineMode === 'jb18') { jb18LastFen = ''; void jb18LoadBooks(); void startJB18Engine(); }
    else if (engineMode === 'maia') void loadMaia();
    else startEngine();
  });
  autoButton.addEventListener('click', () => {
    autoPlay = !autoPlay;
    saveSetting('maia-autoplay', autoPlay);
    syncEngineUi();
    clearTimeout(autoPlayTimer);
    autoPlayToken++;
    autoPlayedFen = '';
    maybeStartNextBotGame();
    if (autoPlay && game && currentAutoMove()) maybeAutoPlay(game.fen(), currentAutoMove());
  });
  nextButton.addEventListener('click', () => {
    autoNextBot = !autoNextBot;
    saveSetting('maia-auto-next-bot', autoNextBot);
    syncEngineUi();
    maybeStartNextBotGame();
  });
  autoSideEl.addEventListener('change', () => {
    saveSetting('maia-auto-side', autoSideEl.value);
    clearTimeout(autoPlayTimer);
    autoPlayToken++;
    autoPlayedFen = '';
    drawArrows();
    publishStreamState();
    if (autoPlay && game && currentAutoMove()) maybeAutoPlay(game.fen(), currentAutoMove());
  });
  panel.querySelector('#maia-web-research-run').addEventListener('click', startPostgameResearch);
  panel.querySelector('#maia-web-research-cancel').addEventListener('click', () => {
    if (!researchJob) return;
    researchJob.cancelled = true;
    researchNoteEl.textContent = 'Stopping post-game research…';
    if (researchJob.active) worker?.postMessage('stop');
    else if (!activeSearch) finishPostgameResearch();
  });
  panel.querySelector('#maia-web-research-download').addEventListener('click', () => {
    if (!researchResult) return;
    const url = URL.createObjectURL(new Blob([JSON.stringify(researchResult, null, 2)], {type: 'application/json'}));
    const link = document.createElement('a');
    link.href = url;
    link.download = 'stockfish19-postgame-research.json';
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });
  depthEl.addEventListener('input', () => {
    depth = Math.max(10, Math.min(25, Number(depthEl.value) || 11));
    saveSetting('stockfish-depth', depth);
    depthLabelEl.textContent = String(depth);
    if (engineMode === 'stockfish') {
      autoPlayedFen = '';
      lastFen = '';
      if (game) requestAnalysis(game.fen());
    }
    publishStreamState();
  });
  stockfishEloEl.addEventListener('input', () => {
    stockfishEloLabelEl.textContent = String(stockfishEloEl.value);
  });
  stockfishEloEl.addEventListener('change', () => {
    stockfishElo = Math.max(600, Math.min(STOCKFISH_MAX_ELO,
      Number(stockfishEloEl.value) || STOCKFISH_MAX_ELO));
    saveSetting('stockfish-elo', stockfishElo);
    stockfishEloLabelEl.textContent = String(stockfishElo);
    clearTimeout(autoPlayTimer);
    autoPlayToken++;
    autoPlayedFen = '';
    showStockfishAutoPlan(null);
    syncEngineUi();
    if (engineMode === 'stockfish') {
      lastFen = '';
      if (game) requestAnalysis(game.fen());
    }
  });
  panel.querySelector('#maia-web-rescan').addEventListener('click', () => {
    game = null; lastBoard = ''; clearPrediction(); scan();
  });
  panel.querySelector('#maia-web-flip').addEventListener('click', () => {
    flipOverride = !flipOverride;
    saveSetting('flip', flipOverride);
    drawArrows();
    autoPlayedFen = '';
    if (autoPlay && game && currentAutoMove()) maybeAutoPlay(game.fen(), currentAutoMove());
  });
  panel.querySelector('#maia-web-streamer').addEventListener('click', () => {
    if (streamerMode) stopStreamerMode();
    else startStreamerMode();
  });
  panel.querySelector('#maia-web-use-fen').addEventListener('click', () => {
    if (!board) { setStatus('Open a Chess.com board first.'); return; }
    const placement = piecesFrom(board);
    const loaded = tryLoadFen(panel.querySelector('#maia-web-paste').value, placement);
    if (!loaded) { setStatus('FEN is invalid or its pieces do not match the board.'); return; }
    game = loaded; lastBoard = placement; clearPrediction(); scan();
  });

  const header = panel.querySelector('#maia-web-head');
  let drag = null;
  header.addEventListener('pointerdown', e => {
    const r = panel.getBoundingClientRect();
    drag = {dx: e.clientX - r.left, dy: e.clientY - r.top};
    header.setPointerCapture(e.pointerId);
  });
  header.addEventListener('pointermove', e => {
    if (!drag) return;
    panel.style.left = `${Math.max(0, Math.min(innerWidth - panel.offsetWidth, e.clientX - drag.dx))}px`;
    panel.style.top = `${Math.max(0, Math.min(innerHeight - header.offsetHeight, e.clientY - drag.dy))}px`;
    panel.style.right = 'auto';
  });
  header.addEventListener('pointerup', () => { drag = null; });
  header.addEventListener('pointercancel', () => { drag = null; });

  new MutationObserver(mutations => {
    if (mutations.some(m => {
      const el = m.target.nodeType === 1 ? m.target : m.target.parentElement;
      return el && !el.closest('#maia-web-panel, #maia-web-arrow, #maia-web-board-review');
    })) scheduleScan();
  }).observe(document.documentElement, {
    subtree: true, childList: true, characterData: true, attributes: true,
    attributeFilter: ['class', 'style', 'data-square', 'data-fen', 'data-orientation', 'aria-hidden']
  });
  addEventListener('resize', keepArrowAligned);
  addEventListener('scroll', keepArrowAligned, true);
  addEventListener('pageshow', scheduleScan);
  addEventListener('popstate', scheduleScan);
  document.addEventListener('visibilitychange', () => { if (!document.hidden) scheduleScan(); });
  setInterval(() => { if (streamerMode && streamPopup?.closed) stopStreamerMode(); }, 500);
  setInterval(scan, 300);
  depthEl.value = String(depth);
  depthLabelEl.textContent = String(depth);
  stockfishEloEl.value = String(stockfishElo);
  stockfishEloLabelEl.textContent = String(stockfishElo);
  ratingEl.value = String(maiaRating);
  ratingLabelEl.textContent = String(maiaRating);
  const savedAutoSide = readSetting('maia-auto-side');
  autoSideEl.value = ['bottom', 'w', 'b'].includes(savedAutoSide) ? savedAutoSide : 'bottom';
  syncEngineUi();
  scan();
  if (engineMode === 'jb18') { void jb18LoadBooks(); void startJB18Engine(); }
  else if (engineMode === 'maia') void loadMaia();
  else startEngine();
  try {
    const savedSharedStreamer = readSetting('streamer');
    const savedStreamerState = localStorage.getItem('stockfish-streamer-active');
    if (savedSharedStreamer === 'true' || (savedSharedStreamer === null &&
        (savedStreamerState === 'true' ||
          (savedStreamerState === null && localStorage.getItem('maia-streamer-active') === 'true'))))
      setTimeout(startStreamerMode, 400);
  } catch { /* Keep manual mode available when storage is disabled. */ }
})();
