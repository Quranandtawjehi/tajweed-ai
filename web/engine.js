/* Tajweed AI engine — runs fully on the phone.
 * Same method as engine/tajweed.py + engine/checker.py:
 *  layer 1: Quran phonetic model (ONNX) -> CTC forced alignment -> word anchors
 *  layer 2: optimal segmentation of the ayah into its known sounds
 *           (MFCC change + loudness/vowel-colour penalties + duration priors)
 *  checker: compare with the reference reciter in the reader's own harakah unit
 */
(function (root) {
  const SR = 16000, HOP = 80, STEP = HOP / SR;

  // ---------------------------------------------------------------- utils
  const median = a => { const b = Float64Array.from(a).sort(); const n = b.length; return n ? (n % 2 ? b[(n - 1) / 2] : (b[n / 2 - 1] + b[n / 2]) / 2) : NaN; };
  const percentile = (a, p) => { const b = Float64Array.from(a).sort(); if (!b.length) return NaN; const k = (b.length - 1) * p / 100, f = Math.floor(k), c = Math.min(b.length - 1, f + 1); return b[f] + (b[c] - b[f]) * (k - f); };
  const relu = x => x > 0 ? x : 0;

  function prepare(y) {               // peak-normalise like the Python loader
    let m = 0; for (const v of y) m = Math.max(m, Math.abs(v));
    const out = new Float32Array(y.length); const g = m > 0 ? 0.9 / m : 1;
    for (let i = 0; i < y.length; i++) out[i] = y[i] * g;
    return out;
  }

  // ---------------------------------------------------------- layer 1: CTC
  async function logits(session, ort, y) {
    let mu = 0; for (const v of y) mu += v; mu /= y.length;
    let va = 0; for (const v of y) va += (v - mu) ** 2; va /= y.length;
    const sd = Math.sqrt(va + 1e-7), x = new Float32Array(y.length);
    for (let i = 0; i < y.length; i++) x[i] = (y[i] - mu) / sd;
    const out = await session.run({ input_values: new ort.Tensor("float32", x, [1, x.length]) });
    const L = out.logits, [, T, V] = L.dims, d = L.data, lp = new Float32Array(T * V);
    for (let t = 0; t < T; t++) {
      let mx = -1e30; for (let v = 0; v < V; v++) mx = Math.max(mx, d[t * V + v]);
      let s = 0; for (let v = 0; v < V; v++) s += Math.exp(d[t * V + v] - mx);
      const ls = mx + Math.log(s); for (let v = 0; v < V; v++) lp[t * V + v] = d[t * V + v] - ls;
    }
    return { lp, T, V };
  }

  function ctcWordStarts({ lp, T, V }, wordsTr, vocab, nSamples) {
    const BL = vocab["[PAD]"], tok = [], wid = [];
    wordsTr.forEach((w, wi) => { for (const ch of w) if (ch in vocab) { tok.push(vocab[ch]); wid.push(wi); } });
    const ext = [BL]; for (const t of tok) ext.push(t, BL);
    const S = ext.length, NEG = -1e9;
    let D = new Float64Array(S).fill(NEG); const B = new Int8Array(T * S);
    D[0] = lp[ext[0]]; D[1] = lp[ext[1]];
    for (let t = 1; t < T; t++) {
      const N = new Float64Array(S).fill(NEG);
      for (let s = 0; s < S; s++) {
        let best = D[s], a = 0;
        if (s >= 1 && D[s - 1] > best) { best = D[s - 1]; a = 1; }
        if (s >= 2 && ext[s] !== BL && ext[s] !== ext[s - 2] && D[s - 2] > best) { best = D[s - 2]; a = 2; }
        N[s] = best + lp[t * V + ext[s]]; B[t * S + s] = a;
      }
      D = N;
    }
    let s = D[S - 1] > D[S - 2] ? S - 1 : S - 2; const first = {}, frame = nSamples / SR / T;
    for (let t = T - 1; t >= 0; t--) { if (s % 2 === 1) first[wid[(s - 1) / 2]] = t * frame; s -= B[t * S + s]; }
    return wordsTr.map((_, i) => (i in first ? first[i] : null));
  }

  // ------------------------------------------------------ features (MFCC)
  const NFFT = 400, NMEL = 40;
  let tables = null;
  function getTables() {
    if (tables) return tables;
    const nb = NFFT / 2 + 1, cos = new Float32Array(nb * NFFT), sin = new Float32Array(nb * NFFT), win = new Float32Array(NFFT);
    for (let n = 0; n < NFFT; n++) win[n] = 0.5 - 0.5 * Math.cos(2 * Math.PI * n / NFFT);
    for (let k = 0; k < nb; k++) for (let n = 0; n < NFFT; n++) { cos[k * NFFT + n] = Math.cos(2 * Math.PI * k * n / NFFT); sin[k * NFFT + n] = Math.sin(2 * Math.PI * k * n / NFFT); }
    const hz2mel = f => 2595 * Math.log10(1 + f / 700), mel2hz = m => 700 * (10 ** (m / 2595) - 1);
    const mpts = []; for (let i = 0; i < NMEL + 2; i++) mpts.push(mel2hz(hz2mel(0) + (hz2mel(SR / 2) - hz2mel(0)) * i / (NMEL + 1)));
    const fb = new Float32Array(NMEL * nb);
    for (let m = 0; m < NMEL; m++) for (let k = 0; k < nb; k++) {
      const f = k * SR / NFFT, l = mpts[m], c = mpts[m + 1], r = mpts[m + 2];
      fb[m * nb + k] = Math.max(0, Math.min((f - l) / (c - l), (r - f) / (r - c))) * 2 / (r - l);
    }
    const dct = new Float32Array(13 * NMEL);
    for (let i = 0; i < 13; i++) for (let m = 0; m < NMEL; m++) dct[i * NMEL + m] = Math.cos(Math.PI * i * (m + 0.5) / NMEL) * Math.sqrt((i === 0 ? 1 : 2) / NMEL);
    return (tables = { nb, cos, sin, win, fb, dct });
  }

  function feats(y) {
    const { nb, cos, sin, win, fb, dct } = getTables();
    const pad = NFFT / 2, n = y.length, T = 1 + Math.floor(n / HOP);
    const at = i => { if (i < 0) i = -i; if (i >= n) i = 2 * n - 2 - i; return y[Math.max(0, Math.min(n - 1, i))]; };
    const D = 13, X = new Float32Array(T * D), E = new Float32Array(T), fr = new Float32Array(NFFT), pw = new Float32Array(nb), mel = new Float32Array(NMEL);
    for (let t = 0; t < T; t++) {
      const st = t * HOP - pad; let e = 0;
      for (let k = 0; k < NFFT; k++) { const v = at(st + k); e += v * v; fr[k] = v * win[k]; }
      E[t] = 20 * Math.log10(Math.sqrt(e / NFFT) + 1e-6);
      for (let k = 0; k < nb; k++) { let re = 0, im = 0; const o = k * NFFT; for (let q = 0; q < NFFT; q++) { re += fr[q] * cos[o + q]; im -= fr[q] * sin[o + q]; } pw[k] = re * re + im * im; }
      for (let m = 0; m < NMEL; m++) { let s = 0; const o = m * nb; for (let k = 0; k < nb; k++) s += fb[o + k] * pw[k]; mel[m] = 10 * Math.log10(Math.max(s, 1e-10)); }
      for (let i = 1; i < 13; i++) { let s = 0; for (let m = 0; m < NMEL; m++) s += dct[i * NMEL + m] * mel[m]; X[t * D + i - 1] = s; }
      X[t * D + 12] = E[t];
    }
    for (let d = 0; d < D; d++) {            // standardise each dimension
      let mu = 0; for (let t = 0; t < T; t++) mu += X[t * D + d]; mu /= T;
      let v = 0; for (let t = 0; t < T; t++) v += (X[t * D + d] - mu) ** 2; const sd = Math.sqrt(v / T) + 1e-9;
      for (let t = 0; t < T; t++) X[t * D + d] = (X[t * D + d] - mu) / sd;
    }
    return { X, E, T, D };
  }

  // -------------------------------------------- formants (LPC, 0..1 scale)
  function lpcRoots(a) {                     // Durand–Kerner on 1 + a1 z^-1 + ... (as polynomial in z)
    const p = a.length - 1; let re = [], im = [];
    for (let i = 0; i < p; i++) { const ang = 2 * Math.PI * i / p + 0.4; re.push(0.9 * Math.cos(ang)); im.push(0.9 * Math.sin(ang)); }
    const ev = (zr, zi) => { let r = 1, ii = 0; for (let k = 1; k <= p; k++) { const nr = r * zr - ii * zi + a[k], ni = r * zi + ii * zr; r = nr; ii = ni; } return [r, ii]; };
    for (let it = 0; it < 60; it++) {
      for (let i = 0; i < p; i++) {
        let [nr, ni] = ev(re[i], im[i]); let dr = 1, di = 0;
        for (let j = 0; j < p; j++) if (j !== i) { const xr = re[i] - re[j], xi = im[i] - im[j]; const tr = dr * xr - di * xi; di = dr * xi + di * xr; dr = tr; }
        const den = dr * dr + di * di + 1e-30; re[i] -= (nr * dr + ni * di) / den; im[i] -= (ni * dr - nr * di) / den;
      }
    }
    return re.map((r, i) => [r, im[i]]);
  }

  function formants(y, T) {
    // resample to 11 kHz (formants up to 5.5 kHz), pre-emphasis, LPC order 10, 25 ms windows
    const sr2 = 11025, ratio = SR / sr2, n2 = Math.floor(y.length / ratio), z = new Float32Array(n2);
    for (let i = 0; i < n2; i++) { const x = i * ratio, k = Math.floor(x), f = x - k; z[i] = (y[k] || 0) * (1 - f) + (y[k + 1] || 0) * f; }
    for (let i = n2 - 1; i > 0; i--) z[i] -= 0.94 * z[i - 1];
    const W = Math.round(0.025 * sr2), P = 10, F1 = new Float32Array(T).fill(NaN), F2 = new Float32Array(T).fill(NaN), fr = new Float32Array(W);
    for (let t = 0; t < T; t++) {
      const c = Math.round((t * STEP + STEP / 2) * sr2), st = c - (W >> 1); let en = 0;
      for (let k = 0; k < W; k++) { const v = z[st + k] || 0; fr[k] = v * (0.54 - 0.46 * Math.cos(2 * Math.PI * k / (W - 1))); en += fr[k] * fr[k]; }
      if (en < 1e-7) continue;
      const r = new Float64Array(P + 1); for (let l = 0; l <= P; l++) { let s = 0; for (let k = l; k < W; k++) s += fr[k] * fr[k - l]; r[l] = s; }
      const a = new Float64Array(P + 1); a[0] = 1; let err = r[0];
      for (let i = 1; i <= P; i++) { let acc = r[i]; for (let j = 1; j < i; j++) acc += a[j] * r[i - j]; const k = -acc / err; const an = a.slice(); for (let j = 1; j < i; j++) an[j] = a[j] + k * a[i - j]; an[i] = k; a.set(an); err *= 1 - k * k; if (err <= 0) break; }
      const fs = [];
      for (const [zr, zi] of lpcRoots(Array.from(a))) {
        if (zi <= 0) continue; const f = Math.atan2(zi, zr) * sr2 / (2 * Math.PI), bw = -Math.log(Math.hypot(zr, zi)) * sr2 / Math.PI;
        if (f > 90 && f < 5400 && bw < 500) fs.push(f);
      }
      fs.sort((p, q) => p - q); if (fs.length >= 2) { F1[t] = fs[0]; F2[t] = fs[1]; }
    }
    return [F1, F2];
  }

  function formantRel(y, T, E) {
    const [F1, F2] = formants(y, T), pk = percentile(E, 99), out = [];
    for (const F of [F1, F2]) {
      const ok = []; for (let t = 0; t < T; t++) if (!isNaN(F[t]) && E[t] > pk - 25) ok.push(F[t]);
      const lo = percentile(ok, 10), hi = percentile(ok, 90), rel = new Float32Array(T);
      for (let t = 0; t < T; t++) rel[t] = isNaN(F[t]) ? 0.5 : Math.max(-0.5, Math.min(1.5, (F[t] - lo) / (hi - lo + 1e-9)));
      out.push(rel);
    }
    return out;
  }

  // ------------------------------------------------- layer 2: segmentation
  function phoneGroups(ayah) {
    const out = [];
    ayah.forEach((w, wi) => w.phones.forEach((p, k) => {
      const [sym, cls, tag] = p, last = out[out.length - 1];
      if (last && last.w === wi && last.sym === sym && cls !== "VV") { last.n += 1; if (tag) last.tag += "|" + tag; }
      else out.push({ w: wi, word: w.word, sym, cls, tag, n: 1, first: k === 0 });
    }));
    return out;
  }

  function expected(g, h) {
    if (g.cls === "VV") return g.tag.startsWith("tabii") ? [2 * h, 0.6] : [8 * h, 1.0];
    if (g.cls === "V") return [h, 0.35];
    return [0.6 * h * g.n, 0.5];
  }

  function cumsum(arr) { const c = new Float64Array(arr.length + 1); for (let i = 0; i < arr.length; i++) c[i + 1] = c[i] + arr[i]; return c; }

  function segmentAyah(F, k0, k1, G, anchors, h, f1, f2, pk) {
    const D = F.D, T = k1 - k0, K = G.length;
    const c1 = new Float64Array((T + 1) * D), c2 = new Float64Array(T + 1);
    for (let t = 0; t < T; t++) { let q = 0; for (let d = 0; d < D; d++) { const v = F.X[(k0 + t) * D + d]; c1[(t + 1) * D + d] = c1[t * D + d] + v; q += v * v; } c2[t + 1] = c2[t] + q; }
    const r = new Float32Array(T); for (let t = 0; t < T; t++) r[t] = F.E[k0 + t] - pk;
    const pen = {
      S: cumsum(r.map(v => relu(v + 18) / 2)), V: cumsum(r.map(v => relu(-v - 20) / 2)),
      N: cumsum(r.map(v => relu(v + 9) / 2)), L: cumsum(r.map(v => relu(v + 5) / 2.5)),
    }; pen.VV = pen.V;
    const F1 = f1.subarray(k0, k1), F2 = f2.subarray(k0, k1);
    const vp = {
      ii: cumsum(F2.map(v => relu(0.6 - v) * 4)), aa: cumsum(F1.map(v => relu(0.45 - v) * 4)), uu: cumsum(F2.map(v => relu(v - 0.35) * 4)),
      i: cumsum(F2.map(v => relu(0.45 - v) * 2)), a: cumsum(F1.map(v => relu(0.3 - v) * 2)), u: cumsum(F2.map(v => relu(v - 0.45) * 2)),
    };
    const INF = 1e18; let prev = new Float64Array(T + 1).fill(INF); prev[0] = 0;
    const back = [];
    for (let k = 1; k <= K; k++) {
      const g = G[k - 1], [muS, sd] = expected(g, h), mu = muS / STEP, mn = g.cls === "VV" ? 6 : 2;
      const mx = g.cls === "VV" ? 1600 : g.cls === "V" ? 120 : 160;
      const cur = new Float64Array(T + 1).fill(INF), bk = new Int32Array(T + 1);
      const pc = pen[g.cls], vk = (g.cls === "V" || g.cls === "VV") ? vp[g.sym] : null;
      const anc = g.first && anchors[g.w] != null ? anchors[g.w] : null;
      for (let t = mn; t <= T; t++) {
        let best = INF, bs = 0;
        for (let s = Math.max(0, t - mx); s <= t - mn; s++) {
          if (prev[s] >= INF) continue;
          const n = t - s; let q = 0;
          for (let d = 0; d < D; d++) { const m = c1[t * D + d] - c1[s * D + d]; q += m * m; }
          let cost = (c2[t] - c2[s]) - q / n;
          const lr = Math.log(n / mu); cost += 4 * lr * lr / (2 * sd * sd);
          if (pc) cost += 3 * (pc[t] - pc[s]);
          if (vk) cost += 3 * (vk[t] - vk[s]);
          if (anc != null) cost += 0.6 * Math.abs(s - anc);
          const v = prev[s] + cost; if (v < best) { best = v; bs = s; }
        }
        cur[t] = best; bk[t] = bs;
      }
      back.push(bk); prev = cur;
    }
    const cuts = [T]; let t = T;
    for (let k = K - 1; k >= 0; k--) { t = back[k][t]; cuts.push(t); }
    return cuts.reverse();
  }

  async function analyzeAyah(ctx, y, ai) {
    const F = feats(y), pk = percentile(F.E, 99);
    let k0 = 0, k1 = F.T; while (k0 < F.T && F.E[k0] <= pk - 32) k0++; while (k1 > k0 && F.E[k1 - 1] <= pk - 32) k1--;
    const lg = await logits(ctx.session, ctx.ort, y);
    const starts = ctcWordStarts(lg, ctx.data.translit[ai], ctx.data.vocab, y.length);
    const anchors = starts.map(s => (s == null ? null : Math.floor(s / STEP) - k0));
    const G = phoneGroups(ctx.data.ayat[ai]);
    const [f1, f2] = formantRel(y, F.T, F.E);
    let h = 0.14, cuts;
    for (let pass = 0; pass < 2; pass++) {
      cuts = segmentAyah(F, k0, k1, G, anchors, h, f1, f2, pk);
      const tab = []; G.forEach((g, i) => { if (g.tag.startsWith("tabii")) tab.push((cuts[i + 1] - cuts[i]) * STEP); });
      if (tab.length) h = median(tab) / 2;
    }
    const sounds = G.map((g, i) => {
      const a = (k0 + cuts[i]) * STEP, b = (k0 + cuts[i + 1]) * STEP;
      return { word: g.word, w: g.w, phone: g.sym.repeat(g.n), n: g.n, cls: g.cls, tag: g.tag, start: a, end: b, ms: Math.round((b - a) * 1000) };
    });
    return { sounds, h, f2, F };
  }

  // ------------------------------------------------------------- checker
  const NAMES = { aa: "الألف", ii: "الياء", uu: "الواو" };
  function unit(sounds) { const sv = sounds.filter(s => s.cls === "V" && !s.tag.includes("dropped")).map(s => s.ms); return sv.length ? median(sv) : 120; }
  function vowelF2(sounds, f2) {
    return sounds.map(s => {
      if (s.cls !== "V" && s.cls !== "VV") return null;
      const a = Math.floor(s.start / STEP), b = Math.floor(s.end / STEP), m0 = a + Math.floor((b - a) / 4), m1 = Math.max(m0 + 1, b - Math.floor((b - a) / 4));
      return median(Array.from(f2.subarray(m0, m1)));
    });
  }

  async function check(ctx, yStudent, ai, refName, yRef) {
    const TOL = ctx.data.tol, ref = ctx.data.profiles[refName].ayat[ai].sounds;
    const st = await analyzeAyah(ctx, prepare(yStudent), ai);
    const S = st.sounds;
    if (S.length !== ref.length) return { error: "عدد الأصوات مختلف عن المرجع" };
    const us = unit(S), ur = unit(ref), f2s = vowelF2(S, st.f2);
    let f2r = ref.map(() => null);
    if (yRef) { const yr = prepare(yRef), Fr = feats(yr), [, rf2] = formantRel(yr, Fr.T, Fr.E); f2r = vowelF2(ref, rf2); }
    const out = [], r1 = x => Math.round(x * 10) / 10;
    const add = (word, rule, ok, msg, sv, rv, exp = false, refOk = true) =>
      out.push(refOk ? { word, rule, ok: !!ok, message: msg, student: sv, reference: rv, experimental: exp }
                     : { word, rule, ok: null, message: rule + ": لسا ما بينفحص بدقة بهالموضع", student: sv, reference: rv, experimental: exp });
    S.forEach((s, i) => {
      const r = ref[i], w = s.word, tag = s.tag, rs = s.ms / us, rr = r.ms / ur;
      if (s.cls === "VV") {
        const nm = NAMES[s.phone] || "المد";
        if (tag.startsWith("tabii")) {
          const ok = rs >= TOL.tabii_min && rs <= TOL.tabii_max, rok = rr >= TOL.tabii_min && rr <= TOL.tabii_max;
          add(w, "مد طبيعي", ok, `مد طبيعي ب${nm}: ` + (ok ? "ممتاز" : rs < TOL.tabii_min ? "قصّرته" : "طوّلته أكثر من حركتين"), r1(rs), r1(rr), false, rok);
        } else if (tag.startsWith("lazim")) {
          const ok = rs >= TOL.lazim_min;
          add(w, "مد لازم", ok, "مد لازم 6 حركات: " + (ok ? "ممتاز" : "قصّرته! لازم يكون 6 حركات كاملة"), r1(rs), r1(rr), false, rr >= TOL.lazim_min);
        } else if (tag.startsWith("arid")) {
          const ok = rs >= TOL.arid_min;
          add(w, "مد عارض للسكون", ok, "مد عارض للسكون: " + (ok ? "ممتاز" : "قصّرته عن حركتين"), r1(rs), r1(rr), false, rr >= TOL.arid_min);
        }
      }
      if (tag.includes("dropped")) { const ok = rs <= TOL.dropped_max; add(w, "حذف الألف لالتقاء الساكنين", ok, "الألف هون محذوفة بالوصل: " + (ok ? "صح، ما مددتها" : "مددتها! بالوصل ما بتنمد"), r1(rs), r1(rr), false, rr <= TOL.dropped_max); }
      if (tag.includes("leen") && tag.includes("no_madd")) { const ok = rs <= TOL.leen_max; add(w, "حرف لين", ok, "حرف لين بالوصل: " + (ok ? "صح" : "مددته! حرف اللين ما بينمد بالوصل"), r1(rs), r1(rr), false, rr <= TOL.leen_max); }
      if (s.n > 1 && s.cls !== "VV") {
        const ok = rs >= TOL.shadda_ratio * rr || rs >= 1.0;
        add(w, "تشديد", ok, "الحرف المشدد: " + (ok ? "واضح" : "ما أعطيته حقه من التشديد"), r1(rs), r1(rr));
      }
      if (tag.includes("istitalah")) { const ok = rs >= TOL.istitalah_ratio * rr; add(w, "استطالة الضاد", ok, "استطالة الضاد: " + (ok ? "ممتازة" : "قصيرة، أعطِ الضاد استطالتها"), r1(rs), r1(rr)); }
      if ((s.cls === "V" || s.cls === "VV") && i > 0 && f2s[i] != null && f2r[i] != null && !isNaN(f2s[i]) && !isNaN(f2r[i])) {
        const prev = S[i - 1].tag;
        if (/tafkheem|itbaq|istila/.test(prev)) { const ok = f2s[i] <= f2r[i] + TOL.f2_shift; add(w, "تفخيم", ok, "التفخيم: " + (ok ? "مضبوط" : "رققت حرف لازم يتفخم"), Math.round(f2s[i] * 100) / 100, Math.round(f2r[i] * 100) / 100, true); }
        else if (/tarqeeq/.test(prev)) { const ok = f2s[i] >= f2r[i] - TOL.f2_shift; add(w, "ترقيق", ok, "الترقيق: " + (ok ? "مضبوط" : "فخمت حرف لازم يترقق"), Math.round(f2s[i] * 100) / 100, Math.round(f2r[i] * 100) / 100, true); }
      }
    });
    const judged = out.filter(f => f.ok !== null), nOk = judged.filter(f => f.ok).length;
    return { score: Math.round(100 * nOk / Math.max(1, judged.length)), findings: out, unit_ms: Math.round(us), ref_unit_ms: Math.round(ur), sounds: S };
  }

  root.TajweedEngine = { SR, prepare, analyzeAyah, check, feats, ctcWordStarts, logits };
  if (typeof module !== "undefined") module.exports = root.TajweedEngine;
})(typeof window !== "undefined" ? window : globalThis);
