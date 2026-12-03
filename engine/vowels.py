"""
Layer 2 (hybrid): exact vowel / madd boundaries.

The CTC model (layer 1) tells us roughly WHERE each vowel letter is
(a spike inside the vowel).  Around that spike we find the vowel's real
onset and offset from the sound: a vowel is voiced, loud, and its
formants are stable; it ends where loudness drops or voicing stops.
"""
import json, sys
import numpy as np
import parselmouth
from fatiha_phonetic import AYAT

STEP = 0.005
VOW = set("aiuāīū")


def frame_feats(snd):
    T = snd.get_total_duration()
    ts = np.arange(0, T, STEP)
    it = snd.to_intensity(minimum_pitch=75, time_step=STEP)
    I = np.array([it.get_value(t) for t in ts])
    I = np.nan_to_num(I, nan=np.nanmin(I))
    p = snd.to_pitch_ac(time_step=STEP, pitch_floor=70, pitch_ceiling=500)
    V = np.array([0.0 if np.isnan(p.get_value_at_time(t)) else 1.0 for t in ts])
    # spectral balance: energy 1-4 kHz vs 50-500 Hz (dB).
    # Vowels keep strong upper formants; nasals (م ن) and laterals (ل) lose them.
    sg = snd.to_spectrogram(window_length=0.025, time_step=STEP, maximum_frequency=5000)
    P = sg.values
    fr = np.linspace(0, 5000, P.shape[0])
    st = np.array([sg.get_time_from_frame_number(k + 1) for k in range(P.shape[1])])
    hi_e = P[(fr >= 1000) & (fr <= 4000)].sum(0) + 1e-12
    lo_e = P[(fr >= 50) & (fr <= 500)].sum(0) + 1e-12
    tilt = np.interp(ts, st, 10 * np.log10(hi_e / lo_e))
    fm = snd.to_formant_burg(time_step=STEP, maximum_formant=5500)
    F1 = np.nan_to_num(np.array([fm.get_value_at_time(1, t) for t in ts]), nan=0.0)
    return ts, I, V, tilt, F1


def vowel_span(I, V, TL, lo, hi, spike, drop_db, tilt_db=7.0, F1=None, open_vowel=False):
    lo, hi = max(lo, 0), min(hi, len(I) - 1)
    if hi - lo < 3:
        return spike, spike + 1
    seg = I[lo:hi + 1]
    peak = np.max(seg)
    tl = TL[lo:hi + 1]
    s_rel0 = min(max(spike - lo, 0), len(tl) - 1)
    ref = np.median(tl[max(0, s_rel0 - 4):s_rel0 + 5])
    ok = (V[lo:hi + 1] > 0.5) & (seg >= peak - drop_db) & (tl >= ref - tilt_db)
    if open_vowel and F1 is not None:
        # ا is an open vowel (high F1); a following ل / ن / م closes it (F1 falls)
        f = F1[lo:hi + 1]
        fref = np.median(f[max(0, s_rel0 - 4):s_rel0 + 5])
        ok &= f >= 0.72 * fref
    # contiguous run containing (or nearest to) the spike
    idx = np.where(ok)[0]
    if len(idx) == 0:
        return spike, spike + 1
    s_rel = spike - lo
    near = idx[np.argmin(np.abs(idx - s_rel))]
    a = b = near
    while a - 1 >= 0 and ok[a - 1]:
        a -= 1
    while b + 1 < len(ok) and ok[b + 1]:
        b += 1
    return lo + a, lo + b + 1


def run(audio, ctc_json, out_json, drop_db=9.0):
    snd = parselmouth.Sound(audio).convert_to_mono()
    ts, I, V, TL, F1 = frame_feats(snd)
    ctc = json.load(open(ctc_json))
    words = [w for ay in AYAT for w in ay]
    ayah_of = [ai for ai, ay in enumerate(AYAT) for _ in ay]
    # CTC spike frame (5 ms units) per char, grouped by word
    by_w = {}
    for k, c in enumerate(ctc):
        by_w.setdefault(c["w"], []).append((k, c))
    spikes = [int(round(c["start"] / STEP)) for c in ctc]
    out = []
    for wi, (ar, ph) in enumerate(words):
        cv = [(k, c) for k, c in by_w[wi] if c["ch"] in VOW]
        av = [p for p in ph if p[1] in ("V", "VV")]
        # hamzat al-wasl not pronounced inside the ayah (e.g. ṣirāṭa l-ladhīna)
        if ph[0][0] != "ʔ" and len(cv) > len(av) and by_w[wi][0][1]["ch"] == "a":
            cv = cv[1:]
        for p, (k, c) in zip(av, cv):
            prev_sp = spikes[k - 1] if k > 0 else spikes[k] - 60
            next_sp = spikes[k + 1] if k + 1 < len(spikes) else spikes[k] + 400
            # long vowels at a waqf may run long: allow up to 3 s
            lo = prev_sp
            hi = min(next_sp + 20, spikes[k] + 600)
            a, b = vowel_span(I, V, TL, lo, hi, spikes[k], drop_db, 7.0, F1, p[0] in ('aa', 'a'))
            out.append(dict(ayah=ayah_of[wi], word=ar, phone=p[0], cls=p[1], tag=p[2],
                            start=round(a * STEP, 3), end=round(b * STEP, 3),
                            ms=round((b - a) * STEP * 1000)))
    shorts = [o["ms"] for o in out if o["cls"] == "V" and "dropped" not in o["tag"]
              and 30 <= o["ms"] <= 400]
    h = float(np.median(shorts))
    for o in out:
        o["harakat"] = round(o["ms"] / h, 2)
    json.dump({"harakah_ms": round(h, 1), "vowels": out}, open(out_json, "w"),
              ensure_ascii=False, indent=1)
    return out, h


if __name__ == "__main__":
    out, h = run(*sys.argv[1:4])
    print("harakah_ms", round(h, 1))
    for o in out:
        if o["cls"] == "VV" or "dropped" in o["tag"]:
            print(f'{o["word"]:<14} {o["phone"]:<3} {o["tag"]:<28} {o["ms"]:>5} ms = {o["harakat"]:4.1f} حركة')
