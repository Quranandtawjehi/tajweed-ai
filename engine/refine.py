"""
Layer 2: refine phone boundaries from the audio itself.

Input : audio + word times from the CTC model (layer 1)
Output: every phone of Al-Fatiha with start/end in ms

Method: explicit-duration segmental dynamic programming on 5 ms frames.
For each phone we score how well each frame fits its sound class
(vowel, nasal, liquid, fricative, stop, pharyngeal) from acoustic
features, add a duration prior (in harakat of this reciter), and keep
word boundaries close to what the CTC model found.
"""
import json, sys
import numpy as np
import parselmouth
from fatiha_phonetic import AYAT

STEP = 0.005  # 5 ms frames


def features(snd):
    t_end = snd.get_total_duration()
    times = np.arange(0, t_end, STEP)
    inten = snd.to_intensity(minimum_pitch=75, time_step=STEP)
    I = np.array([inten.get_value(t) if inten.get_value(t) == inten.get_value(t) else 0 for t in times])
    pitch = snd.to_pitch_ac(time_step=STEP, pitch_floor=70, pitch_ceiling=500, voicing_threshold=0.4)
    f0 = np.array([pitch.get_value_at_time(t) for t in times])
    V = np.nan_to_num(f0 * 0 + 1, nan=0.0)
    V = np.convolve(V, np.ones(3) / 3, mode="same")
    # spectral centroid & high-band ratio from a spectrogram
    sg = snd.to_spectrogram(window_length=0.02, time_step=STEP, maximum_frequency=8000)
    P = sg.values  # freq x time
    fr = np.linspace(0, 8000, P.shape[0])
    st = np.array([sg.get_time_from_frame_number(k + 1) for k in range(P.shape[1])])
    cen = (P * fr[:, None]).sum(0) / (P.sum(0) + 1e-12)
    hf = P[fr > 3000].sum(0) / (P.sum(0) + 1e-12)
    C = np.interp(times, st, cen)
    HF = np.interp(times, st, hf)
    return times, I, V, C, HF


def class_scores(I, V, C, HF, imax):
    r = I - imax  # dB relative to loudest part of the ayah
    clip = lambda x, lo, hi: np.clip(x, lo, hi)
    lowC = (C < 2200).astype(float)
    s = {}
    s["V"] = 2.0 * V + clip((r + 14) / 6, -2.5, 1.0) + 0.6 * lowC - 1.5 * HF
    s["VV"] = s["V"]
    s["N"] = 2.0 * V - np.abs(r + 15) / 6 + 0.8 * lowC - 2.0 * HF
    s["L"] = 2.0 * V - np.abs(r + 9) / 7 + 0.4 * lowC - 1.0 * HF
    s["Q"] = 1.5 * V - np.abs(r + 12) / 7
    s["FU"] = 2.0 * (1 - V) + 2.5 * HF - np.abs(r + 22) / 10
    s["FV"] = 1.0 * V + 1.5 * HF - np.abs(r + 16) / 8
    s["S"] = clip((-r - 18) / 6, -2.5, 1.5) + 0.8 * (1 - V)
    return s


def dur_prior(cls, tag, h):
    """mean (frames) and log-sd of the expected duration."""
    if cls == "VV":
        if tag.startswith("lazim"):
            m = 6 * h
        elif tag.startswith("arid"):
            m = 4 * h
        else:
            m = 2 * h
        sd = 0.55
    elif cls == "V":
        m, sd = h, 0.5
    else:
        m, sd = 0.7 * h, 0.6
    return m / STEP, sd


def segment(scores, phones, h, word_of, anchors, w_anchor=0.02):
    """phones: list of (cls, tag). Returns boundaries (frame indices)."""
    T = len(next(iter(scores.values())))
    N = len(phones)
    cum = {k: np.concatenate([[0], np.cumsum(v)]) for k, v in scores.items()}
    NEG = -1e18
    D = np.full((N + 1, T + 1), NEG)
    Bk = np.zeros((N + 1, T + 1), dtype=np.int32)
    D[0, 0] = 0
    for n, (cls, tag) in enumerate(phones):
        mu, sd = dur_prior(cls, tag, h)
        dmin, dmax = 2, int(min(T, mu * 4 + 20))
        ds = np.arange(dmin, dmax + 1)
        lpri = -((np.log(ds) - np.log(mu)) ** 2) / (2 * sd ** 2)
        cs = cum[cls]
        prev = D[n]
        for t in range(dmin, T + 1):
            dd = ds[ds <= t]
            starts = t - dd
            cand = prev[starts] + (cs[t] - cs[starts]) + lpri[: len(dd)] * 3.0
            # anchor: a word's first phone should start near the CTC word start
            if n in anchors:
                cand = cand - w_anchor * np.abs(starts - anchors[n])
            j = int(np.argmax(cand))
            D[n + 1, t] = cand[j]
            Bk[n + 1, t] = starts[j]
    b = [T]
    t = T
    for n in range(N, 0, -1):
        t = Bk[n, t]
        b.append(t)
    return b[::-1]


def run(audio, ctc_json, out_json):
    snd = parselmouth.Sound(audio).convert_to_mono()
    times, I, V, C, HF = features(snd)
    ctc = json.load(open(ctc_json))
    # CTC words are in the same order as AYAT words
    words = [w for ay in AYAT for w in ay]
    wtimes = {}
    for c in ctc:
        wtimes.setdefault(c["w"], [c["start"], c["end"]])
        wtimes[c["w"]][1] = c["end"]
    # reciter harakah from CTC short vowels (median), refined later
    sv = [c["ms"] for c in ctc if c["ch"] in "aiu" and 40 <= c["ms"] <= 250]
    h = float(np.median(sv)) / 1000
    result = []
    wi0 = 0
    for ai, ayah in enumerate(AYAT):
        w_ids = list(range(wi0, wi0 + len(ayah)))
        wi0 += len(ayah)
        t0 = max(0, wtimes[w_ids[0]][0] - 0.25)
        t1 = wtimes[w_ids[-1]][1] + 0.6
        k0, k1 = int(t0 / STEP), min(len(times), int(t1 / STEP))
        seg_I = I[k0:k1]
        imax = np.percentile(seg_I, 98)
        # trim silence at both ends
        loud = np.where(seg_I > imax - 30)[0]
        k0, k1 = k0 + loud[0], k0 + loud[-1] + 1
        sc = class_scores(I[k0:k1], V[k0:k1], C[k0:k1], HF[k0:k1], imax)
        phones, owner, anchors = [], [], {}
        for j, (ar, ph) in enumerate(ayah):
            anchors[len(phones)] = (wtimes[w_ids[j]][0] - k0 * STEP) / STEP
            for p in ph:
                phones.append((p[1], p[2]))
                owner.append((j, ar, p[0], p[1], p[2]))
        anchors[0] = 0
        b = segment(sc, phones, h, owner, anchors)
        for n, (j, ar, sym, cls, tag) in enumerate(owner):
            s, e = (k0 + b[n]) * STEP, (k0 + b[n + 1]) * STEP
            result.append(dict(ayah=ai, word=ar, phone=sym, cls=cls, tag=tag,
                               start=round(s, 3), end=round(e, 3), ms=round((e - s) * 1000)))
    # re-estimate harakah from refined short vowels inside words
    sv2 = [r["ms"] for r in result if r["cls"] == "V" and "dropped" not in r["tag"]]
    json.dump({"harakah_ms": round(float(np.median(sv2)), 1), "phones": result},
              open(out_json, "w"), ensure_ascii=False, indent=1)
    return result, float(np.median(sv2))


if __name__ == "__main__":
    res, h = run(sys.argv[1], sys.argv[2], sys.argv[3])
    print("harakah_ms", round(h, 1))
    for r in res:
        if r["cls"] == "VV" or "istitalah" in r["tag"] or "dropped" in r["tag"]:
            print(f'{r["word"]:<14} {r["phone"]:<3} {r["tag"]:<28} {r["ms"]:>5} ms  = {r["ms"]/h:4.1f} حركة')
