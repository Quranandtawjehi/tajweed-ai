"""
Layer 2: exact phone boundaries inside each word.

We know the word (from the CTC model, layer 1) and we know exactly which
sounds it contains (fatiha_phonetic.py).  So we split the word's audio into
exactly that many pieces, choosing the cut points where the spectrum
(MFCC) changes the most: optimal piecewise-constant segmentation by
dynamic programming.  No loudness thresholds to tune.
A doubled letter (shadda) is one segment; its length is checked later.
"""
import json, sys
import numpy as np
import librosa
from fatiha_phonetic import AYAT

SR, HOP = 16000, 80          # 5 ms frames
STEP = HOP / SR


def mfcc_feats(y):
    m = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=13, hop_length=HOP, n_fft=400, win_length=400)
    e = librosa.feature.rms(y=y, hop_length=HOP, frame_length=400)
    f = np.vstack([m[1:], 20 * np.log10(e + 1e-6)]).T      # drop c0, add log energy
    return (f - f.mean(0)) / (f.std(0) + 1e-9), 20 * np.log10(e[0] + 1e-6)


def groups(phones):
    """merge doubled letters (shadda) into one segment."""
    out = []
    for p in phones:
        if out and out[-1]["sym"] == p[0] and p[1] != "VV" and out[-1]["cls"] != "VV":
            out[-1]["n"] += 1
            out[-1]["tag"] += "|" + p[2] if p[2] else ""
        else:
            out.append(dict(sym=p[0], cls=p[1], tag=p[2], n=1))
    return out


def piecewise(X, K, minlen):
    """split X (T x d) into K contiguous segments minimising within-segment
    squared error.  minlen: list of minimum frames per segment."""
    T = len(X)
    c1 = np.vstack([np.zeros(X.shape[1]), np.cumsum(X, 0)])
    c2 = np.concatenate([[0], np.cumsum((X ** 2).sum(1))])

    def cost(s, t):  # vectorised over s
        n = (t - s)[:, None]
        mu = (c1[t] - c1[s]) / n
        return (c2[t] - c2[s]) - (n[:, 0] * (mu ** 2).sum(1))

    INF = 1e18
    D = np.full((K + 1, T + 1), INF)
    B = np.zeros((K + 1, T + 1), dtype=np.int32)
    D[0, 0] = 0
    for k in range(1, K + 1):
        ml = minlen[k - 1]
        for t in range(ml, T + 1):
            s = np.arange(0, t - ml + 1)
            v = D[k - 1, s] + cost(s, t)
            j = int(np.argmin(v))
            D[k, t], B[k, t] = v[j], s[j]
    cuts = [T]
    t = T
    for k in range(K, 0, -1):
        t = B[k, t]
        cuts.append(t)
    return cuts[::-1]


def run(audio, ctc_json, out_json):
    y, _ = librosa.load(audio, sr=SR, mono=True)
    X, E = mfcc_feats(y)
    ctc = json.load(open(ctc_json))
    words = [w for ay in AYAT for w in ay]
    ayah_of = [ai for ai, ay in enumerate(AYAT) for _ in ay]
    first_of_ayah = {sum(len(a) for a in AYAT[:i]) for i in range(len(AYAT))}
    last_of_ayah = {sum(len(a) for a in AYAT[:i + 1]) - 1 for i in range(len(AYAT))}
    span = {}
    for c in ctc:
        span.setdefault(c["w"], [c["start"], c["end"]])
        span[c["w"]][1] = c["end"]
    out = []
    for wi, (ar, ph) in enumerate(words):
        s = int(span[wi][0] / STEP)
        if wi + 1 < len(words) and wi not in last_of_ayah:
            e = int(span[wi + 1][0] / STEP)
        else:
            # waqf: run until the voice really stops (energy 30 dB under the word's peak)
            hi = int((span[wi + 1][0] if wi + 1 < len(words) else len(y) / SR) / STEP)
            pk = E[s:hi].max()
            loud = np.where(E[s:hi] > pk - 30)[0]
            e = s + loud[-1] + 1
        if wi in first_of_ayah:
            pk = E[s:e].max()
            loud = np.where(E[max(0, s - 60):e] > pk - 30)[0]
            s = max(0, s - 60) + loud[0]
        G = groups(ph)
        minlen = [6 if g["cls"] == "VV" else 3 for g in G]
        cuts = piecewise(X[s:e], len(G), minlen)
        for g, a, b in zip(G, cuts[:-1], cuts[1:]):
            out.append(dict(ayah=ayah_of[wi], word=ar, phone=g["sym"] * g["n"], cls=g["cls"],
                            tag=g["tag"], start=round((s + a) * STEP, 3),
                            end=round((s + b) * STEP, 3), ms=round((b - a) * STEP * 1000)))
    tab = [o["ms"] for o in out if o["tag"].startswith("tabii")]
    shorts = [o["ms"] for o in out if o["cls"] == "V" and "dropped" not in o["tag"]]
    h = float(np.median(tab)) / 2
    for o in out:
        o["harakat"] = round(o["ms"] / h, 2) if o["cls"] in ("V", "VV") else None
    json.dump({"harakah_ms_from_tabii": round(h, 1),
               "harakah_ms_from_short": round(float(np.median(shorts)), 1),
               "phones": out}, open(out_json, "w"), ensure_ascii=False, indent=1)
    return out, h, float(np.median(shorts))


if __name__ == "__main__":
    out, h, hs = run(*sys.argv[1:4])
    print("harakah from tabii/2:", round(h), "ms | median short vowel:", round(hs), "ms")
    for o in out:
        if o["cls"] == "VV" or "dropped" in o["tag"] or "shadda" in o["tag"] or len(o["phone"]) > 1 and o["cls"] != "VV":
            hk = f'{o["harakat"]:4.1f} حركة' if o["harakat"] else ""
            print(f'{o["word"]:<14} {o["phone"]:<5} {o["tag"][:30]:<31} {o["ms"]:>5} ms {hk}')
