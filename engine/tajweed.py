"""
Tajweed AI engine: one ayah in, every sound with its exact timing out.

Layer 1: CTC Quran phonetic model -> where each word is (soft anchors)
Layer 2: optimal spectral-change segmentation of the WHOLE ayah into its
         known sounds, with word anchors and duration priors.
"""
import numpy as np
import librosa
import torch
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
from fatiha_phonetic import AYAT

MODEL_ID = "TBOGamer22/wav2vec2-quran-phonetics"
SR, HOP = 16000, 80
STEP = HOP / SR

# model-alphabet spelling of every word, same order as AYAT
TRANSLIT = [
    ["aʿūdhu", "billāhi", "mina", "l-shayṭāni", "l-rajīmi"],
    ["bis'mi", "l-lahi", "l-raḥmāni", "l-raḥīmi"],
    ["al-ḥamdu", "lillahi", "rabbi", "l-ʿālamīna"],
    ["al-raḥmāni", "l-raḥīmi"],
    ["māliki", "yawmi", "l-dīni"],
    ["iyyāka", "naʿbudu", "wa-iyyāka", "nastaʿīnu"],
    ["ih'dinā", "l-ṣirāṭa", "l-mus'taqīma"],
    ["ṣirāṭa", "alladhīna", "anʿamta", "ʿalayhim", "ghayri", "l-maghḍūbi", "ʿalayhim", "walā", "l-ḍālīna"],
]
AYAH_NAMES = ["الاستعاذة", "البسملة", "الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ", "الرَّحْمَٰنِ الرَّحِيمِ",
              "مَالِكِ يَوْمِ الدِّينِ", "إِيَّاكَ نَعْبُدُ وَإِيَّاكَ نَسْتَعِينُ",
              "اهْدِنَا الصِّرَاطَ الْمُسْتَقِيمَ",
              "صِرَاطَ الَّذِينَ أَنْعَمْتَ عَلَيْهِمْ غَيْرِ الْمَغْضُوبِ عَلَيْهِمْ وَلَا الضَّالِّينَ"]

_model = None


def model():
    global _model
    if _model is None:
        p = Wav2Vec2Processor.from_pretrained(MODEL_ID)
        m = Wav2Vec2ForCTC.from_pretrained(MODEL_ID).eval()
        _model = (p, m)
    return _model


def load(path_or_array, sr=None):
    if isinstance(path_or_array, str):
        y, _ = librosa.load(path_or_array, sr=SR, mono=True)
    else:
        y = np.asarray(path_or_array, dtype=np.float32)
        if y.ndim > 1:
            y = y.mean(1)
        if sr and sr != SR:
            y = librosa.resample(y, orig_sr=sr, target_sr=SR)
        m = np.abs(y).max()
        if m > 0:
            y = y / m * 0.9
    return y


# ---------------- layer 1: CTC word anchors ----------------
def ctc_word_starts(y, words_tr):
    proc, mdl = model()
    with torch.inference_mode():
        lp = torch.log_softmax(mdl(proc(y, sampling_rate=SR, return_tensors="pt").input_values).logits[0], -1).numpy()
    V = proc.tokenizer.get_vocab()
    BL = V["[PAD]"]
    tok, wid = [], []
    for wi, w in enumerate(words_tr):
        for ch in w:
            if ch in V:
                tok.append(V[ch]); wid.append(wi)
    ext = [BL]
    for t in tok:
        ext += [t, BL]
    T, S = len(lp), len(ext)
    NEG = -1e9
    D = np.full((T, S), NEG); B = np.zeros((T, S), dtype=np.int16)
    D[0, 0] = lp[0, ext[0]]; D[0, 1] = lp[0, ext[1]]
    ok2 = np.array([s >= 2 and ext[s] != BL and ext[s] != ext[s - 2] for s in range(S)])
    for t in range(1, T):
        p0 = D[t - 1]; p1 = np.r_[NEG, p0[:-1]]; p2 = np.where(ok2, np.r_[NEG, NEG, p0[:-2]], NEG)
        st = np.stack([p0, p1, p2]); a = st.argmax(0)
        D[t] = st.max(0) + lp[t, ext]; B[t] = a
    s = S - 1 if D[-1, S - 1] > D[-1, S - 2] else S - 2
    first = {}
    frame = len(y) / SR / T
    for t in range(T - 1, -1, -1):
        if s % 2 == 1:
            first[wid[s // 2]] = t * frame
        s -= int(B[t, s])
    return [first.get(i, None) for i in range(len(words_tr))]


# ---------------- layer 2: segmentation ----------------
def feats(y):
    m = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=13, hop_length=HOP, n_fft=400, win_length=400)
    e = 20 * np.log10(librosa.feature.rms(y=y, hop_length=HOP, frame_length=400)[0] + 1e-6)
    f = np.vstack([m[1:], e]).T
    return (f - f.mean(0)) / (f.std(0) + 1e-9), e


def phone_groups(ayah):
    out = []
    for wi, (ar, ph) in enumerate(ayah):
        for k, p in enumerate(ph):
            if out and out[-1]["w"] == wi and out[-1]["sym"] == p[0] and p[1] != "VV":
                out[-1]["n"] += 1
                if p[2]:
                    out[-1]["tag"] += "|" + p[2]
            else:
                out.append(dict(w=wi, word=ar, sym=p[0], cls=p[1], tag=p[2], n=1, first=(k == 0)))
    return out


def expected(g, h):
    """expected duration (s) and log-sd, used as a gentle prior."""
    if g["cls"] == "VV":
        t = g["tag"]
        if t.startswith("tabii"):
            return 2 * h, 0.6
        # long madd (lazim / arid): reciters stretch these far beyond the
        # nominal count (Husary ~10x a short vowel), so a wide prior centred long
        return 8 * h, 1.0
    if g["cls"] == "V":
        return h, 0.35          # short vowels: firmly about one harakah
    return 0.6 * h * g["n"], 0.5


def formant_z(y, T, E=None):
    """F1/F2 on a 0..1 scale of THIS reader's range (10th..90th percentile of
    loud voiced frames), so men, women and children are judged alike."""
    import parselmouth
    snd = parselmouth.Sound(y, SR)
    fm = snd.to_formant_burg(time_step=STEP, maximum_formant=5500)
    ts = np.arange(T) * STEP + STEP / 2
    F1 = np.array([fm.get_value_at_time(1, t) for t in ts])
    F2 = np.array([fm.get_value_at_time(2, t) for t in ts])
    loud = np.ones(T, bool) if E is None else (E[:T] > np.percentile(E, 99) - 25)
    out = []
    for F in (F1, F2):
        ok = ~np.isnan(F) & loud
        lo, hi = np.percentile(F[ok], 10), np.percentile(F[ok], 90)
        rel = np.where(~np.isnan(F), (F - lo) / (hi - lo + 1e-9), 0.5)
        out.append(np.clip(rel, -0.5, 1.5))
    return out[0], out[1]


def vowel_penalty(f1, f2):
    """per-frame mismatch with the vowel's colour: ي high F2, ا high F1, و low F2."""
    relu = lambda x: np.maximum(x, 0)
    return {"ii": relu(0.6 - f2) * 4.0, "aa": relu(0.45 - f1) * 4.0, "uu": relu(f2 - 0.35) * 4.0,
            "i": relu(0.45 - f2) * 2.0, "a": relu(0.3 - f1) * 2.0, "u": relu(f2 - 0.45) * 2.0}


def class_penalty(r):
    """per-frame mismatch between loudness (dB under peak) and sound class."""
    relu = lambda x: np.maximum(x, 0)
    return {"S": relu(r + 18) / 2.0,          # stops / closures are quiet
            "V": relu(-r - 20) / 2.0,         # vowels are loud
            "VV": relu(-r - 20) / 2.0,
            "N": relu(r + 9) / 2.0, "L": relu(r + 5) / 2.5,
            "Q": np.zeros_like(r), "FV": np.zeros_like(r), "FU": np.zeros_like(r)}


def segment_ayah(X, G, anchors, h, r=None, vz=None, w_anchor=0.6, w_prior=4.0, maxdur=1600):
    T, K = len(X), len(G)
    vpen = {k: np.r_[0, np.cumsum(v)] for k, v in vowel_penalty(*vz).items()} if vz is not None else {}
    pen = {k: np.r_[0, np.cumsum(v)] for k, v in class_penalty(r).items()} if r is not None else None
    c1 = np.vstack([np.zeros(X.shape[1]), np.cumsum(X, 0)])
    c2 = np.r_[0, np.cumsum((X ** 2).sum(1))]
    INF = 1e18
    D = np.full((K + 1, T + 1), INF); B = np.zeros((K + 1, T + 1), dtype=np.int32)
    D[0, 0] = 0
    for k in range(1, K + 1):
        g = G[k - 1]
        mu, sd = expected(g, h)
        mu /= STEP
        mn = 6 if g["cls"] == "VV" else 2
        # longest plausible duration per class (frames): keeps the search fast
        mx = {"VV": maxdur, "V": 120}.get(g["cls"], 160)
        for t in range(mn, T + 1):
            s = np.arange(max(0, t - mx), t - mn + 1)
            n = (t - s)
            mean = (c1[t] - c1[s]) / n[:, None]
            cost = (c2[t] - c2[s]) - n * (mean ** 2).sum(1)
            cost = cost + w_prior * (np.log(n / mu) ** 2) / (2 * sd ** 2)
            if pen is not None:
                cost = cost + 3.0 * (pen[g["cls"]][t] - pen[g["cls"]][s])
            vk = g["sym"] if g["cls"] in ("V", "VV") else None
            if vk in vpen:
                cost = cost + 3.0 * (vpen[vk][t] - vpen[vk][s])
            if g["first"] and anchors[g["w"]] is not None:
                cost = cost + w_anchor * np.abs(s - anchors[g["w"]])
            v = D[k - 1, s] + cost
            j = int(np.argmin(v))
            D[k, t], B[k, t] = v[j], s[j]
    cuts = [T]; t = T
    for k in range(K, 0, -1):
        t = B[k, t]; cuts.append(t)
    return cuts[::-1]


def analyze_ayah(y, ai):
    """y: audio of ONE ayah (16 kHz). Returns list of sounds with timing."""
    X, E = feats(y)
    pk = np.percentile(E, 99)
    loud = np.where(E > pk - 32)[0]
    k0, k1 = loud[0], loud[-1] + 1
    starts = ctc_word_starts(y, TRANSLIT[ai])
    anchors = [None if s is None else int(s / STEP) - k0 for s in starts]
    G = phone_groups(AYAT[ai])
    f1z, f2z = formant_z(y, len(X), E)
    vz = (f1z[k0:k1], f2z[k0:k1])
    # pass 1 with a generic harakah, pass 2 with this reciter's own
    h = 0.14
    for _ in range(2):
        cuts = segment_ayah(X[k0:k1], G, anchors, h, r=E[k0:k1] - pk, vz=vz)
        tab = [(cuts[i + 1] - cuts[i]) * STEP for i, g in enumerate(G) if g["tag"].startswith("tabii")]
        if tab:
            h = float(np.median(tab)) / 2
    out = []
    for i, g in enumerate(G):
        a, b = (k0 + cuts[i]) * STEP, (k0 + cuts[i + 1]) * STEP
        out.append(dict(word=g["word"], w=g["w"], phone=g["sym"] * g["n"], n=g["n"], cls=g["cls"], tag=g["tag"],
                        start=round(a, 3), end=round(b, 3), ms=round((b - a) * 1000)))
    return out, h
