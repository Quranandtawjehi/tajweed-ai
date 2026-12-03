"""
Compare a student's recitation of one ayah with the reference reciter.

Everything is measured in the reader's OWN unit (median short vowel), so a
fast or slow reader is judged by his own tempo, and compared with the
reference reciter's proportions.  Tolerances are first guesses and must be
set by the sheikh.
"""
import numpy as np
import tajweed as tj

TOL = {
    "tabii_min": 1.3, "tabii_max": 3.4,      # natural madd, in short-vowel units
    "lazim_min": 5.0,                         # lazim must be at least ~6 harakat
    "arid_min": 1.5,
    "dropped_max": 1.7,                       # alif dropped in wasl must stay short
    "leen_max": 2.2,                          # leen letter not stretched in wasl
    "shadda_ratio": 0.55,                     # geminate at least 55% of reference proportion
    "istitalah_ratio": 0.5,
    "f2_shift": 0.35,                         # tafkheem/tarqeeq colour shift (experimental)
}

NAMES = {"aa": "الألف", "ii": "الياء", "uu": "الواو"}


def unit(sounds):
    sv = [s["ms"] for s in sounds if s["cls"] == "V" and "dropped" not in s["tag"]]
    return float(np.median(sv)) if sv else 120.0


def f2_rel(y, sounds):
    """vowel colour (F2 on the reader's own 0..1 range) for each vowel."""
    X, E = tj.feats(y)
    f1, f2 = tj.formant_z(y, len(X), E)
    out = []
    for s in sounds:
        a, b = int(s["start"] / tj.STEP), int(s["end"] / tj.STEP)
        m = a + (b - a) // 4, b - (b - a) // 4
        out.append(float(np.median(f2[m[0]:max(m[0] + 1, m[1])])) if s["cls"] in ("V", "VV") else None)
    return out


def finding(word, rule, ok, msg, sv=None, rv=None, exp=False, ref_ok=True):
    """ref_ok=False: the reference itself fails this check, so the segmentation
    at this spot is not trusted yet -> report as 'not checked', never blame."""
    if not ref_ok:
        return dict(word=word, rule=rule, ok=None, message=rule + ": لسا ما بينفحص بدقة بهالموضع",
                    student=sv, reference=rv, experimental=exp)
    return dict(word=word, rule=rule, ok=bool(ok), message=msg,
                student=sv, reference=rv, experimental=exp)


def check(y_student, ai, ref_ayah, y_ref=None):
    st, st_h = tj.analyze_ayah(y_student, ai)
    rf = ref_ayah["sounds"]
    if len(st) != len(rf):
        return {"error": "عدد الأصوات مختلف عن المرجع"}, st
    us, ur = unit(st), unit(rf)
    F = []
    f2s = f2_rel(y_student, st)
    f2r = f2_rel(y_ref, rf) if y_ref is not None else [None] * len(rf)
    for i, (s, r) in enumerate(zip(st, rf)):
        w, tag = s["word"], s["tag"]
        rs, rr = s["ms"] / us, r["ms"] / ur
        if s["cls"] == "VV":
            nm = NAMES.get(s["phone"], "المد")
            if tag.startswith("tabii"):
                ok = TOL["tabii_min"] <= rs <= TOL["tabii_max"]
                rok = TOL["tabii_min"] <= rr <= TOL["tabii_max"]
                msg = f"مد طبيعي ب{nm}: " + ("ممتاز" if ok else ("قصّرته" if rs < TOL["tabii_min"] else "طوّلته أكثر من حركتين"))
                F.append(finding(w, "مد طبيعي", ok, msg, round(rs, 1), round(rr, 1), ref_ok=rok))
            elif tag.startswith("lazim"):
                ok = rs >= TOL["lazim_min"]
                msg = "مد لازم 6 حركات: " + ("ممتاز" if ok else "قصّرته! لازم يكون 6 حركات كاملة")
                F.append(finding(w, "مد لازم", ok, msg, round(rs, 1), round(rr, 1), ref_ok=rr >= TOL["lazim_min"]))
            elif tag.startswith("arid"):
                ok = rs >= TOL["arid_min"]
                msg = "مد عارض للسكون: " + ("ممتاز" if ok else "قصّرته عن حركتين")
                F.append(finding(w, "مد عارض للسكون", ok, msg, round(rs, 1), round(rr, 1), ref_ok=rr >= TOL["arid_min"]))
        if "dropped" in tag:
            ok = rs <= TOL["dropped_max"]
            msg = "الألف هون محذوفة بالوصل: " + ("صح، ما مددتها" if ok else "مددتها! بالوصل ما بتنمد")
            F.append(finding(w, "حذف الألف لالتقاء الساكنين", ok, msg, round(rs, 1), round(rr, 1), ref_ok=rr <= TOL["dropped_max"]))
        if "leen" in tag and "no_madd" in tag:
            ok = rs <= TOL["leen_max"]
            msg = "حرف لين بالوصل: " + ("صح" if ok else "مددته! حرف اللين ما بينمد بالوصل")
            F.append(finding(w, "حرف لين", ok, msg, round(rs, 1), round(rr, 1), ref_ok=rr <= TOL["leen_max"]))
        if len(s["phone"]) > 1 and s["cls"] != "VV":
            ok = rs >= TOL["shadda_ratio"] * rr or rs >= 1.0
            msg = "الحرف المشدد: " + ("واضح" if ok else "ما أعطيته حقه من التشديد")
            F.append(finding(w, "تشديد", ok, msg, round(rs, 1), round(rr, 1)))
        if "istitalah" in tag:
            ok = rs >= TOL["istitalah_ratio"] * rr
            msg = "استطالة الضاد: " + ("ممتازة" if ok else "قصيرة، أعطِ الضاد استطالتها")
            F.append(finding(w, "استطالة الضاد", ok, msg, round(rs, 1), round(rr, 1)))
        # tafkheem / tarqeeq of the vowel after a heavy or light letter (experimental)
        if s["cls"] in ("V", "VV") and i > 0 and f2s[i] is not None and f2r[i] is not None:
            prev = st[i - 1]["tag"]
            if "tafkheem" in prev or "itbaq" in prev or "istila" in prev:
                ok = f2s[i] <= f2r[i] + TOL["f2_shift"]
                F.append(finding(w, "تفخيم", ok, "التفخيم: " + ("مضبوط" if ok else "رققت حرف لازم يتفخم"),
                                 round(f2s[i], 2), round(f2r[i], 2), exp=True))
            elif "tarqeeq" in prev:
                ok = f2s[i] >= f2r[i] - TOL["f2_shift"]
                F.append(finding(w, "ترقيق", ok, "الترقيق: " + ("مضبوط" if ok else "فخمت حرف لازم يترقق"),
                                 round(f2s[i], 2), round(f2r[i], 2), exp=True))
    judged = [f for f in F if f["ok"] is not None]
    n_ok = sum(f["ok"] for f in judged)
    return {"score": round(100 * n_ok / max(1, len(judged))), "findings": F,
            "unit_ms": round(us), "ref_unit_ms": round(ur)}, st
