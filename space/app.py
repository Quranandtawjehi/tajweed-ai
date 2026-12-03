"""
Tajweed AI — Hugging Face Space.
Downloads the engine and the reference profiles from the GitHub repo at
start-up, so updating GitHub + restarting the Space updates the app.
"""
import io, os, sys, json, zipfile, urllib.request
import numpy as np
import gradio as gr

REPO_ZIP = "https://github.com/Quranandtawjehi/tajweed-ai/archive/refs/heads/main.zip"
ROOT = "/tmp/tajweed-ai"
if not os.path.exists(ROOT):
    data = urllib.request.urlopen(REPO_ZIP, timeout=120).read()
    zipfile.ZipFile(io.BytesIO(data)).extractall("/tmp")
    os.rename("/tmp/tajweed-ai-main", ROOT)
sys.path.insert(0, f"{ROOT}/engine")

import tajweed as tj      # noqa: E402
import checker as ck      # noqa: E402

REFS = {"مرتّل": "murattal", "مجوّد": "mujawwad"}
PROFILES = {v: json.load(open(f"{ROOT}/reference/{v}_profile.json")) for v in REFS.values()}
tj.model()  # load the speech model once at start-up

CSS = """
.gradio-container {direction: rtl; font-family: 'Cairo','Tahoma',sans-serif; max-width: 720px !important}
.ayah {font-size: 30px; text-align: center; line-height: 2; padding: 10px;
       font-family: 'Amiri Quran','Amiri','Traditional Arabic',serif}
.ok {color:#1f9d55} .bad {color:#d64545} .skip {color:#8a8a8a}
.card {border:1px solid #ddd; border-radius:14px; padding:10px 14px; margin:6px 0}
"""


def ayah_html(i):
    return f"<div class='ayah'>{tj.AYAH_NAMES[i]}</div>"


def ref_audio(ref, i):
    return f"{ROOT}/reference/{REFS[ref]}_{i}.wav"


def labels():
    return [f"{i}. {n}" if i > 1 else n for i, n in enumerate(tj.AYAH_NAMES)]


def on_ayah(ref, choice):
    i = labels().index(choice)
    return ayah_html(i), ref_audio(ref, i)


def analyze(ref, choice, audio):
    if audio is None:
        return "<div class='card bad'>سجّل الآية أول 🎙️</div>"
    i = labels().index(choice)
    sr, y = audio
    y = y.astype(np.float32)
    if np.abs(y).max() > 1.5:
        y = y / 32768.0
    if len(y) / sr < 0.8:
        return "<div class='card bad'>التسجيل قصير كثير، أعد التسجيل</div>"
    y = tj.load(y, sr)
    prof = PROFILES[REFS[ref]]["ayat"][i]
    y_ref = tj.load(ref_audio(ref, i))
    try:
        rep, _ = ck.check(y, i, prof, y_ref)
    except Exception as e:  # noqa: BLE001
        return f"<div class='card bad'>ما قدرت أحلل التسجيل ({e}). جرّب تسجّل بمكان أهدى.</div>"
    if "error" in rep:
        return f"<div class='card bad'>{rep['error']}</div>"
    bad = [f for f in rep["findings"] if f["ok"] is False]
    good = [f for f in rep["findings"] if f["ok"] is True]
    skip = [f for f in rep["findings"] if f["ok"] is None]
    head = "ما شاء الله، قراءة مضبوطة ✓" if not bad else f"في {len(bad)} ملاحظة، أعد الآية بعد ما تقرأها 👇"
    h = [f"<div class='card'><h2>النتيجة: {rep['score']}%</h2><b>{head}</b>"
         f"<div class='skip'>طول الحركة عندك ≈ {rep['unit_ms']} ملي ثانية · عند القارئ المرجعي ≈ {rep['ref_unit_ms']}</div></div>"]
    for f in bad:
        ex = " <small>(تجريبي)</small>" if f["experimental"] else ""
        unit = "" if f["experimental"] else " (بوحدة الحركة)"
        h.append(f"<div class='card bad'>✗ <b>{f['word']}</b> — {f['message']}{ex}"
                 f"<br><small>قراءتك: {f['student']} · المرجع: {f['reference']}{unit}</small></div>")
    for f in good:
        h.append(f"<div class='card ok'>✓ <b>{f['word']}</b> — {f['message']}</div>")
    for f in skip:
        h.append(f"<div class='card skip'>• <b>{f['word']}</b> — {f['message']}</div>")
    h.append("<div class='skip'>نسخة تجريبية (v0) للفاتحة. الحكم النهائي للشيخ.</div>")
    return "\n".join(h)


with gr.Blocks(css=CSS, title="مُصحّح التجويد") as demo:
    gr.Markdown("# 🎧 مُصحّح التجويد — سورة الفاتحة\nالبس السماعة، اختر الآية، اسمع القارئ، وبعدين سجّل قراءتك.")
    with gr.Row():
        ref = gr.Radio(list(REFS), value="مرتّل", label="القارئ المرجعي: الحصري")
    ayah = gr.Dropdown(labels(), value=labels()[2], label="الآية")
    shown = gr.HTML(ayah_html(2))
    ref_player = gr.Audio(value=ref_audio("مرتّل", 2), label="🔊 اسمع القارئ المرجعي", interactive=False)
    mic = gr.Audio(sources=["microphone", "upload"], type="numpy", label="🎙️ سجّل قراءتك للآية")
    go = gr.Button("افحص قراءتي", variant="primary")
    out = gr.HTML()
    ayah.change(on_ayah, [ref, ayah], [shown, ref_player])
    ref.change(on_ayah, [ref, ayah], [shown, ref_player])
    go.click(analyze, [ref, ayah, mic], out)

demo.queue().launch()
