"""
Tajweed measurement engine (stage 1).
Given an audio file and the start/end time (seconds) of a sound segment,
measure the acoustic features the checkpoints need.
Segment times come from forced alignment (next stage) or manual marking.
"""
import numpy as np
import parselmouth
from parselmouth.praat import call


def load(path):
    snd = parselmouth.Sound(path)
    if snd.n_channels > 1:
        snd = snd.convert_to_mono()
    return snd.resample(16000)


def duration_ms(start, end):
    return round((end - start) * 1000, 1)


def harakah_ms(short_vowel_durations_ms):
    """Length of one harakah for THIS reader = median length of his short vowels.
    So madd is judged against the reader's own tempo, not absolute seconds."""
    return float(np.median(short_vowel_durations_ms))


def madd_count(madd_ms, harakah):
    """Madd length expressed in harakat (e.g. 6.2)."""
    return round(madd_ms / harakah, 2)


def formants(snd, start, end):
    """Mean F1/F2 (Hz) in the middle 60% of the segment.
    Tafkheem lowers F2; tarqeeq / imalah raise it toward the ي region."""
    seg = snd.extract_part(start, end, preserve_times=True)
    fm = seg.to_formant_burg(time_step=0.005, max_number_of_formants=5,
                             maximum_formant=5500)
    span = end - start
    ts = np.linspace(start + 0.2 * span, end - 0.2 * span, 15)
    f1 = [fm.get_value_at_time(1, t) for t in ts]
    f2 = [fm.get_value_at_time(2, t) for t in ts]
    f1 = [v for v in f1 if v == v]
    f2 = [v for v in f2 if v == v]
    return {"F1": round(float(np.mean(f1)), 1) if f1 else None,
            "F2": round(float(np.mean(f2)), 1) if f2 else None}


def tafkheem_score(f2, f2_ref_mufakham, f2_ref_muraqqaq):
    """0 = fully muraqqaq, 10 = fully mufakham, on a scale set by the
    reference reciter's own heavy and light versions of the vowel."""
    if None in (f2, f2_ref_mufakham, f2_ref_muraqqaq):
        return None
    x = (f2_ref_muraqqaq - f2) / (f2_ref_muraqqaq - f2_ref_mufakham)
    return round(float(np.clip(x, 0, 1.2)) * 10, 1)


def hams_score(snd, start, end):
    """Breath/frication: share of energy above 3 kHz and
    unvoiced fraction of the segment. Used for hams and safeer."""
    seg = snd.extract_part(start, end)
    spec = seg.to_spectrum()
    total = spec.get_band_energy(50, 8000)
    high = spec.get_band_energy(3000, 8000)
    pitch = seg.to_pitch(time_step=0.005)
    f0 = pitch.selected_array["frequency"]
    unvoiced = float(np.mean(f0 == 0)) if len(f0) else None
    return {"high_freq_ratio": round(high / total, 3) if total else None,
            "unvoiced_fraction": round(unvoiced, 3) if unvoiced is not None else None,
            "centroid_hz": round(spec.get_centre_of_gravity(), 1)}


def voicing(snd, start, end):
    """Fraction of the segment that is voiced (jahr). For ع ض ذ غ ..."""
    seg = snd.extract_part(start, end)
    f0 = seg.to_pitch(time_step=0.005).selected_array["frequency"]
    return round(float(np.mean(f0 > 0)), 3) if len(f0) else None


def qalqalah(snd, start, end):
    """Qalqalah = closure then a release burst.
    Returns burst strength (dB above the closure) and burst length (ms)."""
    seg = snd.extract_part(start, end, preserve_times=True)
    inten = seg.to_intensity(time_step=0.002, minimum_pitch=100)
    vals = inten.values[0]
    times = inten.xs()
    if len(vals) < 5:
        return None
    i_min = int(np.argmin(vals[: max(3, len(vals) * 2 // 3)]))
    i_peak = i_min + int(np.argmax(vals[i_min:]))
    strength = vals[i_peak] - vals[i_min]
    thr = vals[i_min] + 0.5 * strength
    after = np.where(vals[i_peak:] < thr)[0]
    end_i = i_peak + (after[0] if len(after) else len(vals) - 1 - i_peak)
    return {"burst_db": round(float(strength), 1),
            "burst_ms": round(float(times[end_i] - times[i_min]) * 1000, 1)}


def nasal_energy(snd, start, end):
    """Ghunnah indicator: energy in the low nasal band (200–500 Hz)
    relative to the whole, plus duration."""
    seg = snd.extract_part(start, end)
    spec = seg.to_spectrum()
    tot = spec.get_band_energy(50, 5000)
    nas = spec.get_band_energy(200, 500)
    return {"nasal_ratio": round(nas / tot, 3) if tot else None,
            "ms": duration_ms(start, end)}


def istitalah(snd, start, end):
    """Dhad: length of the sustained (lateral, voiced) part before release,
    plus its F2 (itbaq/tafkheem) and voicing."""
    return {"ms": duration_ms(start, end),
            **formants(snd, start, end),
            "voicing": voicing(snd, start, end)}


def compare(student, reference, tolerance):
    """Generic verdict: difference and pass/fail against a tolerance
    the sheikh agrees on for that checkpoint."""
    diff = student - reference
    return {"student": student, "reference": reference,
            "diff": round(diff, 2), "ok": abs(diff) <= tolerance}
