import os
import subprocess
import numpy as np
from gtts import gTTS
from scipy.io import wavfile
from scipy.signal import resample_poly
from config import VOICE_CAST


def synthesize_character_voice(text, role_name, pitch_shift, out_wav):
    text = str(text or "").strip()
    if not text:
        raise ValueError("Dialogue line is empty.")

    profile = VOICE_CAST.get(role_name, {"tld": "com", "pitch": 0.96})
    raw_mp3 = out_wav + "_raw.mp3"
    dec_wav = out_wav + "_dec.wav"

    try:
        tts = gTTS(text=text, lang="en", tld=profile["tld"], slow=False)
        tts.save(raw_mp3)

        subprocess.run(
            ["ffmpeg", "-y", "-i", raw_mp3, "-ar", "24000", "-ac", "2", dec_wav],
            capture_output=True,
            check=True,
        )

        fps, raw = wavfile.read(dec_wav)
        samples = raw.astype(np.float32) / 32767.0
        if samples.ndim == 1:
            samples = np.column_stack([samples, samples])

        pf = float(profile["pitch"])
        if pitch_shift == "up":
            pf *= 1.03
        elif pitch_shift == "down":
            pf *= 0.95
        pf = max(0.85, min(1.12, pf))

        if abs(pf - 1.0) > 0.001:
            samples = resample_poly(
                samples,
                up=100,
                down=max(1, int(round(100 / pf))),
                axis=0,
            )

        peak = float(np.max(np.abs(samples))) if samples.size else 0.0
        if peak > 0:
            samples = (samples / max(1.0, peak)) * 0.92

        samples = np.clip(samples, -1.0, 1.0)
        wavfile.write(out_wav, fps, (samples * 32767).astype(np.int16))
        return out_wav
    finally:
        for tmp in (raw_mp3, dec_wav):
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass


def generate_foley_and_score(duration_sec, mood, foley, scene_timings, base_vol, out_wav):
    sr = 22050
    total = int(sr * max(1.0, float(duration_sec)))
    t = np.arange(total, dtype=np.float64) / sr
    mix = np.zeros(total, dtype=np.float64)

    if mood != "None" and base_vol > 0:
        if "Melancholic" in mood:
            freqs = [220.0, 261.63, 329.63, 392.0]
        elif "Hopeful" in mood:
            freqs = [261.63, 329.63, 392.0, 493.88]
        else:
            freqs = [146.83, 174.61, 207.65, 246.94]

        score = np.zeros(total, dtype=np.float64)
        for i, f in enumerate(freqs):
            swell = 0.55 + 0.45 * np.sin(2 * np.pi * (0.07 + i * 0.02) * t)
            score += swell * np.sin(2 * np.pi * f * t)

        score /= max(1e-6, np.max(np.abs(score)))
        env = np.full(total, float(base_vol), dtype=np.float64)
        for s_start, s_end, intensity in scene_timings:
            i0 = max(0, int(s_start * sr))
            i1 = min(total, int(s_end * sr))
            if i1 > i0:
                env[i0:i1] = float(base_vol) * float(intensity)
        mix += score * env

    if foley != "None":
        rng = np.random.default_rng(42)
        noise = rng.normal(0, 1, total)
        if "Rain" in foley:
            k = np.ones(16) / 16.0
            amb = np.convolve(noise, k, mode="same") * 0.012
        elif "Fireplace" in foley:
            k = np.ones(28) / 28.0
            crackle = (rng.random(total) > 0.9988).astype(float) * 0.04
            amb = np.convolve(noise, k, mode="same") * 0.010 + crackle
        else:
            k = np.ones(40) / 40.0
            amb = np.convolve(noise, k, mode="same") * 0.010
        mix += amb

    fade = min(int(sr * 1.0), total // 4)
    if fade > 0:
        mix[:fade] *= np.linspace(0, 1, fade)
        mix[-fade:] *= np.linspace(1, 0, fade)

    mix = np.clip(mix, -0.90, 0.90)
    stereo = np.column_stack([mix, mix])
    wavfile.write(out_wav, sr, (stereo * 32767).astype(np.int16))
    return out_wav
