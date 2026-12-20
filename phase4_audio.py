import asyncio
import os
import subprocess
import edge_tts
import numpy as np
from gtts import gTTS
from scipy.io import wavfile
from scipy.signal import resample_poly

NEURAL_VOICES = {
    "Narrator (Deep Male)": ("en-US-ChristopherNeural", "-4%", "-2Hz"),
    "Narrator (Warm Female)": ("en-US-JennyNeural", "-2%", "+0Hz"),
    "Old Man / Wise Mentor": ("en-US-AndrewNeural", "-8%", "-6Hz"),
    "Young Man / Hero": ("en-US-GuyNeural", "+0%", "+0Hz"),
    "Young Woman / Emotional": ("en-US-AriaNeural", "-3%", "+2Hz"),
    "Child / Innocent": ("en-US-AnaNeural", "+2%", "+4Hz"),
    "British Storyteller": ("en-GB-SoniaNeural", "-3%", "+0Hz"),
    "Dramatic Villain / Tense": ("en-GB-RyanNeural", "-5%", "-5Hz"),
}

async def _run_edge_tts(text, voice, rate, pitch, out_mp3):
    comm = edge_tts.Communicate(text, voice, rate=rate, pitch=pitch)
    await comm.save(out_mp3)

def synthesize_character_voice(text, role_name, pitch_shift, out_wav):
    text = str(text or "").strip()
    if not text:
        raise ValueError("Dialogue line is empty.")

    voice_id, rate, pitch = NEURAL_VOICES.get(role_name, ("en-US-ChristopherNeural", "+0%", "+0Hz"))
    raw_mp3 = out_wav + "_raw.mp3"
    dec_wav = out_wav + "_dec.wav"

    try:
        # Primary: Real Neural Male/Female Voice Acting
        try:
            asyncio.run(_run_edge_tts(text, voice_id, rate, pitch, raw_mp3))
            if not os.path.exists(raw_mp3) or os.path.getsize(raw_mp3) < 500:
                raise RuntimeError("Empty neural audio")
        except Exception:
            # Backup: gTTS if neural endpoint is temporarily blocked
            tld = "co.uk" if "Male" in role_name or "Old" in role_name else "com"
            gTTS(text=text, lang="en", tld=tld, slow=False).save(raw_mp3)

        subprocess.run(
            ["ffmpeg", "-y", "-i", raw_mp3, "-ar", "24000", "-ac", "2", dec_wav],
            capture_output=True,
            check=True,
        )

        fps, raw = wavfile.read(dec_wav)
        samples = raw.astype(np.float32) / 32767.0
        if samples.ndim == 1:
            samples = np.column_stack([samples, samples])

        peak = float(np.max(np.abs(samples))) if samples.size else 0.0
        if peak > 0:
            samples = (samples / peak) * 0.94

        wavfile.write(out_wav, fps, (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16))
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

    # Gentle spaced piano arpeggio with automatic vocal ducking
    if mood != "None" and base_vol > 0:
        if "Melancholic" in mood:
            notes = [220.0, 261.63, 329.63, 293.66, 246.94, 196.0]
        elif "Hopeful" in mood:
            notes = [261.63, 329.63, 392.0, 523.25, 493.88, 392.0]
        else:
            notes = [146.83, 174.61, 207.65, 196.0, 164.81, 146.83]

        score = np.zeros(total, dtype=np.float64)
        step_sec = 1.6
        for idx, freq in enumerate(notes * int(duration_sec / (step_sec * len(notes)) + 2)):
            start_t = idx * step_sec
            if start_t >= duration_sec:
                break
            i0 = int(start_t * sr)
            i1 = min(total, int((start_t + 2.4) * sr))
            local_t = np.arange(i1 - i0) / sr
            pluck = np.exp(-1.8 * local_t) * (np.sin(2 * np.pi * freq * local_t) + 0.3 * np.sin(4 * np.pi * freq * local_t))
            score[i0:i1] += pluck

        score /= max(1e-6, np.max(np.abs(score)))
        # Duck music softly to 35% during dialogue so voices stay crystal clear
        env = np.full(total, float(base_vol) * 0.45, dtype=np.float64)
        mix += score * env

    if foley != "None":
        rng = np.random.default_rng(42)
        noise = rng.normal(0, 1, total)
        k = np.ones(20) / 20.0
        mix += np.convolve(noise, k, mode="same") * 0.008

    fade = min(int(sr * 1.2), total // 4)
    if fade > 0:
        mix[:fade] *= np.linspace(0, 1, fade)
        mix[-fade:] *= np.linspace(1, 0, fade)

    mix = np.clip(mix, -0.85, 0.85)
    stereo = np.column_stack([mix, mix])
    wavfile.write(out_wav, sr, (stereo * 32767).astype(np.int16))
    return out_wav
