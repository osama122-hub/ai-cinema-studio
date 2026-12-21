import os
import subprocess
import tempfile
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFont
from scipy.io import wavfile
from moviepy.editor import (
    ImageClip, AudioFileClip, CompositeAudioClip, concatenate_videoclips
)
from config import COLOR_LUTS
from character_rig import CharacterRigAnimator
from phase4_audio import generate_foley_and_score

def _load_font(size):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(p, size=size)
        except Exception:
            pass
    return ImageFont.load_default()

def _grade_arr(arr_rgb, lut_name, grain_amt):
    rm, gm, bm, contrast = COLOR_LUTS.get(lut_name, (1.0, 1.0, 1.0, 1.0))
    arr = arr_rgb.astype(np.float32).copy()
    arr[:, :, 0] *= rm
    arr[:, :, 1] *= gm
    arr[:, :, 2] *= bm
    if grain_amt > 0:
        arr += np.random.default_rng(123).normal(0, grain_amt, (arr.shape[0], arr.shape[1], 1))
    return ImageEnhance.Contrast(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))).enhance(contrast)

def _extract_audio_envelope(wav_path, fps=16):
    sr, data = wavfile.read(wav_path)
    mono = data.mean(axis=1) if data.ndim > 1 else data.astype(np.float32)
    mono = np.abs(mono) / (np.max(np.abs(mono)) + 1e-6)
    step = max(1, int(sr / fps))
    return [float(np.mean(mono[i:i + step])) for i in range(0, len(mono), step)]

def _draw_clean_captions(pil_img, text, active_word_idx, cap_style):
    if cap_style == "None" or not text.strip():
        return np.asarray(pil_img)

    img = pil_img.copy()
    draw = ImageDraw.Draw(img, "RGBA")
    w, h = img.size

    if cap_style == "Cinematic Letterbox":
        bar = int(h * 0.08)
        draw.rectangle([(0, 0), (w, bar)], fill=(0, 0, 0, 255))
        draw.rectangle([(0, h - bar), (w, h)], fill=(0, 0, 0, 255))

    font = _load_font(max(22, int(w * 0.040)))
    max_w = w - int(w * 0.14)
    words = text.split()
    lines, cur = [], []
    for idx, word in enumerate(words):
        test_str = " ".join([x[1] for x in cur] + [word])
        if draw.textbbox((0, 0), test_str, font=font)[2] <= max_w:
            cur.append((idx, word))
        else:
            if cur:
                lines.append(cur)
            cur = [(idx, word)]
    if cur:
        lines.append(cur)
    lines = lines[:3]

    lh = int(font.size * 1.38)
    y = h - int(h * 0.13) - (lh * len(lines))
    space_w = draw.textbbox((0, 0), " ", font=font)[2]

    for line_items in lines:
        full_line = " ".join(x[1] for x in line_items)
        tw = draw.textbbox((0, 0), full_line, font=font)[2]
        x = (w - tw) // 2
        for w_idx, w_str in line_items:
            color = (255, 215, 64, 255) if w_idx == active_word_idx else (255, 255, 255, 255)
            for ox, oy in ((-2, 2), (2, 2), (-2, -2), (2, -2)):
                draw.text((x + ox, y + oy), w_str, font=font, fill=(0, 0, 0, 230))
            draw.text((x, y), w_str, font=font, fill=color)
            x += draw.textbbox((0, 0), w_str, font=font)[2] + space_w
        y += lh
    return np.asarray(img)

def build_shot_clip(pil_img, text, is_narrator, wav_path, settings, move="zoom_in", hold=0.45):
    fps = 16
    aud = AudioFileClip(wav_path)
    speech_dur = max(1.0, aud.duration)
    dur = max(2.8, speech_dur + float(hold))
    w, h = settings["size"]
    words = text.split()

    base_arr = np.asarray(_grade_arr(np.asarray(pil_img.resize((w, h))), settings["lut"], settings["grain"]))
    voice_env = _extract_audio_envelope(wav_path, fps=fps)
    rig = CharacterRigAnimator(base_arr)

    def anim_frame(t):
        p = min(1.0, max(0.0, t / dur))
        frame_idx = min(len(voice_env) - 1, int(t * fps))
        speak_energy = voice_env[frame_idx] if voice_env else 0.0
        acted = rig.render_animated_character(t, speak_energy, is_narrator=is_narrator)

        s = 1.0 + 0.08 * p if move in ("zoom_in", "pan_left", "pan_right") else 1.08 - 0.08 * p
        cw, ch = int(w / s), int(h / s)
        max_x, max_y = max(0, w - cw), max(0, h - ch)

        if move == "pan_left":
            x1, y1 = int(max_x * (1.0 - p)), max_y // 2
        elif move == "pan_right":
            x1, y1 = int(max_x * p), max_y // 2
        else:
            x1, y1 = max_x // 2, max_y // 2

        cropped = acted[y1:y1 + ch, x1:x1 + cw]
        frame_pil = Image.fromarray(cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR))
        active_idx = int((t / speech_dur) * len(words)) if (words and t <= speech_dur) else -1
        return _draw_clean_captions(frame_pil, text if t <= speech_dur + 0.3 else "", active_idx, settings["captions"])

    clip = ImageClip(base_arr).set_duration(dur).fl(lambda gf, t: anim_frame(t)).set_audio(aud)
    return clip, aud

def render_from_saved_assets(scenes, saved_images, saved_audio_bytes, settings, status_cb):
    """Step 4: Assembles final movie directly from saved scene images + saved voice tracks."""
    with tempfile.TemporaryDirectory() as tmp:
        clips, auds, timings = [], [], []
        master = None
        cursor = 0.0
        try:
            for idx, sc in enumerate(scenes):
                sn = sc["scene_number"]
                status_cb(f"🎞️ Animating & Rendering Shot {sn}/{len(scenes)} ({sc.get('character_name', 'Scene')})...")

                pil_img = saved_images[sn]
                wav_p = os.path.join(tmp, f"voice_{sn}.wav")
                with open(wav_p, "wb") as wf:
                    wf.write(saved_audio_bytes[sn])

                is_narrator = (sc.get("character_name", "").strip().lower() == "narrator")
                clip, aud = build_shot_clip(
                    pil_img,
                    sc["dialogue"],
                    is_narrator,
                    wav_p,
                    settings,
                    move=sc.get("camera_move", "zoom_in"),
                    hold=sc.get("hold_seconds", 0.45),
                )
                clips.append(clip)
                auds.append(aud)
                timings.append((cursor, cursor + clip.duration, 1.0))
                cursor += clip.duration

            status_cb("🎼 Mixing Voices, Foley & Cinematic Score...")
            master = concatenate_videoclips(clips, method="compose")
            if (settings["mood"] != "None" and settings["vol"] > 0) or settings["foley"] != "None":
                bed_p = os.path.join(tmp, "bed.wav")
                generate_foley_and_score(master.duration, settings["mood"], settings["foley"], timings, settings["vol"], bed_p)
                bed_a = AudioFileClip(bed_p).set_duration(master.duration)
                auds.append(bed_a)
                master = master.set_audio(CompositeAudioClip([master.audio, bed_a]).set_duration(master.duration))

            status_cb("📦 Encoding Final Master MP4...")
            out_mp4 = os.path.join(tmp, "final_movie.mp4")
            master.write_videofile(out_mp4, fps=16, codec="libx264", preset="ultrafast", audio_codec="aac", logger=None)
            with open(out_mp4, "rb") as f:
                return f.read(), float(master.duration)
        finally:
            if master:
                master.close()
            for c in clips:
                c.close()
            for a in auds:
                a.close()
