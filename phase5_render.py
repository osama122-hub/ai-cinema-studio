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
from phase2_3_visuals import generate_verified_image
from phase4_audio import synthesize_character_voice, generate_foley_and_score

def _load_font(size):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(p, size=size)
        except Exception:
            pass
    return ImageFont.load_default()

def _grade_pil(pil_img, lut_name, grain_amt):
    rm, gm, bm, contrast = COLOR_LUTS.get(lut_name, (1.0, 1.0, 1.0, 1.0))
    arr = np.asarray(pil_img.convert("RGB"), dtype=np.float32).copy()
    arr[:, :, 0] *= rm
    arr[:, :, 1] *= gm
    arr[:, :, 2] *= bm
    if grain_amt > 0:
        arr += np.random.default_rng(123).normal(0, grain_amt, (arr.shape[0], arr.shape[1], 1))
    return ImageEnhance.Contrast(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))).enhance(contrast)

def _extract_audio_envelope(wav_path, fps=24):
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

    font = _load_font(max(24, int(w * 0.042)))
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
    y = h - int(h * 0.14) - (lh * len(lines))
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

def build_self_owned_shot(graded_pil, text, role_name, wav_path, settings, move="zoom_in", hold=0.6, seed=10):
    aud = AudioFileClip(wav_path)
    speech_dur = max(1.0, aud.duration)
    dur = max(4.0, speech_dur + float(hold))
    base_arr = np.asarray(graded_pil)
    fh, fw = base_arr.shape[:2]
    words = text.split()
    voice_env = _extract_audio_envelope(wav_path, fps=24)
    is_narrator = "Narrator" in role_name
    rig = CharacterRigAnimator(base_arr)

    yy, xx = np.mgrid[0:fh, 0:fw]
    subject_mask = np.exp(-(((xx - fw * 0.5) / (fw * 0.38)) ** 2 + ((yy - fh * 0.48) / (fh * 0.40)) ** 2))
    subject_mask = subject_mask[:, :, None].astype(np.float32)

    rng = np.random.default_rng(seed)
    px = rng.integers(0, fw, size=35)
    py = rng.integers(0, fh, size=35)
    vx = rng.uniform(-16, -5, size=35) if settings["foley"] == "Rain" else rng.uniform(-8, 8, size=35)
    vy = rng.uniform(160, 280, size=35) if settings["foley"] == "Rain" else rng.uniform(12, 36, size=35)

    def make_frame(t):
        p = min(1.0, max(0.0, t / dur))
        frame_idx = min(len(voice_env) - 1, int(t * 24))
        speak_energy = voice_env[frame_idx] if voice_env else 0.0
        acted = rig.render_animated_character(t, speak_energy, is_narrator=is_narrator)

        bg_scale = 1.0 + 0.07 * p if move in ("zoom_in", "pan_left") else 1.07 - 0.07 * p
        bg_w, bg_h = int(fw / bg_scale), int(fh / bg_scale)
        bx1 = max(0, min(fw - bg_w, int((fw - bg_w) * (0.5 + (0.20 * (p - 0.5) if "pan" in move else 0.0)))))
        by1 = (fh - bg_h) // 2
        bg_layer = cv2.resize(base_arr[by1:by1 + bg_h, bx1:bx1 + bg_w], (fw, fh), interpolation=cv2.INTER_LINEAR)

        breath = np.sin(2 * np.pi * 0.45 * t) * 2.5
        fg_scale = 1.02 + 0.13 * p + (speak_energy * 0.02)
        fg_w, fg_h = int(fw / fg_scale), int(fh / fg_scale)
        fx1 = max(0, min(fw - fg_w, (fw - fg_w) // 2))
        fy1 = max(0, min(fh - fg_h, int((fh - fg_h) // 2 + breath)))
        fg_layer = cv2.resize(acted[fy1:fy1 + fg_h, fx1:fx1 + fg_w], (fw, fh), interpolation=cv2.INTER_LINEAR)

        comp = (fg_layer * subject_mask + bg_layer * (1.0 - subject_mask)).astype(np.uint8)
        frame_pil = Image.fromarray(comp)

        if settings["foley"] != "None":
            p_draw = ImageDraw.Draw(frame_pil, "RGBA")
            for i in range(35):
                cx = int((px[i] + vx[i] * t) % fw)
                cy = int((py[i] + vy[i] * t) % fh)
                if settings["foley"] == "Rain":
                    p_draw.line([(cx, cy), (cx - 3, cy + 15)], fill=(210, 230, 255, 80), width=2)
                else:
                    p_draw.ellipse([(cx, cy), (cx + 3, cy + 3)], fill=(255, 248, 220, 55))

        active_idx = int((t / speech_dur) * len(words)) if (words and t <= speech_dur) else -1
        return _draw_clean_captions(frame_pil, text if t <= speech_dur + 0.3 else "", active_idx, settings["captions"])

    clip = ImageClip(base_arr).set_duration(dur).fl(lambda gf, t: make_frame(t)).set_audio(aud)
    return clip, aud

def render_episode_video(bp, ep_data, settings, keys, status_cb):
    w, h = settings["size"]
    style_desc = settings["style_desc"]
    char_bible = " ".join(f"{k}: {v}." for k, v in bp.get("characters", {}).items())

    with tempfile.TemporaryDirectory() as tmp:
        clips, auds, timings, previews = [], [], [], []
        master = None
        cursor = 0.0
        try:
            if settings["gen_plates"]:
                status_cb("🌍 Locking Master Character Reference Sheet...")
                lead = next(iter(bp["characters"]))
                c_img, c_src = generate_verified_image(
                    f"Character reference sheet portrait. {bp['characters'][lead]}. {style_desc}",
                    720, 720, 501, keys["hf"], keys["cf_id"], keys["cf_tok"]
                )
                previews.append((f"Character: {lead} ({c_src})", c_img))

            scenes = ep_data["scenes"]
            for idx, sc in enumerate(scenes):
                sn = sc["scene_number"]
                role = sc["speaker_role"]
                status_cb(f"🎨 Shot {sn}/{len(scenes)} — Rigging facial lip-sync, eye blinks & {role} voice...")
                v_prompt = (
                    f"{sc['shot_type']}, {sc['location_time']}. LOCKED CHARACTERS: {char_bible} "
                    f"SCENE ACTION: {sc['visual_prompt']}. Micro-expression: {sc['micro_expression']}. "
                    f"Living background: {sc['living_background']}. Art style: {style_desc}"
                )
                seed = 900 + (ep_data["episode_number"] * 20) + idx
                img, src = generate_verified_image(v_prompt, w, h, seed, keys["hf"], keys["cf_id"], keys["cf_tok"])
                previews.append((f"Shot {sn} ({src})", img))

                wav_p = os.path.join(tmp, f"v_{sn}.wav")
                synthesize_character_voice(sc["dialogue"], role, sc["pitch_shift"], wav_p)
                graded_pil = _grade_pil(img, settings["lut"], settings["grain"])
                clip, aud = build_self_owned_shot(
                    graded_pil, sc["dialogue"], role, wav_p, settings, sc["camera_move"], sc["hold_seconds"], seed=sn
                )
                clips.append(clip)
                auds.append(aud)
                timings.append((cursor, cursor + clip.duration, sc["score_intensity"]))
                cursor += clip.duration

            status_cb("🎼 Mastering Multi-Character Voices, Foley & Score...")
            master = concatenate_videoclips(clips, method="compose")
            if (settings["mood"] != "None" and settings["vol"] > 0) or settings["foley"] != "None":
                bed_p = os.path.join(tmp, "bed.wav")
                generate_foley_and_score(master.duration, settings["mood"], settings["foley"], timings, settings["vol"], bed_p)
                bed_a = AudioFileClip(bed_p).set_duration(master.duration)
                auds.append(bed_a)
                master = master.set_audio(CompositeAudioClip([master.audio, bed_a]).set_duration(master.duration))

            status_cb("🎞️ Exporting Final HD MP4 Chapter...")
            out_mp4 = os.path.join(tmp, "ep.mp4")
            master.write_videofile(out_mp4, fps=24, codec="libx264", audio_codec="aac", logger=None)
            with open(out_mp4, "rb") as f:
                return f.read(), float(master.duration), previews
        finally:
            if master:
                master.close()
            for c in clips:
                c.close()
            for a in auds:
                a.close()

def merge_movie_chapters(chapter_bytes_list):
    """Zero-RAM FFmpeg stream-copy merger to combine unlimited chapters into one long movie."""
    with tempfile.TemporaryDirectory() as tmp:
        list_txt = os.path.join(tmp, "chapters.txt")
        with open(list_txt, "w", encoding="utf-8") as lf:
            for idx, b_data in enumerate(chapter_bytes_list):
                p = os.path.join(tmp, f"part_{idx}.mp4")
                with open(p, "wb") as pf:
                    pf.write(b_data)
                lf.write(f"file '{p}'\n")
        merged_mp4 = os.path.join(tmp, "full_feature_movie.mp4")
        subprocess.run(
            ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", list_txt, "-c", "copy", merged_mp4],
            capture_output=True,
            check=True,
        )
        with open(merged_mp4, "rb") as f:
            return f.read()
