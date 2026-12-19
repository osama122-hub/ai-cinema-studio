import os
import tempfile
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFont
from moviepy.editor import (
    ImageClip, AudioFileClip, CompositeAudioClip, concatenate_videoclips
)
from config import COLOR_LUTS
from phase2_3_visuals import generate_verified_image
from phase4_audio import synthesize_character_voice, generate_foley_and_score


def _load_font(size):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(p, size=size)
        except Exception:
            pass
    return ImageFont.load_default()


def render_frame(pil_img, text, lut_name, grain_amt, cap_style):
    rm, gm, bm, contrast = COLOR_LUTS.get(lut_name, (1.0, 1.0, 1.0, 1.0))
    arr = np.asarray(pil_img.convert("RGB"), dtype=np.float32).copy()
    arr[:, :, 0] *= rm
    arr[:, :, 1] *= gm
    arr[:, :, 2] *= bm
    if grain_amt > 0:
        arr += np.random.default_rng(123).normal(0, grain_amt, (arr.shape[0], arr.shape[1], 1))
    graded = ImageEnhance.Contrast(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))).enhance(contrast)

    if cap_style == "None" or not text.strip():
        return np.asarray(graded)

    draw = ImageDraw.Draw(graded, "RGBA")
    w, h = graded.size
    if cap_style == "Cinematic Letterbox":
        bar = int(h * 0.08)
        draw.rectangle([(0, 0), (w, bar)], fill=(0, 0, 0, 255))
        draw.rectangle([(0, h - bar), (w, h)], fill=(0, 0, 0, 255))

    font = _load_font(max(20, int(w * 0.036)))
    max_w = w - int(w * 0.14)
    words, lines, cur = text.split(), [], ""
    for word in words:
        test = f"{cur} {word}".strip()
        if draw.textbbox((0, 0), test, font=font)[2] <= max_w:
            cur = test
        else:
            if cur:
                lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    lines = lines[:3]

    lh = int(font.size * 1.35)
    bh = lh * len(lines) + 28
    bb = h - int(h * 0.11)
    bt = max(int(h * 0.58), bb - bh)
    bl = int(w * 0.06)
    draw.rounded_rectangle([(bl, bt), (w - bl, bb)], radius=16, fill=(5, 8, 15, 205))

    y = bt + 14
    for line in lines:
        tw = draw.textbbox((0, 0), line, font=font)[2]
        x = (w - tw) // 2
        draw.text((x + 2, y + 2), line, font=font, fill=(0, 0, 0, 255))
        draw.text((x, y), line, font=font, fill=(255, 250, 235, 255))
        y += lh
    return np.asarray(graded)


def build_shot(img_arr, wav_path, move="zoom_in", hold=0.6):
    aud = AudioFileClip(wav_path)
    dur = max(3.5, aud.duration + float(hold))
    base = ImageClip(img_arr).set_duration(dur)

    def transform(get_frame, t):
        frame = get_frame(t)
        fh, fw = frame.shape[:2]
        p = min(1.0, max(0.0, t / dur))
        if move == "zoom_in":
            s = 1.0 + 0.10 * p
            cw, ch = int(fw / s), int(fh / s)
            x1, y1 = (fw - cw) // 2, (fh - ch) // 2
        elif move == "zoom_out":
            s = 1.10 - 0.10 * p
            cw, ch = int(fw / s), int(fh / s)
            x1, y1 = (fw - cw) // 2, (fh - ch) // 2
        else:
            cw, ch = int(fw * 0.90), int(fh * 0.90)
            y1 = (fh - ch) // 2
            x1 = int((fw - cw) * (1.0 - p if move == "pan_left" else p))
        crop = frame[y1:y1 + ch, x1:x1 + cw]
        return np.asarray(Image.fromarray(crop).resize((fw, fh), Image.Resampling.BILINEAR))

    return base.fl(transform).set_audio(aud), aud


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
                status_cb("🌍 Generating Character & Location Plates...")
                lead = next(iter(bp["characters"]))
                c_img, c_src = generate_verified_image(
                    f"Character reference sheet. {bp['characters'][lead]}. {style_desc}",
                    720, 720, 501, keys["hf"], keys["cf_id"], keys["cf_tok"]
                )
                e_img, e_src = generate_verified_image(
                    f"Empty location plate, no people. {bp['primary_location_plate']}. {style_desc}",
                    w, h, 502, keys["hf"], keys["cf_id"], keys["cf_tok"]
                )
                previews.append((f"Character: {lead} ({c_src})", c_img))
                previews.append((f"Location ({e_src})", e_img))

            scenes = ep_data["scenes"]
            for idx, sc in enumerate(scenes):
                sn = sc["scene_number"]
                role = sc["speaker_role"]
                status_cb(f"🎨 Shot {sn}/{len(scenes)} — {role} {sc['vocal_cue']}...")
                v_prompt = (
                    f"{sc['shot_type']}, {sc['location_time']}. {sc['visual_prompt']}. "
                    f"Micro-expression: {sc['micro_expression']}. Living background: {sc['living_background']}. "
                    f"Characters: {char_bible}. Style: {style_desc}"
                )
                seed = 900 + (ep_data["episode_number"] * 20) + idx
                img, src = generate_verified_image(v_prompt, w, h, seed, keys["hf"], keys["cf_id"], keys["cf_tok"])
                previews.append((f"Shot {sn} ({src})", img))

                wav_p = os.path.join(tmp, f"v_{sn}.wav")
                synthesize_character_voice(sc["dialogue"], role, sc["pitch_shift"], wav_p)
                frame = render_frame(img, sc["dialogue"], settings["lut"], settings["grain"], settings["captions"])
                clip, aud = build_shot(frame, wav_p, sc["camera_move"], sc["hold_seconds"])
                clips.append(clip)
                auds.append(aud)
                timings.append((cursor, cursor + clip.duration, sc["score_intensity"]))
                cursor += clip.duration

            status_cb("🎼 Mixing Audio, Foley & Score...")
            master = concatenate_videoclips(clips, method="compose")
            if (settings["mood"] != "None" and settings["vol"] > 0) or settings["foley"] != "None":
                bed_p = os.path.join(tmp, "bed.wav")
                generate_foley_and_score(master.duration, settings["mood"], settings["foley"], timings, settings["vol"], bed_p)
                bed_a = AudioFileClip(bed_p).set_duration(master.duration)
                auds.append(bed_a)
                master = master.set_audio(CompositeAudioClip([master.audio, bed_a]).set_duration(master.duration))

            status_cb("🎞️ Exporting Final HD MP4...")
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
