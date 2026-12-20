import os
import tempfile
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFont
from scipy.io import wavfile
from moviepy.editor import (
    ImageClip, VideoFileClip, AudioFileClip, CompositeAudioClip, concatenate_videoclips, vfx
)
from config import COLOR_LUTS
from character_rig import CharacterRigAnimator
from phase2_3_visuals import generate_verified_image, animate_shot_to_video
from phase4_audio import synthesize_character_voice, generate_foley_and_score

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

def build_shot_clip(pil_img, video_mp4, text, role_name, wav_path, settings, move="zoom_in", hold=0.6):
    aud = AudioFileClip(wav_path)
    speech_dur = max(1.0, aud.duration)
    dur = max(4.0, speech_dur + float(hold))
    w, h = settings["size"]
    words = text.split()

    # 1. Primary: Real Moving Video Clip from Free Colab T4 GPU
    if video_mp4 and os.path.exists(video_mp4):
        raw_vid = VideoFileClip(video_mp4).resize((w, h))
        if raw_vid.duration < dur:
            raw_vid = raw_vid.fx(vfx.loop, duration=dur)
        else:
            raw_vid = raw_vid.subclip(0, dur)

        def style_video_frame(get_frame, t):
            graded = _grade_arr(get_frame(t), settings["lut"], settings["grain"])
            active_idx = int((t / speech_dur) * len(words)) if (words and t <= speech_dur) else -1
            return _draw_clean_captions(graded, text if t <= speech_dur + 0.3 else "", active_idx, settings["captions"])

        clip = raw_vid.fl(style_video_frame).set_audio(aud)
        return clip, aud, raw_vid

    # 2. Backup: Self-Contained OpenCV Lip-Sync & 2.5D Parallax Rig
    base_arr = np.asarray(_grade_arr(np.asarray(pil_img), settings["lut"], settings["grain"]))
    voice_env = _extract_audio_envelope(wav_path, fps=24)
    is_narrator = "Narrator" in role_name
    rig = CharacterRigAnimator(base_arr)

    def fallback_frame(t):
        p = min(1.0, max(0.0, t / dur))
        frame_idx = min(len(voice_env) - 1, int(t * 24))
        speak_energy = voice_env[frame_idx] if voice_env else 0.0
        acted = rig.render_animated_character(t, speak_energy, is_narrator=is_narrator)

        s = 1.0 + 0.12 * p if move in ("zoom_in", "pan_left") else 1.12 - 0.12 * p
        cw, ch = int(w / s), int(h / s)
        x1, y1 = (w - cw) // 2, (h - ch) // 2
        frame_pil = Image.fromarray(cv2.resize(acted[y1:y1 + ch, x1:x1 + cw], (w, h), interpolation=cv2.INTER_LINEAR))
        active_idx = int((t / speech_dur) * len(words)) if (words and t <= speech_dur) else -1
        return _draw_clean_captions(frame_pil, text if t <= speech_dur + 0.3 else "", active_idx, settings["captions"])

    clip = ImageClip(base_arr).set_duration(dur).fl(lambda gf, t: fallback_frame(t)).set_audio(aud)
    return clip, aud, None

def render_episode_video(bp, ep_data, settings, keys, status_cb):
    w, h = settings["size"]
    style_desc = settings["style_desc"]
    char_bible = " ".join(f"{k}: {v}." for k, v in bp.get("characters", {}).items())

    with tempfile.TemporaryDirectory() as tmp:
        clips, auds, extra_vids, timings, previews = [], [], [], [], []
        master = None
        cursor = 0.0
        try:
            if settings["gen_plates"]:
                status_cb("🌍 Locking Master Character Sheet...")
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
                status_cb(f"🎨 Shot {sn}/{len(scenes)} — Generating character frame & GPU animation...")
                v_prompt = (
                    f"{sc['shot_type']}, {sc['location_time']}. LOCKED CHARACTERS: {char_bible} "
                    f"SCENE ACTION: {sc['visual_prompt']}. Micro-expression: {sc['micro_expression']}. "
                    f"Living background: {sc['living_background']}. Art style: {style_desc}"
                )
                seed = 900 + (ep_data["episode_number"] * 20) + idx
                img, src = generate_verified_image(v_prompt, w, h, seed, keys["hf"], keys["cf_id"], keys["cf_tok"])

                vid_mp4 = None
                if settings.get("colab_url", "").strip():
                    status_cb(f"🎥 Shot {sn}/{len(scenes)} — Animating real video on Free Colab T4 GPU...")
                    raw_mp4 = os.path.join(tmp, f"anim_{sn}.mp4")
                    vid_mp4 = animate_shot_to_video(
                        img, f"{sc['visual_prompt']}, {sc['micro_expression']}", keys["hf"], raw_mp4, settings["colab_url"]
                    )
                mode_tag = "Colab GPU Video" if vid_mp4 else src
                previews.append((f"Shot {sn} ({mode_tag})", img))

                wav_p = os.path.join(tmp, f"v_{sn}.wav")
                synthesize_character_voice(sc["dialogue"], role, sc["pitch_shift"], wav_p)
                clip, aud, raw_v = build_shot_clip(img, vid_mp4, sc["dialogue"], role, wav_p, settings, sc["camera_move"], sc["hold_seconds"])
                clips.append(clip)
                auds.append(aud)
                if raw_v:
                    extra_vids.append(raw_v)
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

            status_cb("🎞️ Exporting Final HD MP4 Master...")
            out_mp4 = os.path.join(tmp, "ep.mp4")
            master.write_videofile(out_mp4, fps=24, codec="libx264", audio_codec="aac", logger=None)
            with open(out_mp4, "rb") as f:
                return f.read(), float(master.duration), previews
        finally:
            if master:
                master.close()
            for c in clips:
                c.close()
            for v in extra_vids:
                v.close()
            for a in auds:
                a.close()
