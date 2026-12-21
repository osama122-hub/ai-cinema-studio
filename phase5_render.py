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
from phase2_3_visuals import (
    extract_natural_character_cutout,
    generate_free_scene_plate,
    compose_character_into_scene,
)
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


def build_shot_clip(pil_img, text, is_narrator, wav_path, settings, move="zoom_in", hold=0.6):
    aud = AudioFileClip(wav_path)
    speech_dur = max(1.0, aud.duration)
    dur = max(3.2, speech_dur + float(hold))
    w, h = settings["size"]
    words = text.split()

    base_arr = np.asarray(_grade_arr(np.asarray(pil_img), settings["lut"], settings["grain"]))
    voice_env = _extract_audio_envelope(wav_path, fps=24)
    rig = CharacterRigAnimator(base_arr)

    def anim_frame(t):
        p = min(1.0, max(0.0, t / dur))
        frame_idx = min(len(voice_env) - 1, int(t * 24))
        speak_energy = voice_env[frame_idx] if voice_env else 0.0
        acted = rig.render_animated_character(t, speak_energy, is_narrator=is_narrator)

        # Camera choreography: Zoom In, Zoom Out, or Directional Pan
        s = 1.0 + 0.12 * p if move in ("zoom_in", "pan_left", "pan_right") else 1.12 - 0.12 * p
        cw, ch = int(w / s), int(h / s)
        max_x, max_y = max(0, w - cw), max(0, h - ch)

        if move == "pan_left":
            x1 = int(max_x * (1.0 - p))
            y1 = max_y // 2
        elif move == "pan_right":
            x1 = int(max_x * p)
            y1 = max_y // 2
        else:
            x1, y1 = max_x // 2, max_y // 2

        cropped = acted[y1:y1 + ch, x1:x1 + cw]
        frame_pil = Image.fromarray(cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR))
        active_idx = int((t / speech_dur) * len(words)) if (words and t <= speech_dur) else -1
        return _draw_clean_captions(frame_pil, text if t <= speech_dur + 0.3 else "", active_idx, settings["captions"])

    clip = ImageClip(base_arr).set_duration(dur).fl(lambda gf, t: anim_frame(t)).set_audio(aud)
    return clip, aud


def _match_character_asset(speaker_name, character_assets):
    """Matches the script's speaker name to the closest uploaded natural character picture."""
    if not character_assets:
        return None, None
    target = (speaker_name or "").strip().lower()
    for cname, data in character_assets.items():
        if cname.strip().lower() == target:
            return cname, data
    for cname, data in character_assets.items():
        if target in cname.strip().lower() or cname.strip().lower() in target:
            return cname, data
    return None, None


def render_episode_video(bp, ep_data, character_assets, settings, status_cb):
    w, h = settings["size"]
    style_desc = settings["style_desc"]

    with tempfile.TemporaryDirectory() as tmp:
        clips, auds, timings, previews = [], [], [], []
        master = None
        cursor = 0.0
        try:
            # 1. Isolate uploaded natural character photos once before rendering shots
            cutouts = {}
            for cname, cdata in character_assets.items():
                status_cb(f"✂️ Preparing natural character cutout: **{cname}**...")
                cutouts[cname] = extract_natural_character_cutout(cdata["image"])

            scenes = ep_data["scenes"]
            for idx, sc in enumerate(scenes):
                sn = sc["scene_number"]
                speaker = sc.get("character_name") or sc.get("speaker_role", "Narrator")
                matched_name, matched_asset = _match_character_asset(speaker, character_assets)

                # If no exact match and shot is not explicitly Narrator-only, cast the lead uploaded character
                if matched_asset is None and "narrator" not in speaker.lower() and character_assets:
                    matched_name = next(iter(character_assets.keys()))
                    matched_asset = character_assets[matched_name]

                role = matched_asset["role"] if matched_asset else sc.get("speaker_role", "Narrator (Deep Male)")
                char_cutout = cutouts.get(matched_name) if matched_name else None
                is_narrator = (char_cutout is None) or ("narrator" in speaker.lower() and matched_name is None)

                status_cb(
                    f"🎥 Shot {sn}/{len(scenes)} ({sc.get('shot_type', 'Medium Shot')}) — "
                    f"Filming **{matched_name or 'Narrator'}** in *{sc.get('location_time', 'Scene')}*..."
                )

                # 2. Generate the scene environment plate according to the script's videography prompt
                bg_prompt = (
                    f"{sc.get('location_time', '')}. {sc.get('visual_prompt', '')}. "
                    f"{sc.get('living_background', '')}. Empty scenic background, {style_desc}"
                )
                seed = 700 + (ep_data.get("episode_number", 1) * 30) + idx
                bg_plate, bg_src = generate_free_scene_plate(bg_prompt, w, h, seed=seed)

                # 3. Composite the natural character into the scene based on shot framing
                composed_pil = compose_character_into_scene(
                    char_cutout, bg_plate, w, h, shot_type=sc.get("shot_type", "Medium Shot")
                )
                previews.append((f"Shot {sn}: {matched_name or 'Scene'} ({sc.get('shot_type', 'Medium')})", composed_pil))

                # 4. Synthesize character voice & animate facial rig
                wav_p = os.path.join(tmp, f"v_{sn}.wav")
                synthesize_character_voice(sc["dialogue"], role, sc.get("pitch_shift", "neutral"), wav_p)
                clip, aud = build_shot_clip(
                    composed_pil,
                    sc["dialogue"],
                    is_narrator,
                    wav_p,
                    settings,
                    sc.get("camera_move", "zoom_in"),
                    sc.get("hold_seconds", 0.6),
                )
                clips.append(clip)
                auds.append(aud)
                timings.append((cursor, cursor + clip.duration, sc.get("score_intensity", 1.0)))
                cursor += clip.duration

            status_cb("🎼 Mastering Multi-Character Voices, Foley & Cinematic Score...")
            master = concatenate_videoclips(clips, method="compose")
            if (settings["mood"] != "None" and settings["vol"] > 0) or settings["foley"] != "None":
                bed_p = os.path.join(tmp, "bed.wav")
                generate_foley_and_score(master.duration, settings["mood"], settings["foley"], timings, settings["vol"], bed_p)
                bed_a = AudioFileClip(bed_p).set_duration(master.duration)
                auds.append(bed_a)
                master = master.set_audio(CompositeAudioClip([master.audio, bed_a]).set_duration(master.duration))

            status_cb("🎞️ Exporting Final HD MP4 Chapter...")
            out_mp4 = os.path.join(tmp, "ep.mp4")
            master.write_videofile(out_mp4, fps=24, codec="libx264", preset="ultrafast", audio_codec="aac", logger=None)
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
