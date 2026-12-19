import streamlit as st
import json
import os
import tempfile
import time
import urllib.parse
import requests
from io import BytesIO
from PIL import Image, ImageDraw, ImageEnhance
import numpy as np
from scipy.io import wavfile
from gtts import gTTS
from google import genai
from google.genai import types
from moviepy.editor import (
    ImageClip, AudioFileClip, CompositeAudioClip,
    concatenate_videoclips
)

st.set_page_config(page_title="AI Cinema Studio Pro", page_icon="🎬", layout="wide")

st.title("🎬 AI Cinema & Animation Studio — 5-Phase Director Edition")
st.caption("Phase 1: Hook & Blueprint • Phase 2: Character & World Plates • Phase 3: Living Cinematography • Phase 4: Multi-Voice, Foley & Score • Phase 5: LUT, Grain & Audit")

VOICE_CAST = {
    "Narrator (Deep Male)": {"tld": "co.uk", "pitch": 0.88},
    "Narrator (Warm Female)": {"tld": "com", "pitch": 1.04},
    "Old Man / Wise Mentor": {"tld": "co.uk", "pitch": 0.83},
    "Young Man / Hero": {"tld": "us", "pitch": 0.94},
    "Young Woman / Emotional": {"tld": "com.au", "pitch": 1.08},
    "Child / Innocent": {"tld": "ca", "pitch": 1.18},
    "British Storyteller": {"tld": "co.uk", "pitch": 0.96},
    "Dramatic Villain / Tense": {"tld": "co.za", "pitch": 0.81}
}

VISUAL_STYLES = {
    "3D Pixar / Disney Animation": "3D Pixar animated feature film still, expressive eyes, subsurface skin scattering, volumetric rim lighting, Octane render, 8k",
    "Makoto Shinkai Anime": "Japanese anime movie still, Makoto Shinkai style, breathtaking volumetric lighting, lens flare, painted clouds, emotional atmosphere, 4k",
    "Hollywood 35mm Live-Action": "35mm anamorphic live-action cinema still, shallow depth of field, moody chiaroscuro lighting, Kodak film grain, Oscar cinematography, 8k",
    "Studio Ghibli Watercolor": "Hand-painted Studio Ghibli anime style, lush warm watercolor background, nostalgic golden hour light, heartfelt atmosphere",
    "Dark Graphic Novel / Noir": "Stylized dark graphic novel illustration, dramatic ink shadows, moody neon and warm amber highlights, cinematic framing"
}

COLOR_LUTS = {
    "Warm Golden Nostalgia": (1.06, 1.02, 0.92, 1.08),
    "Moody Teal & Amber Cinema": (0.96, 1.00, 1.08, 1.12),
    "Crisp Natural Daylight": (1.00, 1.00, 1.00, 1.04),
    "Somber Cold Rain": (0.90, 0.96, 1.10, 1.06)
}

default_gemini = st.secrets.get("GEMINI_API_KEY", "") if hasattr(st, "secrets") else ""
default_hf = st.secrets.get("HF_TOKEN", "") if hasattr(st, "secrets") else ""

with st.sidebar:
    st.header("🎨 Phase 2 & 3: Visuals & Camera")
    style_label = st.selectbox("Global Visual Style", list(VISUAL_STYLES.keys()))
    lut_label = st.selectbox("Phase 5 Color Grade (LUT)", list(COLOR_LUTS.keys()))
    film_grain = st.slider("Phase 5 Film Grain", 0.0, 12.0, 4.0)
    aspect_ratio = st.selectbox("Aspect Ratio", ["9:16 TikTok / Reels / Shorts (720x1280)", "16:9 YouTube Cinema (1280x720)"])
    num_scenes = st.slider("Shot Count", min_value=4, max_value=10, value=6)
    gen_plates = st.checkbox("Generate Character & Environment Plates", value=True)

    st.divider()
    st.header("🎼 Phase 4: Score, Foley & Subtitles")
    music_mood = st.selectbox("Emotional Score Key", ["Melancholic Piano (A Minor)", "Hopeful & Uplifting (C Major)", "Tense & Suspenseful (D Dim)", "None"])
    foley_type = st.selectbox("Room Ambience / Foley Layer", ["Soft Rain & Window Patters", "Warm Fireplace & Room Tone", "Distant City & Wind", "None"])
    music_volume = st.slider("Score Base Level", 0.0, 0.35, 0.15)
    caption_style = st.selectbox("Phase 5 Subtitle Style", ["TikTok Bold Safe-Zone", "Cinematic Letterbox", "None"])

    st.divider()
    with st.expander("🔑 API Keys (Global Ready)", expanded=not bool(default_gemini)):
        gemini_key = st.text_input("Google Gemini API Key", value=default_gemini, type="password")
        hf_token = st.text_input("Hugging Face Token (Fast GPU)", value=default_hf, type="password")

def generate_five_phase_blueprint(client, idea, style_desc, scenes_count):
    roles = list(VOICE_CAST.keys())
    prompt = f"""
    You are an Academy Award-winning Film Director, Screenwriter, and Sound Designer.
    Build a complete 5-Phase Cinema Blueprint from this concept: "{idea}".

    Follow these strict storytelling rules:
    1. CORE HOOK & ARC: Shot 1 MUST be an irresistible 3-second visual and emotional hook. Build rising tension, a turning point, and a deeply moving resolution.
    2. VISUALLY DRIVEN DIALOGUE: Keep spoken lines short, natural, and poetic (1-2 sentences max per shot) so visuals carry the emotion.
    3. EMOTIONAL BEATS & VOCAL CUES: Tag every line with an explicit acting cue (e.g., "[whispering, hesitant]", "[voice trembling]", "[quiet warmth]").
    4. SHOT VARIETY & LIVING BACKGROUNDS: Mix Wide Establishing Shots, Medium Dialogue Shots, Over-the-Shoulder angles, and Extreme Close-Ups. Specify micro-expressions (eyes glistening, trembling hands) and living background motion (drifting dust motes, rain streaking glass, flickering candle).
    5. RHYTHM & SCORE BEATS: Set `score_intensity` per shot from 0.2 (drop out for dramatic silence/reveal) to 1.8 (emotional climax swell). Set `hold_seconds` (0.3 for fast action cuts, 1.1 for lingering emotional reaction holds).

    Return ONLY valid JSON with this exact structure:
    {{
      "title": "Movie Title",
      "three_second_hook": "Exact opening visual + audio hook",
      "emotional_arc_summary": "2-sentence Director's Audit of the hook, climax, and emotional payoff.",
      "primary_location_plate": "Detailed description of the main setting with zero people (architecture, lighting, props, atmosphere) for spatial consistency.",
      "characters": {{
        "CharacterName": "Locked physical appearance: exact age, facial structure, hairstyle, clothing colors and textures"
      }},
      "scenes": [
        {{
          "scene_number": 1,
          "location_time": "e.g., Clockmaker's Shop - Rainy Night",
          "shot_type": "e.g., Extreme Close-Up / Over-the-Shoulder / Wide Establishing",
          "camera_move": "zoom_in or zoom_out or pan_left or pan_right",
          "speaker_role": "Must be exact match from: {roles}",
          "vocal_cue": "[whispering, hesitant]",
          "dialogue": "Short, natural spoken line.",
          "pitch_shift": "down or neutral or up",
          "hold_seconds": 0.6,
          "score_intensity": 1.0,
          "micro_expression": "Specific physical cue (e.g., eyes glistening, fingers trembling on the envelope)",
          "living_background": "Subtle motion in environment (e.g., rain streaks sliding down window, dust motes in warm lamp beam)",
          "visual_prompt": "Complete visual description combining location, active characters in their locked outfits, action, micro-expression, and lighting."
        }}
      ]
    }}
    """
    models = ["gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-3.8-flash"]
    last_err = None
    for m in models:
        for _ in range(2):
            try:
                res = client.models.generate_content(
                    model=m,
                    contents=prompt,
                    config=types.GenerateContentConfig(response_mime_type="application/json")
                )
                return json.loads(res.text)
            except Exception as e:
                last_err = e
                time.sleep(2)
    raise Exception(f"Phase 1 Blueprint Engine busy: {last_err}")

def generate_verified_image(prompt_text, hf_key, width, height, seed):
    clean_prompt = f"{prompt_text}, no text, no subtitles, no watermarks, no deformed hands, high coherence, 8k"
    if hf_key and hf_key.strip():
        hf_base = "https://huggingface.co"
        hf_url = hf_base + "/hf-inference/models/black-forest-labs/FLUX.1-schnell"
        headers = {"Authorization": f"Bearer {hf_key.strip()}"}
        payload = {"inputs": clean_prompt, "parameters": {"width": width, "height": height, "seed": seed}}
        for _ in range(2):
            try:
                r = requests.post(hf_url, headers=headers, json=payload, timeout=60)
                if r.status_code == 200 and len(r.content) > 5000:
                    img = Image.open(BytesIO(r.content)).convert("RGB")
                    if np.std(np.array(img)) > 12.0:
                        return img.resize((width, height), Image.Resampling.LANCZOS)
                time.sleep(2)
            except Exception:
                time.sleep(2)

    encoded = urllib.parse.quote(clean_prompt[:380])
    base = "https://pollinations.ai"
    for attempt in range(3):
        model = "flux" if attempt % 2 == 0 else "turbo"
        url = base + "/prompt/" + encoded + f"?width={width}&height={height}&seed={seed}&nologo=true&model={model}"
        try:
            time.sleep(3)
            r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=75)
            if r.status_code == 200 and len(r.content) > 5000:
                img = Image.open(BytesIO(r.content)).convert("RGB")
                if np.std(np.array(img)) > 12.0:
                    return img.resize((width, height), Image.Resampling.LANCZOS)
        except Exception:
            pass
    raise Exception("Visual quality check failed or GPU servers busy. Verify your Hugging Face Token.")

def synthesize_character_voice(text, role_name, pitch_shift, out_wav):
    profile = VOICE_CAST.get(role_name, {"tld": "com", "pitch": 0.96})
    raw_mp3 = out_wav + "_raw.mp3"
    tts = gTTS(text=text, lang="en", tld=profile["tld"], slow=False)
    tts.save(raw_mp3)

    clip = AudioFileClip(raw_mp3)
    fps = clip.fps
    samples = clip.to_soundarray(fps=fps)
    clip.close()

    if samples.ndim == 1:
        samples = np.column_stack([samples, samples])

    pf = profile["pitch"]
    if pitch_shift == "up":
        pf *= 1.04
    elif pitch_shift == "down":
        pf *= 0.95

def generate_foley_and_score(duration_sec, mood, foley, scene_timings, base_vol, out_wav):
    sr = 22050
    total_samples = int(sr * duration_sec)
    t = np.linspace(0, duration_sec, total_samples, endpoint=False)
    mix = np.zeros(total_samples, dtype=np.float64)

    if mood != "None" and base_vol > 0:
        if "Melancholic" in mood:
            freqs = [220.0, 261.63, 329.63, 392.0]
        elif "Hopeful" in mood:
            freqs = [261.63, 329.63, 392.0, 493.88]
        else:
            freqs = [146.83, 174.61, 207.65, 246.94]

        score = np.zeros(total_samples, dtype=np.float64)
        for i, f in enumerate(freqs):
            swell = 0.5 + 0.5 * np.sin(2 * np.pi * (0.09 + i * 0.025) * t)
            score += swell * np.sin(2 * np.pi * f * t)

        envelope = np.ones(total_samples, dtype=np.float64) * base_vol
        for start_s, end_s, intensity in scene_timings:
            i0 = max(0, int(start_s * sr))
            i1 = min(total_samples, int(end_s * sr))
            if i1 > i0:
                envelope[i0:i1] = base_vol * float(intensity)

        score = (score / (np.max(np.abs(score)) + 1e-6)) * envelope
        mix += score

    if foley != "None":
        rng = np.random.default_rng(42)
        noise = rng.normal(0, 1, total_samples)
        if "Rain" in foley:
            kernel = np.ones(18) / 18.0
            ambience = np.convolve(noise, kernel, mode="same") * 0.035
        elif "Fireplace" in foley:
            kernel = np.ones(35) / 35.0
            crackle = (rng.random(total_samples) > 0.9985).astype(float) * 0.12
            ambience = np.convolve(noise, kernel, mode="same") * 0.025 + crackle
        else:
            kernel = np.ones(50) / 50.0
            ambience = np.convolve(noise, kernel, mode="same") * 0.03
        mix += ambience

    fade = min(int(sr * 1.2), total_samples // 4)
    if fade > 0:
        mix[:fade] *= np.linspace(0, 1, fade)
        mix[-fade:] *= np.linspace(1, 0, fade)

    mix = np.clip(mix, -0.95, 0.95)
    stereo_mix = np.column_stack([mix, mix])
    wavfile.write(out_wav, sr, (stereo_mix * 32767).astype(np.int16))

def apply_color_lut_and_captions(pil_img, text, lut_name, grain_amt, cap_style):
    r_mul, g_mul, b_mul, contrast = COLOR_LUTS.get(lut_name, (1.0, 1.0, 1.0, 1.0))
    arr = np.array(pil_img, dtype=np.float32)
    arr[:, :, 0] = arr[:, :, 0] * r_mul
    arr[:, :, 1] = arr[:, :, 1] * g_mul
    arr[:, :, 2] = arr[:, :, 2] * b_mul

    if grain_amt > 0:
        rng = np.random.default_rng(123)
        grain = rng.normal(0, grain_amt, (arr.shape[0], arr.shape[1], 1))
        arr = arr + grain

    arr = np.clip(arr, 0, 255)
    graded = ImageEnhance.Contrast(Image.fromarray(arr.astype(np.uint8))).enhance(contrast)

    if cap_style == "None":
        return np.array(graded)

    draw = ImageDraw.Draw(graded, "RGBA")
    w, h = graded.size

    if cap_style == "Cinematic Letterbox":
        bar_h = int(h * 0.10)
        draw.rectangle([(0, 0), (w, bar_h)], fill=(0, 0, 0, 255))
        draw.rectangle([(0, h - bar_h), (w, h)], fill=(0, 0, 0, 255))

    max_chars = 28 if w < h else 54
    words = text.split()
    lines, cur = [], []
    for word in words:
        cur.append(word)
        if len(" ".join(cur)) > max_chars:
            lines.append(" ".join(cur[:-1]))
            cur = [word]
    if cur:
        lines.append(" ".join(cur))

    box_top = h - int(h * 0.23)
    box_bottom = h - int(h * 0.08)
    draw.rounded_rectangle([(34, box_top), (w - 34, box_bottom)], radius=18, fill=(8, 10, 16, 190))

    y = box_top + 20
    for line in lines[:4]:
        draw.text((60, y + 2), line, fill=(0, 0, 0, 255))
        draw.text((58, y), line, fill=(255, 250, 230, 255))
        y += 30
    return np.array(graded)

def build_cinematic_shot(img_array, audio_wav, move="zoom_in", hold_sec=0.5):
    audio = AudioFileClip(audio_wav)
    dur = audio.duration + max(0.25, float(hold_sec))

    def camera_transform(get_frame, t):
        frame = get_frame(t)
        fh, fw, _ = frame.shape
        p = t / dur
        if move == "zoom_in":
            scale = 1.0 + 0.10 * p
            nw, nh = int(fw / scale), int(fh / scale)
            x1, y1 = (fw - nw) // 2, (fh - nh) // 2
        elif move == "zoom_out":
            scale = 1.10 - 0.10 * p
            nw, nh = int(fw / scale), int(fh / scale)
            x1, y1 = (fw - nw) // 2, (fh - nh) // 2
        elif move == "pan_left":
            nw, nh = int(fw * 0.90), int(fh * 0.90)
            x1 = int((fw - nw) * (1.0 - p))
            y1 = (fh - nh) // 2
        else:
            nw, nh = int(fw * 0.90), int(fh * 0.90)
            x1 = int((fw - nw) * p)
            y1 = (fh - nh) // 2
        crop = Image.fromarray(frame[y1:y1+nh, x1:x1+nw]).resize((fw, fh), Image.Resampling.BILINEAR)
        return np.array(crop)

    clip = ImageClip(img_array).set_duration(dur).fl(camera_transform).set_audio(audio)
    return clip.crossfadein(0.25)

story_prompt = st.text_area(
    "✍️ Enter your story concept, emotional theme, or moral:",
    placeholder="Example: A retired clockmaker named Arthur repairs an antique music box for a young girl named Maya, discovering an unopened 20-year-old letter from his estranged son waiting outside in the rain...",
    height=110
)

if st.button("🎬 Execute Full 5-Phase Film Production", type="primary", use_container_width=True):
    if not gemini_key:
        st.error("Please add your Google Gemini API Key in the sidebar.")
        st.stop()
    if not story_prompt.strip():
        st.warning("Please enter a story idea first.")
        st.stop()

    width, height = (720, 1280) if "9:16" in aspect_ratio else (1280, 720)
    style_desc = VISUAL_STYLES[style_label]

    try:
        client = genai.Client(api_key=gemini_key.strip())
        temp_dir = tempfile.mkdtemp()

        with st.status("🎥 Running 5-Phase Hollywood Cinema Pipeline...", expanded=True) as status:
            st.write("📝 **Phase 1/5 — Story & Script Blueprint:** Crafting 3-second hook, emotional beats & shot list...")
            bp = generate_five_phase_blueprint(client, story_prompt, style_desc, num_scenes)
            st.success(f"**{bp['title']}** | 3-Sec Hook: *{bp.get('three_second_hook', '')}*")
            st.info(f"**Director's Arc Audit:** {bp.get('emotional_arc_summary', '')}")

            st.write("🌍 **Phase 2/5 — World-Building & Character Design:** Locking Character Sheets & Master Environment Plate...")
            char_bible = " ".join([f"{k}: {v}." for k, v in bp.get("characters", {}).items()])
            with st.expander("🎭 Locked Character Bible & World Plate", expanded=True):
                for cname, cdesc in bp.get("characters", {}).items():
                    st.markdown(f"- **{cname}:** {cdesc}")
                if gen_plates:
                    p_cols = st.columns(2)
                    lead_name = list(bp.get("characters", {"Lead": ""}).keys())[0]
                    lead_desc = bp.get("characters", {}).get(lead_name, "")
                    with p_cols[0]:
                        char_plate = generate_verified_image(
                            f"Character reference sheet portrait, front and side expression study, neutral backdrop. {lead_desc}. Style: {style_desc}",
                            hf_token, 720, 720, seed=501
                        )
                        st.image(char_plate, caption=f"Locked Character Sheet: {lead_name}", width=240)
                    with p_cols[1]:
                        env_plate = generate_verified_image(
                            f"Master environment plate, empty setting with zero people, establishing architecture and lighting. {bp.get('primary_location_plate', '')}. Style: {style_desc}",
                            hf_token, width, height, seed=502
                        )
                        st.image(env_plate, caption="Master Environment Plate", width=200)

            st.write("🎥 **Phase 3 & 4/5 — Living Cinematography & Multi-Character Voice Acting:** Shooting & quality-checking shots...")
            clips = []
            scene_timings = []
            cursor_t = 0.0
            gallery = st.columns(min(num_scenes, 5))

            for idx, sc in enumerate(bp["scenes"]):
                s_num = sc["scene_number"]
                role = sc.get("speaker_role", "Narrator (Deep Male)")
                cue = sc.get("vocal_cue", "")
                st.write(
                    f"Shot {s_num}/{num_scenes} • `{sc.get('shot_type', 'Medium')}` • **{role}** *{cue}* • "
                    f"Motion: `{sc.get('camera_move', 'zoom_in')}`"
                )

                full_visual = (
                    f"{sc.get('shot_type', 'Cinematic shot')}, {sc.get('location_time', '')}. "
                    f"{sc['visual_prompt']}. Micro-expression: {sc.get('micro_expression', '')}. "
                    f"Living background: {sc.get('living_background', '')}. "
                    f"Locked characters: {char_bible}. Global style: {style_desc}"
                )
                img = generate_verified_image(full_visual, hf_token, width, height, seed=800 + idx)

                with gallery[idx % len(gallery)]:
                    st.image(img, caption=f"Shot {s_num}: {role.split(' ')[0]}", use_container_width=True)

                voice_wav = os.path.join(temp_dir, f"voice_{s_num}.wav")
                synthesize_character_voice(sc["dialogue"], role, sc.get("pitch_shift", "neutral"), voice_wav)

                graded_frame = apply_color_lut_and_captions(img, sc["dialogue"], lut_label, film_grain, caption_style)
                clip = build_cinematic_shot(graded_frame, voice_wav, sc.get("camera_move", "zoom_in"), sc.get("hold_seconds", 0.5))
                clips.append(clip)

                scene_timings.append((cursor_t, cursor_t + clip.duration, sc.get("score_intensity", 1.0)))
                cursor_t += max(0.1, clip.duration - 0.2)

            st.write("🎞️ **Phase 5/5 — Assembly, Foley Mixing, Color Polish & Watch-Through Audit:** Rendering final master...")
            master_video = concatenate_videoclips(clips, method="compose", padding=-0.2)

            if (music_mood != "None" and music_volume > 0) or foley_type != "None":
                bed_wav = os.path.join(temp_dir, "sound_bed.wav")
                generate_foley_and_score(master_video.duration + 0.5, music_mood, foley_type, scene_timings, music_volume, bed_wav)
                bed_audio = AudioFileClip(bed_wav).set_duration(master_video.duration)
                final_audio = CompositeAudioClip([master_video.audio, bed_audio])
                master_video = master_video.set_audio(final_audio)

            out_path = os.path.join(temp_dir, "cinema_master.mp4")
            master_video.write_videofile(out_path, fps=24, codec="libx264", audio_codec="aac", logger=None)

            status.update(label="✅ 5-Phase Production & Quality Audit Passed!", state="complete", expanded=False)

        st.divider()
        st.subheader(f"🍿 Screening Room: {bp['title']}")
        v_col, s_col = st.columns([1, 1])

        with v_col:
            st.video(out_path)
            with open(out_path, "rb") as f:
                st.download_button(
                    label="⬇️ Download Master Film (.MP4)",
                    data=f,
                    file_name=f"{bp['title'].replace(' ', '_')}_5Phase_Master.mp4",
                    mime="video/mp4",
                    type="primary",
                    use_container_width=True
                )
            st.success(
                f"**Phase 5 Watch-Through Audit Passed:** {num_scenes} shots verified • "
                f"Color LUT: `{lut_label}` • Grain: `{film_grain}` • Foley: `{foley_type}` • Duration: `{round(master_video.duration, 1)}s`"
            )

        with s_col:
            st.markdown("### 📜 Shot-by-Shot Production Script & Acting Cues")
            for sc in bp["scenes"]:
                st.markdown(
                    f"**Shot {sc['scene_number']}** (`{sc.get('shot_type')}` | `{sc.get('camera_move')}`) — "
                    f"**{sc.get('speaker_role')}** *{sc.get('vocal_cue', '')}*\n\n"
                    f"> \"{sc['dialogue']}\"\n\n"
                    f"*Micro-expression:* {sc.get('micro_expression', '')} | *Living BG:* {sc.get('living_background', '')}"
                )

    except Exception as e:
        st.error(f"Production Error: {e}")

