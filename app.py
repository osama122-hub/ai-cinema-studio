import streamlit as st
import json
import os
import tempfile
import time
import urllib.parse
import requests
from io import BytesIO
from PIL import Image, ImageDraw
import numpy as np
from scipy.io import wavfile
from gtts import gTTS
from google import genai
from google.genai import types
from moviepy.editor import (
    ImageClip, AudioFileClip, CompositeAudioClip,
    concatenate_videoclips
)

st.set_page_config(page_title="AI Cinema Studio Global", page_icon="🎬", layout="wide")

st.title("🎬 AI Cinema & Animation Studio")
st.caption("Complete End-to-End Storyteller • Multi-Character Voice Acting • Consistent Visuals • Dynamic Cinematography • Emotional Score")

VOICE_CAST = {
    "Narrator (Deep Male)": {"tld": "co.uk", "pitch_factor": 0.88},
    "Narrator (Warm Female)": {"tld": "com", "pitch_factor": 1.04},
    "Old Man / Wise Mentor": {"tld": "co.uk", "pitch_factor": 0.84},
    "Young Man / Hero": {"tld": "us", "pitch_factor": 0.94},
    "Young Woman / Emotional": {"tld": "com.au", "pitch_factor": 1.08},
    "Child / Innocent": {"tld": "ca", "pitch_factor": 1.18},
    "British Storyteller": {"tld": "co.uk", "pitch_factor": 0.96},
    "Dramatic Villain / Tense": {"tld": "co.za", "pitch_factor": 0.82}
}

VISUAL_STYLES = {
    "3D Pixar / Disney Animation": "3D Pixar animated movie still, expressive big eyes, subsurface skin scattering, volumetric rim lighting, Octane render, 8k masterpiece",
    "Makoto Shinkai Anime": "Japanese anime movie still, Makoto Shinkai style, breathtaking lighting, lens flare, painted clouds, rich emotional atmosphere, 4k",
    "Hollywood Live-Action Cinema": "35mm anamorphic cinema still, shallow depth of field, moody chiaroscuro lighting, film grain, Oscar-winning cinematography, 8k",
    "Dark Graphic Novel / Noir": "Stylized dark graphic novel illustration, dramatic ink shadows, moody neon and warm amber highlights, cinematic framing",
    "Studio Ghibli Watercolor": "Hand-painted Studio Ghibli anime style, lush warm watercolor background, nostalgic golden hour light, heartfelt atmosphere"
}

# Load global secrets if configured so public visitors can use the app with 1 click
default_gemini = st.secrets.get("GEMINI_API_KEY", "") if hasattr(st, "secrets") else ""
default_hf = st.secrets.get("HF_TOKEN", "") if hasattr(st, "secrets") else ""

with st.sidebar:
    st.header("🎨 Direction & Aesthetics")
    style_label = st.selectbox("Animation / Film Style", list(VISUAL_STYLES.keys()))
    aspect_ratio = st.selectbox("Video Format", ["9:16 TikTok / Reels / Shorts (720x1280)", "16:9 YouTube Cinema (1280x720)"])
    num_scenes = st.slider("Number of Scenes", min_value=4, max_value=10, value=6)

    st.divider()
    st.header("🎼 Audio & Subtitles")
    music_mood = st.selectbox("Background Score Mood", ["Melancholic Piano (Sad/Deep)", "Hopeful & Uplifting", "Tense & Suspenseful", "None"])
    music_volume = st.slider("Background Music Level", 0.0, 0.35, 0.14)
    caption_style = st.selectbox("Caption Style", ["TikTok Bold Center-Bottom", "Cinematic Letterbox", "None"])

    st.divider()
    with st.expander("🔑 API Keys (Optional if Global Keys Set)", expanded=not bool(default_gemini)):
        gemini_key = st.text_input("Google Gemini API Key", value=default_gemini, type="password")
        hf_token = st.text_input("Hugging Face Token (Fast GPU)", value=default_hf, type="password")

def generate_studio_script(client, idea, style_desc, scenes_count):
    available_roles = list(VOICE_CAST.keys())
    prompt = f"""
    You are an Academy Award-winning film director, screenwriter, and voice casting director.
    Create a deeply emotional, high-retention short film script from this concept: "{idea}".

    Rules:
    1. Review and polish every single word so the pacing, silence, and emotional subtext hit hard.
    2. Define up to 3 recurring characters with LOCKED visual descriptions (exact age, ethnicity, hair, clothing colors) so they look identical in every scene.
    3. Break the story into exactly {scenes_count} cinematic shots.
    4. Assign each line to the best speaker from this exact list: {available_roles}.
    5. Choose vocal delivery pitch (e.g. "-8Hz" for somber/deep, "+0Hz" for natural, "+6Hz" for urgent/child) and rate (e.g. "-12%" for slow emotional weight, "+0%" for normal, "+8%" for tension).

    Return ONLY valid JSON with this structure:
    {{
      "title": "Movie Title",
      "logline": "One-sentence emotional hook",
      "director_notes": "2-sentence breakdown of the emotional arc and sound/camera direction.",
      "characters": {{
        "CharacterName": "Exact unchanging physical appearance and outfit description"
      }},
      "scenes": [
        {{
          "scene_number": 1,
          "speaker_role": "One role from the allowed list",
          "dialogue": "1-2 powerful spoken sentences.",
          "emotion": "e.g. tearful, trembling hope, quiet grief, warm relief",
          "pitch": "-5Hz",
          "rate": "-8%",
          "camera_move": "zoom_in or zoom_out or pan_left or pan_right",
          "shot_type": "e.g. Extreme Close-Up, Wide Establishing Shot, Over-the-Shoulder",
          "visual_prompt": "Detailed scene description including which characters are present, their exact outfits, facial expressions, lighting, and setting."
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
    raise Exception(f"Script Engine busy: {last_err}")

def generate_scene_visual(prompt_text, hf_key, width, height, seed):
    clean_prompt = f"{prompt_text}, no text, no subtitles, no watermark, ultra detailed"

    if hf_key and hf_key.strip():
        hf_base = "https://huggingface.co"
        hf_url = hf_base + "/hf-inference/models/black-forest-labs/FLUX.1-schnell"
        headers = {"Authorization": f"Bearer {hf_key.strip()}"}
        payload = {
            "inputs": clean_prompt,
            "parameters": {"width": width, "height": height, "seed": seed}
        }
        for _ in range(2):
            try:
                r = requests.post(hf_url, headers=headers, json=payload, timeout=60)
                if r.status_code == 200:
                    return Image.open(BytesIO(r.content)).convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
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
            if r.status_code == 200 and r.content:
                return Image.open(BytesIO(r.content)).convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
        except Exception:
            pass

    raise Exception("Visual servers are currently busy. Please verify your Hugging Face Token.")

def synthesize_dialogue(text, role_name, rate_str, pitch_str, out_mp3):
    profile = VOICE_CAST.get(role_name, {"tld": "com", "pitch_factor": 0.95})
    raw_mp3 = out_mp3 + "_raw.mp3"
    tts = gTTS(text=text, lang="en", tld=profile["tld"], slow=False)
    tts.save(raw_mp3)

    clip = AudioFileClip(raw_mp3)
    fps = clip.fps
    samples = clip.to_soundarray(fps=fps)
    clip.close()

    pf = profile["pitch_factor"]
    if isinstance(pitch_str, str) and pitch_str.startswith("+"):
        pf *= 1.04
    elif isinstance(pitch_str, str) and pitch_str.startswith("-"):
        pf *= 0.96

    indices = np.round(np.arange(0, len(samples), pf)).astype(int)
    indices = indices[indices < len(samples)]
    shifted = samples[indices]

    tmp_wav = out_mp3 + ".wav"
    wavfile.write(tmp_wav, fps, (shifted * 32767).astype(np.int16))
    final_clip = AudioFileClip(tmp_wav)
    final_clip.write_audiofile(out_mp3, logger=None)
    final_clip.close()

def generate_ambient_score(duration_sec, mood, out_wav):
    sr = 22050
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    if mood == "Melancholic Piano (Sad/Deep)":
        freqs = [220.0, 261.63, 329.63, 392.0]
    elif mood == "Hopeful & Uplifting":
        freqs = [261.63, 329.63, 392.0, 493.88]
    else:
        freqs = [146.83, 174.61, 207.65, 246.94]

    audio = np.zeros_like(t)
    for i, f in enumerate(freqs):
        swell = 0.5 + 0.5 * np.sin(2 * np.pi * (0.08 + i * 0.02) * t)
        audio += swell * np.sin(2 * np.pi * f * t)

    fade_len = min(int(sr * 1.5), len(audio) // 4)
    audio[:fade_len] *= np.linspace(0, 1, fade_len)
    audio[-fade_len:] *= np.linspace(1, 0, fade_len)
    audio = audio / (np.max(np.abs(audio)) + 1e-6)
    wavfile.write(out_wav, sr, (audio * 32767 * 0.6).astype(np.int16))

def render_styled_frame(pil_img, text, style_choice):
    img = pil_img.copy()
    if style_choice == "None":
        return np.array(img)
    draw = ImageDraw.Draw(img, "RGBA")
    w, h = img.size
    if style_choice == "Cinematic Letterbox":
        bar_h = int(h * 0.11)
        draw.rectangle([(0, 0), (w, bar_h)], fill=(0, 0, 0, 255))
        draw.rectangle([(0, h - bar_h), (w, h)], fill=(0, 0, 0, 255))
    max_chars = 28 if w < h else 52
    words = text.split()
    lines, cur = [], []
    for word in words:
        cur.append(word)
        if len(" ".join(cur)) > max_chars:
            lines.append(" ".join(cur[:-1]))
            cur = [word]
    if cur:
        lines.append(" ".join(cur))
    box_top = h - int(h * 0.24)
    box_bottom = h - int(h * 0.08)
    draw.rounded_rectangle([(36, box_top), (w - 36, box_bottom)], radius=18, fill=(10, 10, 15, 185))
    y = box_top + 22
    for line in lines[:4]:
        draw.text((62, y + 2), line, fill=(0, 0, 0, 255))
        draw.text((60, y), line, fill=(255, 248, 220, 255))
        y += 32
    return np.array(img)

def build_camera_clip(img_array, audio_path, move="zoom_in"):
    audio = AudioFileClip(audio_path)
    dur = audio.duration + 0.35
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
    "✍️ Describe your story idea, emotion, or moral:",
    placeholder="Example: A retired clockmaker named Arthur repairs an antique music box for a young girl named Maya, discovering an unopened 20-year-old letter from his estranged son waiting outside in the rain...",
    height=110
)

if st.button("🎬 Generate Complete AI Movie", type="primary", use_container_width=True):
    if not gemini_key:
        st.error("Please add your Google Gemini API Key in the sidebar (or configure GEMINI_API_KEY in Streamlit Secrets).")
        st.stop()
    if not story_prompt.strip():
        st.warning("Please enter a story idea first.")
        st.stop()

    width, height = (720, 1280) if "9:16" in aspect_ratio else (1280, 720)
    style_desc = VISUAL_STYLES[style_label]

    try:
        client = genai.Client(api_key=gemini_key.strip())
        temp_dir = tempfile.mkdtemp()

        with st.status("🎥 Producing Your Film (Script • Casting • Visuals • Score)...", expanded=True) as status:
            st.write("🧠 **Phase 1/4:** Writing emotional script, reviewing dialogue & casting character voices...")
            script = generate_studio_script(client, story_prompt, style_desc, num_scenes)
            st.success(f"**{script['title']}** — *{script['logline']}*")
            st.info(f"**Director's Review:** {script['director_notes']}")

            char_bible = " ".join([f"{k}: {v}." for k, v in script.get("characters", {}).items()])
            with st.expander("🎭 Character Bible (Locked Consistency)", expanded=False):
                for cname, cdesc in script.get("characters", {}).items():
                    st.markdown(f"- **{cname}:** {cdesc}")

            st.write("🎨 **Phase 2/4:** Rendering consistent visuals & recording multi-character voice acting...")
            clips = []
            gallery = st.columns(min(num_scenes, 5))

            for idx, sc in enumerate(script["scenes"]):
                s_num = sc["scene_number"]
                role = sc.get("speaker_role", "Narrator (Deep Male)")
                st.write(f"Scene {s_num}/{num_scenes} • **{role}** *({sc['emotion']})* • Camera: `{sc.get('camera_move', 'zoom_in')}`")

                full_visual_prompt = (
                    f"{sc.get('shot_type', 'Cinematic shot')}. {sc['visual_prompt']}. "
                    f"Consistent characters: {char_bible}. Art style: {style_desc}"
                )
                img = generate_scene_visual(full_visual_prompt, hf_token, width, height, seed=700 + idx)

                with gallery[idx % len(gallery)]:
                    st.image(img, caption=f"S{s_num} ({role.split(' ')[0]})", use_container_width=True)

                wav_mp3 = os.path.join(temp_dir, f"voice_{s_num}.mp3")
                synthesize_dialogue(sc["dialogue"], role, sc.get("rate", "+0%"), sc.get("pitch", "+0Hz"), wav_mp3)

                styled_frame = render_styled_frame(img, sc["dialogue"], caption_style)
                clip = build_camera_clip(styled_frame, wav_mp3, sc.get("camera_move", "zoom_in"))
                clips.append(clip)

            st.write("🎼 **Phase 3/4:** Composing emotional background score & mastering audio...")
            master_video = concatenate_videoclips(clips, method="compose", padding=-0.2)

            if music_mood != "None" and music_volume > 0:
                score_wav = os.path.join(temp_dir, "ambient_score.wav")
                generate_ambient_score(master_video.duration + 0.5, music_mood, score_wav)
                bg_audio = AudioFileClip(score_wav).volumex(music_volume).set_duration(master_video.duration)
                final_audio = CompositeAudioClip([master_video.audio, bg_audio])
                master_video = master_video.set_audio(final_audio)

            st.write("🎞️ **Phase 4/4:** Exporting final HD MP4 master...")
            out_path = os.path.join(temp_dir, "studio_master.mp4")
            master_video.write_videofile(out_path, fps=24, codec="libx264", audio_codec="aac", logger=None)

            status.update(label="✅ Film Production Complete!", state="complete", expanded=False)

        st.divider()
        st.subheader(f"🍿 Screening Room: {script['title']}")
        v_col, s_col = st.columns([1, 1])

        with v_col:
            st.video(out_path)
            with open(out_path, "rb") as f:
                st.download_button(
                    label="⬇️ Download Master Movie (.MP4)",
                    data=f,
                    file_name=f"{script['title'].replace(' ', '_')}_Master.mp4",
                    mime="video/mp4",
                    type="primary",
                    use_container_width=True
                )

        with s_col:
            st.markdown("### 📜 Full Production Script & Voice Direction")
            for sc in script["scenes"]:
                st.markdown(
                    f"**Scene {sc['scene_number']}** | `{sc.get('speaker_role')}` • *{sc['emotion']}* "
                    f"(Pitch: `{sc.get('pitch', '+0Hz')}`, Speed: `{sc.get('rate', '+0%')}`)\n\n"
                    f"> \"{sc['dialogue']}\""
                )

    except Exception as e:
        st.error(f"Production Error: {e}")
