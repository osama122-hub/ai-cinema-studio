import streamlit as st
import asyncio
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
import edge_tts
from google import genai
from google.genai import types
from moviepy.editor import (
    ImageClip, AudioFileClip, CompositeAudioClip,
    concatenate_videoclips
)

st.set_page_config(page_title="AI Cinema Studio Pro", page_icon="🎬", layout="wide")

st.title("🎬 AI Cinema & Animation Studio Pro")
st.caption("Multi-Character Casting • Emotional Voice Pitching • Dynamic Videography • Procedural Score • 9:16 TikTok Master")

VOICE_CAST = {
    "Narrator (Deep Male)": "en-US-ChristopherNeural",
    "Narrator (Warm Female)": "en-US-JennyNeural",
    "Old Man / Wise Mentor": "en-US-AndrewNeural",
    "Young Man / Hero": "en-US-GuyNeural",
    "Young Woman / Emotional": "en-US-AriaNeural",
    "Child / Innocent": "en-US-AnaNeural",
    "British Storyteller": "en-GB-SoniaNeural",
    "Dramatic Villain / Tense": "en-GB-RyanNeural"
}

VISUAL_STYLES = {
    "3D Pixar / Disney Animation": "3D Pixar animated movie still, expressive big eyes, subsurface skin scattering, volumetric rim lighting, Octane render, 8k masterpiece",
    "Makoto Shinkai Anime": "Japanese anime movie still, Makoto Shinkai style, breathtaking lighting, lens flare, painted clouds, rich emotional atmosphere, 4k",
    "Hollywood Live-Action Cinema": "35mm anamorphic cinema still, shallow depth of field, moody chiaroscuro lighting, film grain, Oscar-winning cinematography, 8k",
    "Dark Graphic Novel / Noir": "Stylized dark graphic novel illustration, dramatic ink shadows, moody neon and warm amber highlights, cinematic framing",
    "Studio Ghibli Watercolor": "Hand-painted Studio Ghibli anime style, lush warm watercolor background, nostalgic golden hour light, heartfelt atmosphere"
}

with st.sidebar:
    st.header("🔑 Studio API Keys")
    gemini_key = st.text_input("1. Google Gemini API Key (Required)", type="password")
    hf_token = st.text_input("2. Hugging Face Token (Recommended - Fast GPU)", type="password", help="Free token from huggingface.co/settings/tokens for instant scene rendering")

    st.divider()
    st.header("🎨 Direction & Aesthetics")
    style_label = st.selectbox("Animation / Film Style", list(VISUAL_STYLES.keys()))
    aspect_ratio = st.selectbox("Format", ["9:16 TikTok / Reels (720x1280)", "16:9 YouTube Cinema (1280x720)"])
    num_scenes = st.slider("Scene Count", min_value=4, max_value=10, value=6)

    st.divider()
    st.header("🎼 Audio & Sound Design")
    music_mood = st.selectbox("Background Score Mood", ["Melancholic Piano (Sad/Deep)", "Hopeful & Uplifting", "Tense & Suspenseful", "None"])
    music_volume = st.slider("Background Music Level", 0.0, 0.35, 0.14)
    caption_style = st.selectbox("Subtitle Style", ["TikTok Bold Center-Bottom", "Cinematic Letterbox", "None"])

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
    models = ["gemini-2.5-flash", "gemini-2.5-flash-lite"]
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
    raise Exception(f"Gemini Script Engine busy: {last_err}")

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
            time.sleep(4)
            r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=75)
            if r.status_code == 200 and r.content:
                return Image.open(BytesIO(r.content)).convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
        except Exception:
            pass

    raise Exception("Visual servers are currently overloaded. Check your Hugging Face Token in the sidebar.")

async def synthesize_dialogue(text, voice_id, rate, pitch, out_path):
    safe_rate = rate if (rate.startswith("+") or rate.startswith("-")) and rate.endswith("%") else "+0%"
    safe_pitch = pitch if (pitch.startswith("+") or pitch.startswith("-")) and pitch.endswith("Hz") else "+0Hz"
    comm = edge_tts.Communicate(text, voice_id, rate=safe_rate, pitch=safe_pitch)
    await comm.save(out_path)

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
