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
st.caption("Phase 1: Hook & Script Blueprint • Phase 2: Locked Character & World Plates • Phase 3: Living Cinematography • Phase 4: Multi-Voice, Foley & Beat Score • Phase 5: Color LUT & Audit")

# --- CAST & VISUAL LIBRARIES ---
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

# --- SIDEBAR: 5-PHASE CONTROLS ---
with st.sidebar:
    st.header("🎨 Phase 2 & 3: Visuals & Camera")
    style_label = st.selectbox("Global Visual Style", list(VISUAL_STYLES.keys()))
    lut_label = st.selectbox("Phase 5 Color Grade (LUT)", list(COLOR_LUTS.keys()))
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

# --- PHASE 1: STORY & SCRIPT BLUEPRINT ENGINE ---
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
    5. DYNAMIC SCORE BEATS: Set `score_intensity` per shot from 0.2 (drop out for dramatic silence/reveal) to 1.8 (emotional climax swell).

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

# --- PHASE 2 & 3: VISUAL GENERATOR WITH QUALITY CHECK ---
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
                    # Quality check: reject solid/corrupted frames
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

# --- PHASE 4: STEREO-SAFE MULTI-CHARACTER VOICE + FOLEY + DYNAMIC SCORE ---
def synthesize_character_voice(text, role_name, pitch_shift, out_wav):
    profile = VOICE_CAST.get(role_name, {"tld": "com", "pitch": 0.96})
    raw_mp3 = out_wav + "_raw.mp3"
    tts = gTTS(text=text, lang="en", tld=profile["tld"], slow=False)
    tts.save(raw_mp3)

    clip = AudioFileClip(raw_mp3)
    fps = clip.fps
    samples = clip.to_soundarray(fps=fps)
    clip.close()

    # Ensure 2D stereo array so MoviePy never hits sequence stacking errors
    if samples.ndim == 1:
        samples = np.column_stack([samples, samples])

