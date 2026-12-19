import os
import json
import time
import tempfile
import urllib.parse
import gc
import re

import streamlit as st
import requests
import numpy as np

from io import BytesIO
from PIL import Image, ImageDraw, ImageEnhance, ImageFont
from scipy.io import wavfile
from scipy.signal import resample_poly
from gtts import gTTS

from google import genai
from google.genai import types

from moviepy.editor import (
    ImageClip,
    AudioFileClip,
    CompositeAudioClip,
    concatenate_videoclips
)


# ============================================================
# APP CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI Cinema Studio Pro",
    page_icon="🎬",
    layout="wide"
)

st.title("🎬 AI Cinema & Animation Studio — 5-Phase Director Edition")

st.caption(
    "Phase 1: Story & Blueprint • "
    "Phase 2: Character & World Plates • "
    "Phase 3: Cinematography • "
    "Phase 4: Voice, Foley & Score • "
    "Phase 5: Film Assembly & Audit"
)


# ============================================================
# API KEYS
# ============================================================

def get_secret(name, default=""):
    try:
        return st.secrets.get(name, default)
    except Exception:
        return default


DEFAULT_GEMINI = get_secret("GEMINI_API_KEY")
DEFAULT_HF = get_secret("HF_TOKEN")
DEFAULT_CF_ACCOUNT = get_secret("CF_ACCOUNT_ID")
DEFAULT_CF_TOKEN = get_secret("CF_API_TOKEN")


# ============================================================
# VOICE CAST
# ============================================================

VOICE_CAST = {
    "Narrator (Deep Male)": {
        "tld": "co.uk",
        "pitch": 0.88
    },
    "Narrator (Warm Female)": {
        "tld": "com",
        "pitch": 1.04
    },
    "Old Man / Wise Mentor": {
        "tld": "co.uk",
        "pitch": 0.83
    },
    "Young Man / Hero": {
        "tld": "us",
        "pitch": 0.94
    },
    "Young Woman / Emotional": {
        "tld": "com.au",
        "pitch": 1.08
    },
    "Child / Innocent": {
        "tld": "ca",
        "pitch": 1.18
    },
    "British Storyteller": {
        "tld": "co.uk",
        "pitch": 0.96
    },
    "Dramatic Villain / Tense": {
        "tld": "co.za",
        "pitch": 0.81
    }
}


# ============================================================
# VISUAL STYLES
# ============================================================

VISUAL_STYLES = {
    "3D Pixar / Disney Animation":
        "3D animated feature film aesthetic, expressive eyes, "
        "detailed materials, soft subsurface lighting, "
        "volumetric rim light, cinematic composition, high detail",

    "Makoto Shinkai Anime":
        "Japanese anime movie aesthetic, breathtaking volumetric "
        "lighting, atmospheric perspective, painted clouds, "
        "lens flare, emotional cinematic composition",

    "Hollywood 35mm Live-Action":
        "35mm anamorphic live-action cinema still, shallow depth "
        "of field, moody chiaroscuro lighting, cinematic realism, "
        "subtle film texture",

    "Studio Ghibli Watercolor":
        "Hand-painted watercolor animation aesthetic, lush "
        "backgrounds, warm nostalgic lighting, detailed natural "
        "environment, heartfelt atmosphere",

    "Dark Graphic Novel / Noir":
        "Stylized dark graphic novel illustration, dramatic ink "
        "shadows, noir lighting, neon and amber highlights, "
        "cinematic framing"
}


# ============================================================
# COLOR GRADING
# ============================================================

COLOR_LUTS = {
    "Warm Golden Nostalgia": (1.06, 1.02, 0.92, 1.08),
    "Moody Teal & Amber Cinema": (0.96, 1.00, 1.08, 1.12),
    "Crisp Natural Daylight": (1.00, 1.00, 1.00, 1.04),
    "Somber Cold Rain": (0.90, 0.96, 1.10, 1.06)
}


# ============================================================
# GENERAL HELPERS
# ============================================================

def safe_filename(value):
    value = re.sub(r"[^A-Za-z0-9_-]+", "_", str(value))
    return value.strip("_")[:80] or "cinema_film"


def extract_json(text):
    text = (text or "").strip()

    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text)
        text = re.sub(r"```$", "", text).strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")

        if start >= 0 and end > start:
            return json.loads(text[start:end + 1])

        raise ValueError("Gemini did not return valid JSON.")


def validate_blueprint(bp, expected_scenes):
    if not isinstance(bp, dict):
        raise ValueError("Blueprint must be a JSON object.")

    required = [
        "title",
        "three_second_hook",
        "emotional_arc_summary",
        "primary_location_plate",
        "characters",
        "scenes"
    ]

    for key in required:
        if key not in bp:
            raise ValueError(f"Blueprint is missing: {key}")

    if not isinstance(bp["characters"], dict) or not bp["characters"]:
        raise ValueError("No character descriptions were generated.")

    if not isinstance(bp["scenes"], list) or not bp["scenes"]:
        raise ValueError("No scenes were generated.")

    bp["scenes"] = bp["scenes"][:expected_scenes]

    valid_roles = list(VOICE_CAST.keys())
    valid_moves = ["zoom_in", "zoom_out", "pan_left", "pan_right"]
    valid_pitch = ["up", "down", "neutral"]

    for index, scene in enumerate(bp["scenes"]):
        scene["scene_number"] = index + 1

        scene.setdefault("location_time", "Main Location")
        scene.setdefault("shot_type", "Medium Cinematic Shot")
        scene.setdefault("camera_move", "zoom_in")
        scene.setdefault("speaker_role", valid_roles[0])
        scene.setdefault("vocal_cue", "[calm, expressive]")
        scene.setdefault("dialogue", "")
        scene.setdefault("pitch_shift", "neutral")
        scene.setdefault("hold_seconds", 0.6)
        scene.setdefault("score_intensity", 1.0)
        scene.setdefault("micro_expression", "Subtle emotional expression")
        scene.setdefault("living_background", "Gentle atmospheric movement")
        scene.setdefault("visual_prompt", scene["location_time"])

        if scene["speaker_role"] not in valid_roles:
            scene["speaker_role"] = valid_roles[0]

        if scene["camera_move"] not in valid_moves:
            scene["camera_move"] = "zoom_in"

        if scene["pitch_shift"] not in valid_pitch:
            scene["pitch_shift"] = "neutral"

        scene["hold_seconds"] = float(
            np.clip(float(scene["hold_seconds"]), 0.3, 1.5)
        )

        scene["score_intensity"] = float(
            np.clip(float(scene["score_intensity"]), 0.2, 1.8)
        )

    return bp


# ============================================================
# PHASE 1 — STORY AND SCRIPT BLUEPRINT
# ============================================================

def generate_five_phase_blueprint(client, idea, style_desc, scenes_count):

    roles = list(VOICE_CAST.keys())

    prompt = f"""
You are an award-winning film director, screenwriter,
cinematographer and sound designer.

Create a complete cinematic production blueprint.

STORY IDEA:
{idea}

GLOBAL VISUAL STYLE:
{style_desc}

REQUIRED SCENE COUNT:
Exactly {scenes_count} scenes.

STORY REQUIREMENTS:

1. The opening must contain an irresistible visual and emotional
   hook that works within the first three seconds.

2. Build rising tension, a meaningful turning point, a climax
   and an emotionally satisfying resolution.

3. Keep dialogue short, natural and visually driven.

4. Every spoken line must include an acting or vocal cue.

5. Mix wide shots, medium shots, over-the-shoulder shots,
   close-ups and extreme close-ups.

6. Include micro-expressions and subtle environmental movement.

7. Every scene must specify a camera movement.

8. Include score intensity between 0.2 and 1.8.

9. Include an emotional hold between 0.3 and 1.5 seconds.

10. Character appearance must remain consistent throughout.

VOICE ROLES:
{roles}

Return ONLY valid JSON in this structure:

{{
  "title": "Film Title",
  "three_second_hook": "Opening visual and audio hook",
  "emotional_arc_summary": "Director's emotional arc summary",
  "primary_location_plate": "Detailed empty environment description",
  "characters": {{
    "Character Name": "Exact age, face, hairstyle, outfit, colors and textures"
  }},
  "scenes": [
    {{
      "scene_number": 1,
      "location_time": "Location and time",
      "shot_type": "Wide / Medium / Close-up / OTS",
      "camera_move": "zoom_in",
      "speaker_role": "{roles[0]}",
      "vocal_cue": "[whispering, hesitant]",
      "dialogue": "Short spoken dialogue",
      "pitch_shift": "neutral",
      "hold_seconds": 0.6,
      "score_intensity": 1.0,
      "micro_expression": "Specific facial or physical expression",
      "living_background": "Environmental movement",
      "visual_prompt": "Complete cinematic visual description"
    }}
  ]
}}

The scenes array must contain exactly {scenes_count} scenes.
"""

    models = [
        "gemini-3.5-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.8-flash"
    ]

    last_error = None

    for model in models:
        for attempt in range(2):
            try:
                response = client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json"
                    )
                )

                bp = extract_json(response.text)
                return validate_blueprint(bp, scenes_count)

            except Exception as error:
                last_error = error
                time.sleep(2)

    raise RuntimeError(
        f"Story blueprint generation failed: {last_error}"
    )


# ============================================================
# PHASE 2 & 3 — LOCAL FALLBACK IMAGE GENERATOR
# ============================================================

def create_local_atmospheric_frame(prompt, width, height, seed=42):

    rng = np.random.default_rng(seed)

    y = np.linspace(0, 1, height)[:, None]
    x = np.linspace(0, 1, width)[None, :]

    base = np.zeros((height, width, 3), dtype=np.float32)

    base[:, :, 0] = 18 + 45 * (1 - y) + 8 * np.sin(x * 5)
    base[:, :, 1] = 24 + 38 * (1 - y)
    base[:, :, 2] = 42 + 65 * (1 - y)

    glow_x = width * 0.72
    glow_y = height * 0.35

    xx, yy = np.meshgrid(np.arange(width), np.arange(height))

    glow = np.exp(
        -(
            ((xx - glow_x) / (width * 0.22)) ** 2
            + ((yy - glow_y) / (height * 0.18)) ** 2
        )
    )

    base[:, :, 0] += glow * 75
    base[:, :, 1] += glow * 52
    base[:, :, 2] += glow * 22

    noise = rng.normal(0, 3, (height, width, 1))
    base += noise

    base = np.clip(base, 0, 255).astype(np.uint8)

    image = Image.fromarray(base, "RGB")
    draw = ImageDraw.Draw(image, "RGBA")

    # Atmospheric distant building silhouettes.
    for i in range(12):
        bx = int(i * width / 10)
        bw = int(width * rng.uniform(0.035, 0.10))
        bh = int(height * rng.uniform(0.12, 0.38))
        by = height - bh

        draw.rectangle(
            [bx, by, bx + bw, height],
            fill=(8, 12, 22, 180)
        )

    # Small atmospheric light particles.
    for _ in range(max(30, width // 12)):
        px = int(rng.integers(0, width))
        py = int(rng.integers(0, height))
        radius = int(rng.integers(1, 4))

        draw.ellipse(
            [px, py, px + radius, py + radius],
            fill=(255, 210, 145, int(rng.integers(40, 130)))
        )

    return image.resize(
        (width, height),
        Image.Resampling.LANCZOS
    )


# ============================================================
# PHASE 2 & 3 — IMAGE GENERATION WITH FAILOVER
# ============================================================

def image_quality_check(image, width, height):

    if image is None:
        return False

    if image.size != (width, height):
        image = image.resize(
            (width, height),
            Image.Resampling.LANCZOS
        )

    arr = np.asarray(image.convert("RGB"))

    if arr.size == 0:
        return False

    if float(np.std(arr)) < 8:
        return False

    return True


def generate_verified_image(
    prompt_text,
    hf_key,
    width,
    height,
    seed,
    cf_account="",
    cf_token=""
):

    clean_prompt = (
        f"{prompt_text}, cinematic composition, "
        "no text, no subtitles, no watermark, "
        "coherent anatomy, detailed environment"
    )

    # --------------------------------------------------------
    # TIER 1 — CLOUDFLARE WORKERS AI
    # --------------------------------------------------------

    if cf_account and cf_token:

        cf_url = (
            f"https://api.cloudflare.com/client/v4/accounts/"
            f"{cf_account}/ai/run/"
            "@cf/black-forest-labs/flux-1-schnell"
        )

        headers = {
            "Authorization": f"Bearer {cf_token}",
            "Content-Type": "application/json"
        }

        payload = {
            "prompt": clean_prompt,
            "width": width,
            "height": height,
            "seed": seed
        }

        try:
            response = requests.post(
                cf_url,
                headers=headers,
                json=payload,
                timeout=90
            )

            if response.status_code == 200:
                result = response.json()

                image_data = result.get("result", {}).get("image")

                if image_data:
                    import base64

                    image = Image.open(
                        BytesIO(base64.b64decode(image_data))
                    ).convert("RGB")

                    image = image.resize(
                        (width, height),
                        Image.Resampling.LANCZOS
                    )

                    if image_quality_check(image, width, height):
                        return image

        except Exception:
            pass

    # --------------------------------------------------------
    # TIER 2 — OFFICIAL HUGGING FACE INFERENCE CLIENT
    # --------------------------------------------------------

    if hf_key:

        try:
            from huggingface_hub import InferenceClient

            hf_client = InferenceClient(
                provider="auto",
                api_key=hf_key
            )

            image = hf_client.text_to_image(
                clean_prompt,
                model="black-forest-labs/FLUX.1-schnell",
                width=width,
                height=height
            )

            if image:
                image = image.convert("RGB").resize(
                    (width, height),
                    Image.Resampling.LANCZOS
                )

                if image_quality_check(image, width, height):
                    return image

        except Exception:
            pass

    # --------------------------------------------------------
    # TIER 3 — POLLINATIONS FALLBACK
    # --------------------------------------------------------

    encoded = urllib.parse.quote(clean_prompt[:700])

    for attempt in range(3):

        model = "flux" if attempt % 2 == 0 else "turbo"

        url = (
            f"https://image.pollinations.ai/prompt/{encoded}"
            f"?width={width}&height={height}"
            f"&seed={seed + attempt}"
            f"&nologo=true&model={model}"
        )

        try:
            time.sleep(2)

            response = requests.get(
                url,
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=90
            )

            if response.status_code == 200 and len(response.content) > 5000:

                image = Image.open(
                    BytesIO(response.content)
                ).convert("RGB")

                image = image.resize(
                    (width, height),
                    Image.Resampling.LANCZOS
                )

                if image_quality_check(image, width, height):
                    return image

        except Exception:
            pass

    # --------------------------------------------------------
    # TIER 4 — LOCAL SELF-HEALING FALLBACK
    # --------------------------------------------------------

    return create_local_atmospheric_frame(
        clean_prompt,
        width,
        height,
        seed
    )


# ============================================================
# PHASE 4 — CHARACTER VOICE SYNTHESIS
# ============================================================

def synthesize_character_voice(
    text,
    role_name,
    pitch_shift,
    out_wav
):

    profile = VOICE_CAST.get(
        role_name,
        {"tld": "com", "pitch": 0.96}
    )

    raw_mp3 = out_wav + "_raw.mp3"

    tts = gTTS(
        text=text if text.strip() else "...",
        lang="en",
        tld=profile["tld"],
        slow=False
    )

    tts.save(raw_mp3)

    clip = AudioFileClip(raw_mp3)

    try:
        fps = int(clip.fps)
        samples = clip.to_soundarray(fps=fps)

    finally:
        clip.close()

    samples = np.asarray(samples, dtype=np.float32)

    if samples.ndim == 1:
        samples = np.column_stack([samples, samples])

    elif samples.shape[1] == 1:
        samples = np.repeat(samples, 2, axis=1)

    pitch_factor = float(profile["pitch"])

    if pitch_shift == "up":
        pitch_factor *= 1.04

    elif pitch_shift == "down":
        pitch_factor *= 0.95

    # Resampling changes pitch and duration.
    numerator = max(1, int(round(pitch_factor * 1000)))
    denominator = 1000

    shifted = resample_poly(
        samples,
        up=denominator,
        down=numerator,
        axis=0
    )

    shifted = np.clip(shifted, -1.0, 1.0)

    wavfile.write(
        out_wav,
        fps,
        (shifted * 32767).astype(np.int16)
    )

    try:
        os.remove(raw_mp3)
    except OSError:
        pass

    return out_wav


# ============================================================
# PHASE 4 — PROCEDURAL SCORE AND FOLEY
# ============================================================

def generate_foley_and_score(
    duration_sec,
    mood,
    foley,
    scene_timings,
    base_vol,
    out_wav
):

    sr = 22050
    total_samples = max(1, int(sr * duration_sec))

    t = np.linspace(
        0,
        duration_sec,
        total_samples,
        endpoint=False
    )

    mix = np.zeros(total_samples, dtype=np.float64)

    if mood != "None" and base_vol > 0:

        if "Melancholic" in mood:
            freqs = [220.0, 261.63, 329.63, 392.0]

        elif "Hopeful" in mood:
            freqs = [261.63, 329.63, 392.0, 493.88]

        else:
            freqs = [146.83, 174.61, 207.65, 246.94]

        score = np.zeros(total_samples, dtype=np.float64)

        for i, freq in enumerate(freqs):

            swell = (
                0.5
                + 0.5 * np.sin(
                    2 * np.pi * (0.09 + i * 0.025) * t
                )
            )

            score += swell * np.sin(2 * np.pi * freq * t)

        envelope = np.ones(total_samples) * base_vol

        for start_s, end_s, intensity in scene_timings:

            i0 = max(0, int(start_s * sr))
            i1 = min(total_samples, int(end_s * sr))

            if i1 > i0:
                envelope[i0:i1] = (
                    base_vol * float(intensity)
                )

        score /= np.max(np.abs(score)) + 1e-6
        mix += score * envelope

    if foley != "None":

        rng = np.random.default_rng(42)
        noise = rng.normal(0, 1, total_samples)

        if "Rain" in foley:
            kernel = np.ones(18) / 18.0
            ambience = (
                np.convolve(noise, kernel, mode="same")
                * 0.035
            )

        elif "Fireplace" in foley:
            kernel = np.ones(35) / 35.0

            crackle = (
                rng.random(total_samples) > 0.9985
            ).astype(float) * 0.12

            ambience = (
                np.convolve(noise, kernel, mode="same")
                * 0.025
                + crackle
            )

        else:
            kernel = np.ones(50) / 50.0

            ambience = (
                np.convolve(noise, kernel, mode="same")
                * 0.03
            )

        mix += ambience

    fade = min(int(sr * 1.2), total_samples // 4)

    if fade > 0:
        mix[:fade] *= np.linspace(0, 1, fade)
        mix[-fade:] *= np.linspace(1, 0, fade)

    mix = np.clip(mix, -0.95, 0.95)

    stereo_mix = np.column_stack([mix, mix])

    wavfile.write(
        out_wav,
        sr,
        (stereo_mix * 32767).astype(np.int16)
    )

    return out_wav


# ============================================================
# PHASE 5 — COLOR LUT, FILM GRAIN AND CAPTIONS
# ============================================================

def apply_color_lut_and_captions(
    pil_img,
    text,
    lut_name,
    grain_amt,
    cap_style
):

    r_mul, g_mul, b_mul, contrast = COLOR_LUTS.get(
        lut_name,
        (1.0, 1.0, 1.0, 1.0)
    )

    arr = np.asarray(
        pil_img.convert("RGB"),
        dtype=np.float32
    ).copy()

    arr[:, :, 0] *= r_mul
    arr[:, :, 1] *= g_mul
    arr[:, :, 2] *= b_mul

    if grain_amt > 0:

        rng = np.random.default_rng(123)

        grain = rng.normal(
            0,
            grain_amt,
            (arr.shape[0], arr.shape[1], 1)
        )

        arr += grain

    arr = np.clip(arr, 0, 255)

    graded = ImageEnhance.Contrast(
        Image.fromarray(arr.astype(np.uint8))
    ).enhance(contrast)

    if cap_style == "None":
        return np.asarray(graded)

    draw = ImageDraw.Draw(graded, "RGBA")

    width, height = graded.size

    if cap_style == "Cinematic Letterbox":

        bar_h = int(height * 0.08)

        draw.rectangle(
            [(0, 0), (width, bar_h)],
            fill=(0, 0, 0, 255)
        )

        draw.rectangle(
            [(0, height - bar_h), (width, height)],
            fill=(0, 0, 0, 255)
        )

    max_chars = 28 if width < height else 54

    words = text.split()
    lines = []
    current = []

    for word in words:

        current.append(word)

        if len(" ".join(current)) > max_chars:

            lines.append(" ".join(current[:-1]))
            current = [word]

    if current:
        lines.append(" ".join(current))

    lines = lines[:3]

    box_top = height - int(height * 0.23)
    box_bottom = height - int(height * 0.07)

    draw.rounded_rectangle(
        [(int(width * 0.05), box_top),
         (int(width * 0.95), box_bottom)],
        radius=18,
        fill=(8, 10, 16, 190)
    )

    try:
        font = ImageFont.truetype(
            "DejaVuSans-Bold.ttf",
            max(18, int(width * 0.026))
        )
    except OSError:
        font = ImageFont.load_default()

    y = box_top + 18

    for line in lines:

        draw.text(
            (int(width * 0.075), y + 2),
            line,
            font=font,
            fill=(0, 0, 0, 255)
        )

        draw.text(
            (int(width * 0.075), y),
            line,
            font=font,
            fill=(255, 250, 230, 255)
        )

        y += max(28, int(height * 0.035))

    return np.asarray(graded)


# ============================================================
# PHASE 5 — CINEMATIC CAMERA MOVEMENT
# ============================================================

def build_cinematic_shot(
    img_array,
    audio_wav,
    move="zoom_in",
    hold_sec=0.5
):

    audio = AudioFileClip(audio_wav)

    duration = audio.duration + max(
        0.25,
        float(hold_sec)
    )

    def camera_transform(get_frame, t):

        frame = get_frame(t)

        frame_h, frame_w, _ = frame.shape

        progress = min(1.0, max(0.0, t / duration))

        if move == "zoom_in":

            scale = 1.0 + 0.10 * progress

            new_w = int(frame_w / scale)
            new_h = int(frame_h / scale)

            x1 = (frame_w - new_w) // 2
            y1 = (frame_h - new_h) // 2

        elif move == "zoom_out":

            scale = 1.10 - 0.10 * progress

            new_w = int(frame_w / scale)
            new_h = int(frame_h / scale)

            x1 = (frame_w - new_w) // 2
            y1 = (frame_h - new_h) // 2

        else:

            new_w = int(frame_w * 0.90)
            new_h = int(frame_h * 0.90)

            if move == "pan_left":
                x1 = int((frame_w - new_w) * (1 - progress))
            else:
                x1 = int((frame_w - new_w) * progress)

            y1 = (frame_h - new_h) // 2

        x1 = max(0, min(x1, frame_w - new_w))
        y1 = max(0, min(y1, frame_h - new_h))

        crop = Image.fromarray(
            frame[y1:y1 + new_h, x1:x1 + new_w]
        )

        crop = crop.resize(
            (frame_w, frame_h),
            Image.Resampling.BILINEAR
        )

        return np.asarray(crop)

    clip = (
        ImageClip(img_array)
        .set_duration(duration)
        .fl(camera_transform)
        .set_audio(audio)
    )

    return clip.crossfadein(0.25)


# ============================================================
# SIDEBAR — PRODUCTION CONTROLS
# ============================================================

with st.sidebar:

    st.header("🎨 Phase 2 & 3: Visuals & Camera")

    style_label = st.selectbox(
        "Global Visual Style",
        list(VISUAL_STYLES.keys())
    )

    lut_label = st.selectbox(
        "Phase 5 Color Grade (LUT)",
        list(COLOR_LUTS.keys())
    )

    film_grain = st.slider(
        "Phase 5 Film Grain",
        0.0, 12.0, 4.0
    )

    aspect_ratio = st.selectbox(
        "Aspect Ratio",
        [
            "9:16 TikTok / Reels / Shorts (720x1280)",
            "16:9 YouTube Cinema (1280x720)"
        ]
    )

    num_scenes = st.slider(
        "Shot Count",
        min_value=4,
        max_value=10,
        value=6
    )

    gen_plates = st.checkbox(
        "Generate Character & Environment Plates",
        value=True
    )

    st.divider()

    st.header("🎼 Phase 4: Score, Foley & Subtitles")

    music_mood = st.selectbox(
        "Emotional Score Key",
        [
            "Melancholic Piano (A Minor)",
            "Hopeful & Uplifting (C Major)",
            "Tense & Suspenseful (D Dim)",
            "None"
        ]
    )

    foley_type = st.selectbox(
        "Room Ambience / Foley Layer",
        [
            "Soft Rain & Window Patters",
            "Warm Fireplace & Room Tone",
            "Distant City & Wind",
            "None"
        ]
    )

    music_volume = st.slider(
        "Score Base Level",
        0.0, 0.35, 0.15
    )

    caption_style = st.selectbox(
        "Phase 5 Subtitle Style",
        [
            "TikTok Bold Safe-Zone",
            "Cinematic Letterbox",
            "None"
        ]
    )

    st.divider()

    with st.expander(
        "🔑 API Keys",
        expanded=not bool(DEFAULT_GEMINI)
    ):

        gemini_key = st.text_input(
            "Google Gemini API Key",
            value=DEFAULT_GEMINI,
            type="password"
        )

        hf_token = st.text_input(
            "Hugging Face Token",
            value=DEFAULT_HF,
            type="password"
        )

        cf_account = st.text_input(
            "Cloudflare Account ID",
            value=DEFAULT_CF_ACCOUNT,
            type="password"
        )

        cf_token = st.text_input(
            "Cloudflare API Token",
            value=DEFAULT_CF_TOKEN,
            type="password"
        )


# ============================================================
# STORY INPUT
# ============================================================

story_prompt = st.text_area(
    "✍️ Enter your story concept, emotional theme, or moral:",
    placeholder=(
        "Example: A retired clockmaker repairs an antique "
        "music box for a young girl, discovering an unopened "
        "letter from his estranged son..."
    ),
    height=110
)


# ============================================================
# MAIN PRODUCTION PIPELINE
# ============================================================

if st.button(
    "🎬 Execute Full 5-Phase Film Production",
    type="primary",
    use_container_width=True
):

    if not gemini_key.strip():
        st.error("Please add your Google Gemini API Key.")
        st.stop()

    if not story_prompt.strip():
        st.warning("Please enter a story concept first.")
        st.stop()

    width, height = (
        (720, 1280)
        if "9:16" in aspect_ratio
        else (1280, 720)
    )

    style_desc = VISUAL_STYLES[style_label]

    temp_dir = tempfile.mkdtemp(prefix="ai_cinema_")

    clips = []
    audio_resources = []
    master_video = None

    try:

        client = genai.Client(
            api_key=gemini_key.strip()
        )

        with st.status(
            "🎥 Running 5-Phase Cinema Production...",
            expanded=True
        ) as status:

            # ------------------------------------------------
            # PHASE 1
            # ------------------------------------------------

            st.write(
                "📝 **Phase 1/5 — Story & Script Blueprint**"
            )

            bp = generate_five_phase_blueprint(
                client,
                story_prompt,
                style_desc,
                num_scenes
            )

            st.success(
                f"**{bp['title']}** — "
                f"{bp['three_second_hook']}"
            )

            st.info(
                f"**Director's Arc Audit:** "
                f"{bp['emotional_arc_summary']}"
            )

            # ------------------------------------------------
            # PHASE 2
            # ------------------------------------------------

            st.write(
                "🌍 **Phase 2/5 — Character & World Building**"
            )

            characters = bp["characters"]

            char_bible = " ".join(
                f"{name}: {description}."
                for name, description in characters.items()
            )

            with st.expander(
                "🎭 Locked Character Bible & World Plate",
                expanded=True
            ):

                for name, description in characters.items():
                    st.markdown(
                        f"- **{name}:** {description}"
                    )

                if gen_plates:

                    columns = st.columns(2)

                    lead_name = next(iter(characters))
                    lead_desc = characters[lead_name]

                    with columns[0]:

                        char_plate = generate_verified_image(
                            (
                                "Character reference sheet, front "
                                "and side portrait, neutral backdrop. "
                                f"{lead_desc}. {style_desc}"
                            ),
                            hf_token,
                            720,
                            720,
                            501,
                            cf_account,
                            cf_token
                        )

                        st.image(
                            char_plate,
                            caption=f"Locked Character: {lead_name}",
                            width=260
                        )

                    with columns[1]:

                        env_plate = generate_verified_image(
                            (
                                "Empty master environment plate, "
                                "zero people, detailed architecture, "
                                "cinematic lighting. "
                                f"{bp['primary_location_plate']}. "
                                f"{style_desc}"
                            ),
                            hf_token,
                            width,
                            height,
                            502,
                            cf_account,
                            cf_token
                        )

                        st.image(
                            env_plate,
                            caption="Master Environment Plate",
                            width=260
                        )

            # ------------------------------------------------
            # PHASE 3 & 4
            # ------------------------------------------------

            st.write(
                "🎥 **Phase 3 & 4/5 — Cinematography & Voice Acting**"
            )

            gallery = st.columns(min(num_scenes, 5))
            scene_timings = []
            cursor_t = 0.0

            for idx, scene in enumerate(bp["scenes"]):

                scene_number = scene["scene_number"]

                role = scene["speaker_role"]
                cue = scene["vocal_cue"]

                st.write(
                    f"Shot {scene_number}/{num_scenes} • "
                    f"`{scene['shot_type']}` • "
                    f"**{role}** • {cue} • "
                    f"Motion: `{scene['camera_move']}`"
                )

                full_visual = (
                    f"{scene['shot_type']}, "
                    f"{scene['location_time']}. "
                    f"{scene['visual_prompt']}. "
                    f"Micro-expression: {scene['micro_expression']}. "
                    f"Living background: {scene['living_background']}. "
                    f"Locked character appearance: {char_bible}. "
                    f"Global visual style: {style_desc}"
                )

                image = generate_verified_image(
                    full_visual,
                    hf_token,
                    width,
                    height,
                    800 + idx,
                    cf_account,
                    cf_token
                )

                with gallery[idx % len(gallery)]:

                    st.image(
                        image,
                        caption=f"Shot {scene_number}",
                        use_container_width=True
                    )

                # Voice generation
                voice_path = os.path.join(
                    temp_dir,
                    f"voice_{scene_number}.wav"
                )

                synthesize_character_voice(
                    scene["dialogue"],
                    role,
                    scene["pitch_shift"],
                    voice_path
                )

                # Color grade and subtitles
                graded_frame = apply_color_lut_and_captions(
                    image,
                    scene["dialogue"],
                    lut_label,
                    film_grain,
                    caption_style
                )

                # Cinematic shot
                clip = build_cinematic_shot(
                    graded_frame,
                    voice_path,
                    scene["camera_move"],
                    scene["hold_seconds"]
                )

                clips.append(clip)

                scene_timings.append(
                    (
                        cursor_t,
                        cursor_t + clip.duration,
                        scene["score_intensity"]
                    )
                )

                cursor_t += max(
                    0.1,
                    clip.duration - 0.2
                )

            # ------------------------------------------------
            # PHASE 5 — ASSEMBLY
            # ------------------------------------------------

            st.write(
                "🎞️ **Phase 5/5 — Assembly, Foley & Film Polish**"
            )

            if not clips:
                raise RuntimeError("No video shots were generated.")

            master_video = concatenate_videoclips(
                clips,
                method="compose",
                padding=-0.2
            )

            # Score and ambience
            if (
                music_mood != "None"
                or foley_type != "None"
            ):

                bed_path = os.path.join(
                    temp_dir,
                    "sound_bed.wav"
                )

                generate_foley_and_score(
                    master_video.duration + 0.5,
                    music_mood,
                    foley_type,
                    scene_timings,
                    music_volume,
                    bed_path
                )

                bed_audio = AudioFileClip(
                    bed_path
                ).set_duration(master_video.duration)

                audio_resources.append(bed_audio)

                if master_video.audio is not None:

                    final_audio = CompositeAudioClip(
                        [
                            master_video.audio,
                            bed_audio
                        ]
                    )

                else:
                    final_audio = bed_audio

                master_video = master_video.set_audio(
                    final_audio
                )

            # Final MP4
            output_path = os.path.join(
                temp_dir,
                "cinema_master.mp4"
            )

            master_video.write_videofile(
                output_path,
                fps=24,
                codec="libx264",
                audio_codec="aac",
                preset="medium",
                threads=2,
                logger=None
            )

            # Basic output verification
            if (
                not os.path.exists(output_path)
                or os.path.getsize(output_path) < 10000
            ):
                raise RuntimeError(
                    "Final MP4 verification failed."
                )

            status.update(
                label="✅ Production Render Completed",
                state="complete",
                expanded=False
            )

        # ----------------------------------------------------
        # SCREENING ROOM
        # ----------------------------------------------------

        st.divider()

        st.subheader(
            f"🍿 Screening Room: {bp['title']}"
        )

        video_col, script_col = st.columns([1, 1])

        with video_col:

            st.video(output_path)

            with open(output_path, "rb") as video_file:

                video_bytes = video_file.read()

            st.download_button(
                label="⬇️ Download Master Film (.MP4)",
                data=video_bytes,
                file_name=(
                    safe_filename(bp["title"])
                    + "_5Phase_Master.mp4"
                ),
                mime="video/mp4",
                type="primary",
                use_container_width=True
            )

            st.success(
                f"Render verified • "
                f"{len(clips)} shots • "
                f"LUT: {lut_label} • "
                f"Grain: {film_grain} • "
                f"Duration: {master_video.duration:.1f}s"
            )

            st.caption(
                "Note: This confirms that the MP4 was created "
                "and passed basic file checks. It is not a "
                "frame-by-frame visual quality certification."
            )

        with script_col:

            st.markdown(
                "### 📜 Shot-by-Shot Production Script"
            )

            for scene in bp["scenes"]:

                st.markdown(
                    f"**Shot {scene['scene_number']}** "
                    f"(`{scene['shot_type']}` | "
                    f"`{scene['camera_move']}`) — "
                    f"**{scene['speaker_role']}** "
                    f"*{scene['vocal_cue']}*"
                )

                st.markdown(
                    f"> {scene['dialogue']}"
                )

                st.caption(
                    f"Micro-expression: "
                    f"{scene['micro_expression']} | "
                    f"Living background: "
                    f"{scene['living_background']}"
                )

        st.balloons()

    except Exception as error:

        st.error(
            f"Production Error: {error}"
        )

        st.exception(error)

    finally:

        # Release MoviePy resources.
        if master_video is not None:
            try:
                master_video.close()
            except Exception:
                pass

        for clip in clips:
            try:
                clip.close()
            except Exception:
                pass

        for resource in audio_resources:
            try:
                resource.close()
            except Exception:
                pass

        gc.collect()
