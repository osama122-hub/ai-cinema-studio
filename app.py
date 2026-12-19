
import os
import re
import json
import time
import base64
import tempfile
import subprocess
from io import BytesIO

import streamlit as st
import requests
import numpy as np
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
    concatenate_videoclips,
)


# ============================================================
# APP CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI Cinema Studio Pro",
    page_icon="🎬",
    layout="wide",
)

st.title("🎬 AI Cinema & Animation Studio")
st.caption(
    "Five-phase production: Story & Script • Character & World Design • "
    "Cinematic Visuals • Voice & Sound • Film Assembly"
)

VOICE_CAST = {
    "Narrator (Deep Male)": {"tld": "co.uk", "pitch": 0.92},
    "Narrator (Warm Female)": {"tld": "com", "pitch": 1.02},
    "Old Man / Wise Mentor": {"tld": "co.uk", "pitch": 0.89},
    "Young Man / Hero": {"tld": "us", "pitch": 0.96},
    "Young Woman / Emotional": {"tld": "com.au", "pitch": 1.05},
    "Child / Innocent": {"tld": "ca", "pitch": 1.09},
    "British Storyteller": {"tld": "co.uk", "pitch": 0.97},
    "Dramatic Villain / Tense": {"tld": "co.za", "pitch": 0.88},
}

VISUAL_STYLES = {
    "3D Animated Feature Film": (
        "high-quality stylized 3D animated feature film, expressive faces, "
        "detailed materials, cinematic volumetric lighting"
    ),
    "Japanese Anime Cinema": (
        "beautiful Japanese animated cinema, detailed painted backgrounds, "
        "expressive characters, atmospheric skies, cinematic lighting"
    ),
    "Hollywood 35mm Live-Action": (
        "35mm anamorphic live-action cinema still, natural skin texture, "
        "shallow depth of field, cinematic lighting"
    ),
    "Watercolor Animation": (
        "hand-painted watercolor animation, rich painted environments, "
        "soft textures, warm atmospheric light"
    ),
    "Dark Graphic Novel / Noir": (
        "cinematic graphic novel illustration, dramatic ink shadows, "
        "strong composition, restrained neon and amber highlights"
    ),
}

COLOR_LUTS = {
    "Warm Golden Nostalgia": (1.06, 1.02, 0.92, 1.08),
    "Moody Teal & Amber Cinema": (0.96, 1.00, 1.08, 1.12),
    "Crisp Natural Daylight": (1.00, 1.00, 1.00, 1.04),
    "Somber Cold Rain": (0.90, 0.96, 1.10, 1.06),
}

GEMINI_MODELS = [
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
]


# ============================================================
# SETTINGS AND API KEYS
# ============================================================

def secret_value(name):
    try:
        return str(st.secrets.get(name, "") or "")
    except Exception:
        return ""


default_gemini = secret_value("GEMINI_API_KEY")
default_hf = secret_value("HF_TOKEN")
default_cf_account = secret_value("CF_ACCOUNT_ID")
default_cf_token = secret_value("CF_API_TOKEN")

with st.sidebar:
    st.header("🎨 Visual Direction")

    style_label = st.selectbox(
        "Global Visual Style",
        list(VISUAL_STYLES.keys()),
    )

    lut_label = st.selectbox(
        "Color Grade",
        list(COLOR_LUTS.keys()),
    )

    film_grain = st.slider(
        "Film Grain",
        0.0,
        12.0,
        3.0,
        0.5,
    )

    aspect_ratio = st.selectbox(
        "Film Format",
        [
            "9:16 Vertical (720 × 1280)",
            "16:9 Landscape (1280 × 720)",
        ],
    )

    num_scenes = st.slider(
        "Number of Shots",
        min_value=4,
        max_value=10,
        value=6,
    )

    gen_plates = st.checkbox(
        "Generate Character & Environment Reference Plates",
        value=True,
    )

    st.divider()
    st.header("🎼 Voice & Sound")

    music_mood = st.selectbox(
        "Music Mood",
        [
            "Melancholic Piano (A Minor)",
            "Hopeful & Uplifting (C Major)",
            "Tense & Suspenseful (D Minor)",
            "None",
        ],
    )

    foley_type = st.selectbox(
        "Ambient Sound",
        [
            "Soft Rain & Window Patters",
            "Warm Fireplace & Room Tone",
            "Distant City & Wind",
            "None",
        ],
    )

    music_volume = st.slider(
        "Music Volume",
        0.0,
        0.35,
        0.12,
    )

    caption_style = st.selectbox(
        "Subtitle Style",
        [
            "TikTok Bold Safe-Zone",
            "Cinematic Letterbox",
            "None",
        ],
    )

    st.divider()
    st.header("🔑 API Connections")

    with st.expander("API keys", expanded=not bool(default_gemini)):
        gemini_key = st.text_input(
            "Google Gemini API Key",
            value=default_gemini,
            type="password",
        )

        hf_token = st.text_input(
            "Hugging Face Token",
            value=default_hf,
            type="password",
        )

        cf_account = st.text_input(
            "Cloudflare Account ID",
            value=default_cf_account,
            type="password",
        )

        cf_token = st.text_input(
            "Cloudflare API Token",
            value=default_cf_token,
            type="password",
        )


# ============================================================
# GENERAL HELPERS
# ============================================================

def safe_filename(value):
    value = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(value))
    return value.strip("_")[:70] or "cinema_film"


def clean_text(value, fallback=""):
    if value is None:
        return fallback
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value).strip() or fallback


def extract_json(raw_text):
    raw_text = str(raw_text or "").strip()

    if raw_text.startswith("```"):
        raw_text = re.sub(r"^```(?:json)?", "", raw_text).strip()
        raw_text = re.sub(r"```$", "", raw_text).strip()

    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:
        start = raw_text.find("{")
        end = raw_text.rfind("}")

        if start >= 0 and end > start:
            return json.loads(raw_text[start:end + 1])

        raise ValueError("The story model did not return valid JSON.")


def clamp(value, low, high, default):
    try:
        return max(low, min(high, float(value)))
    except (TypeError, ValueError):
        return default


# ============================================================
# PHASE 1 — STORY AND BLUEPRINT
# ============================================================

def validate_blueprint(data, expected_scenes):
    if not isinstance(data, dict):
        raise ValueError("Blueprint response is not a JSON object.")

    required = [
        "title",
        "three_second_hook",
        "emotional_arc_summary",
        "primary_location_plate",
        "characters",
        "scenes",
    ]

    for field in required:
        if field not in data:
            raise ValueError(f"Blueprint is missing: {field}")

    data["title"] = clean_text(data["title"], "Untitled Film")
    data["three_second_hook"] = clean_text(data["three_second_hook"])
    data["emotional_arc_summary"] = clean_text(
        data["emotional_arc_summary"]
    )
    data["primary_location_plate"] = clean_text(
        data["primary_location_plate"]
    )

    characters = data["characters"]

    if not isinstance(characters, dict) or not characters:
        raise ValueError("The blueprint needs at least one character.")

    clean_characters = {}

    for name, description in characters.items():
        clean_characters[
            clean_text(name, "Character")
        ] = clean_text(description, "Detailed character description")

    data["characters"] = clean_characters

    scenes = data["scenes"]

    if not isinstance(scenes, list):
        raise ValueError("Blueprint scenes must be a list.")

    if len(scenes) != expected_scenes:
        raise ValueError(
            f"The story model returned {len(scenes)} shots, "
            f"but {expected_scenes} were requested. Please generate again."
        )

    allowed_moves = {
        "zoom_in",
        "zoom_out",
        "pan_left",
        "pan_right",
    }

    clean_scenes = []

    for index, scene in enumerate(scenes):
        if not isinstance(scene, dict):
            raise ValueError(f"Shot {index + 1} is invalid.")

        role = clean_text(
            scene.get("speaker_role"),
            "Narrator (Deep Male)",
        )

        if role not in VOICE_CAST:
            role = "Narrator (Deep Male)"

        move = clean_text(
            scene.get("camera_move"),
            "zoom_in",
        ).lower()

        if move not in allowed_moves:
            move = "zoom_in"

        dialogue = clean_text(scene.get("dialogue"), "")

        if len(dialogue.split()) > 22:
            raise ValueError(
                f"Shot {index + 1} has too much dialogue. "
                "Keep each spoken line to 22 words or fewer."
            )

        if not clean_text(scene.get("vocal_cue")):
            raise ValueError(
                f"Shot {index + 1} is missing its acting cue."
            )

        clean_scene = {
            "scene_number": index + 1,
            "location_time": clean_text(
                scene.get("location_time"),
                "Cinematic location",
            ),
            "shot_type": clean_text(
                scene.get("shot_type"),
                "Medium cinematic shot",
            ),
            "camera_move": move,
            "speaker_role": role,
            "vocal_cue": clean_text(
                scene.get("vocal_cue"),
                "[natural delivery]",
            ),
            "dialogue": dialogue,
            "pitch_shift": clean_text(
                scene.get("pitch_shift"),
                "neutral",
            ).lower(),
            "hold_seconds": clamp(
                scene.get("hold_seconds"),
                0.3,
                1.5,
                0.7,
            ),
            "shot_duration_seconds": clamp(
                scene.get("shot_duration_seconds"),
                5.0,
                10.0,
                7.0,
            ),
            "score_intensity": clamp(
                scene.get("score_intensity"),
                0.2,
                1.8,
                1.0,
            ),
            "micro_expression": clean_text(
                scene.get("micro_expression"),
                "Subtle expressive facial movement",
            ),
            "living_background": clean_text(
                scene.get("living_background"),
                "Atmospheric background detail",
            ),
            "visual_prompt": clean_text(
                scene.get("visual_prompt"),
                "Cinematic scene with expressive characters",
            ),
        }

        clean_scenes.append(clean_scene)

    data["scenes"] = clean_scenes
    return data


def generate_five_phase_blueprint(client, idea, style_desc, scenes_count):
    roles = ", ".join(VOICE_CAST.keys())

    prompt = f"""
You are an expert feature-film director, screenwriter and sound designer.

Create a complete cinematic production blueprint from this concept:

{idea}

GLOBAL VISUAL STYLE:
{style_desc}

STORY REQUIREMENTS:
1. Shot one must open with a compelling visual and emotional hook
   that works within the first three seconds.
2. Build rising tension, a turning point, a climax and an emotional
   resolution.
3. Use concise, natural dialogue. Every spoken line must have an
   explicit acting or vocal cue.
4. Use varied wide, medium, over-the-shoulder and extreme close-up shots.
5. Give each shot a specific micro-expression and living background detail.
6. Use camera movement only from:
   zoom_in, zoom_out, pan_left, pan_right.
7. Every shot must have a duration between 5 and 10 seconds.
8. Keep dialogue to 22 words or fewer per shot.
9. Choose a voice role from this exact list:
   {roles}
10. Character descriptions must specify approximate age, facial features,
    hairstyle, clothing, colors and textures.
11. Keep character appearance and clothing consistent in every shot.
12. The master environment description must contain no people.

Return exactly {scenes_count} shots.

Return ONLY valid JSON in this structure:

{{
  "title": "Film title",
  "three_second_hook": "Opening visual and audio hook",
  "emotional_arc_summary": "Story arc and emotional resolution",
  "primary_location_plate": "Detailed empty environment description",
  "characters": {{
    "Character Name": "Detailed locked character description"
  }},
  "scenes": [
    {{
      "scene_number": 1,
      "location_time": "Location and time",
      "shot_type": "Wide, medium, OTS or extreme close-up",
      "camera_move": "zoom_in",
      "speaker_role": "Narrator (Deep Male)",
      "vocal_cue": "[whispering, hesitant]",
      "dialogue": "Short spoken line",
      "pitch_shift": "neutral",
      "hold_seconds": 0.7,
      "shot_duration_seconds": 7,
      "score_intensity": 1.0,
      "micro_expression": "Specific visible emotional cue",
      "living_background": "Specific subtle environmental detail",
      "visual_prompt": "Complete cinematic image description"
    }}
  ]
}}
"""

    last_error = None

    for model_name in GEMINI_MODELS:
        for attempt in range(2):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                    ),
                )

                blueprint = extract_json(response.text)

                return validate_blueprint(
                    blueprint,
                    scenes_count,
                )

            except Exception as exc:
                last_error = exc
                if attempt == 0:
                    time.sleep(2)

    raise RuntimeError(
        f"Story blueprint generation failed: {last_error}"
    )


# ============================================================
# IMAGE QUALITY AND GENERATION
# ============================================================

def verify_image(image, width, height):
    try:
        image = image.convert("RGB")
        image = image.resize(
            (width, height),
            Image.Resampling.LANCZOS,
        )

        pixels = np.asarray(image)

        if pixels.ndim != 3 or pixels.shape[2] != 3:
            raise ValueError("Invalid image channels.")

        if float(np.std(pixels)) < 8.0:
            raise ValueError("Image is too visually flat.")

        if not np.isfinite(pixels).all():
            raise ValueError("Image contains invalid pixel values.")

        return image

    except Exception as exc:
        raise ValueError(f"Image quality check failed: {exc}")


def create_local_atmospheric_frame(prompt, width, height, seed):
    """
    Offline emergency fallback. This creates an atmospheric background,
    not a character-accurate AI illustration.
    """

    rng = np.random.default_rng(seed)

    if any(word in prompt.lower() for word in ["night", "dark", "rain"]):
        top = np.array([13, 22, 42], dtype=float)
        bottom = np.array([65, 49, 57], dtype=float)
    elif any(word in prompt.lower() for word in ["sun", "gold", "warm"]):
        top = np.array([67, 91, 130], dtype=float)
        bottom = np.array([224, 151, 87], dtype=float)
    else:
        top = np.array([35, 65, 95], dtype=float)
        bottom = np.array([120, 104, 98], dtype=float)

    gradient = np.linspace(0, 1, height)[:, None, None]
    image = top[None, None, :] * (1 - gradient)
    image += bottom[None, None, :] * gradient
    image = np.broadcast_to(image, (height, width, 3)).copy()

    noise = rng.normal(0, 3.5, (height, width, 1))
    image += noise

    yy, xx = np.mgrid[0:height, 0:width]

    glow_x = int(width * rng.uniform(0.2, 0.8))
    glow_y = int(height * rng.uniform(0.2, 0.55))
    radius = max(width, height) * 0.23

    glow = np.exp(
        -(
            (xx - glow_x) ** 2
            + (yy - glow_y) ** 2
        ) / (2 * radius ** 2)
    )

    image[:, :, 0] += glow * 65
    image[:, :, 1] += glow * 42
    image[:, :, 2] += glow * 20

    image = np.clip(image, 0, 255).astype(np.uint8)
    return Image.fromarray(image, "RGB")


def cloudflare_image(prompt, width, height, seed, account, token):
    base = "https://cloudflare.com"
    endpoint = f"{base}/client/v4/accounts/{account}/ai/run/@cf/black-forest-labs/flux-1-schnell"

    response = requests.post(
        endpoint,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
        json={
            "prompt": prompt[:1000],
            "num_steps": 6,
        },
        timeout=90,
    )

    response.raise_for_status()

    content_type = response.headers.get("content-type", "").lower()

    if "image/" in content_type:
        return Image.open(BytesIO(response.content)).convert("RGB")

    result = response.json().get("result", {})
    encoded = result.get("image")

    if not encoded:
        raise ValueError("Cloudflare returned no image.")

    image_bytes = base64.b64decode(encoded)
    return Image.open(BytesIO(image_bytes)).convert("RGB")

def huggingface_image(prompt, width, height, seed, token):
    from huggingface_hub import InferenceClient

    client = InferenceClient(
        provider="auto",
        api_key=token,
    )

    image = client.text_to_image(
        prompt=prompt,
        model="black-forest-labs/FLUX.1-schnell",
        width=width,
        height=height,
        seed=seed,
    )

    return image.convert("RGB")


def pollinations_image(prompt, width, height, seed, model):
    from urllib.parse import quote

    url = (
        "https://image.pollinations.ai/prompt/"
        + quote(prompt[:900])
    )

    response = requests.get(
        url,
        params={
            "width": width,
            "height": height,
            "seed": seed,
            "model": model,
            "nologo": "true",
        },
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=90,
    )

    response.raise_for_status()

    if len(response.content) < 5000:
        raise ValueError("Image response was unexpectedly small.")

    return Image.open(BytesIO(response.content)).convert("RGB")


def generate_verified_image(
    prompt_text,
    width,
    height,
    seed,
    hf_key="",
    cf_account="",
    cf_token="",
):
    prompt = (
        f"{prompt_text}. "
        "Cinematic composition, coherent perspective, detailed lighting, "
        "no text, no subtitles, no watermark."
    )

    errors = []

    # Tier 1: Cloudflare Workers AI
    if cf_account.strip() and cf_token.strip():
        try:
            image = cloudflare_image(
                prompt,
                width,
                height,
                seed,
                cf_account.strip(),
                cf_token.strip(),
            )
            return verify_image(image, width, height)
        except Exception as exc:
            errors.append(f"Cloudflare: {exc}")

    # Tier 2: Hugging Face Inference Providers
    if hf_key.strip():
        try:
            image = huggingface_image(
                prompt,
                width,
                height,
                seed,
                hf_key.strip(),
            )
            return verify_image(image, width, height)
        except Exception as exc:
            errors.append(f"Hugging Face: {exc}")

    # Tier 3: Pollinations fallback
    for model in ["flux", "turbo"]:
        try:
            image = pollinations_image(
                prompt,
                width,
                height,
                seed,
                model,
            )
            return verify_image(image, width, height)
        except Exception as exc:
            errors.append(f"Pollinations {model}: {exc}")
            time.sleep(2)

    # Tier 4: Local atmospheric fallback
    try:
        image = create_local_atmospheric_frame(
            prompt,
            width,
            height,
            seed,
        )
        image = verify_image(image, width, height)
        return image, "local_fallback"
    except Exception as exc:
        errors.append(f"Local fallback: {exc}")

    raise RuntimeError(
        "All image-generation methods failed. "
        + " | ".join(errors[-4:])
    )


# ============================================================
# PHASE 4 — VOICE GENERATION
# ============================================================

def synthesize_character_voice(
    text,
    role_name,
    pitch_shift,
    out_wav,
):
    text = clean_text(text)

    if not text:
        raise ValueError("Cannot synthesize an empty dialogue line.")

    profile = VOICE_CAST.get(
        role_name,
        {"tld": "com", "pitch": 0.96},
    )

    raw_mp3 = out_wav + "_raw.mp3"
    decoded_wav = out_wav + "_dec.wav"

    try:
        tts = gTTS(
            text=text,
            lang="en",
            tld=profile["tld"],
            slow=False,
        )
        tts.save(raw_mp3)

        # Decode MP3 directly with FFmpeg to avoid MoviePy/NumPy stack errors
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                raw_mp3,
                "-ar",
                "24000",
                "-ac",
                "2",
                decoded_wav,
            ],
            capture_output=True,
            check=True,
        )

        fps, raw_samples = wavfile.read(decoded_wav)
        samples = raw_samples.astype(np.float32) / 32767.0

        if samples.ndim == 1:
            samples = np.column_stack([samples, samples])

        pitch_factor = float(profile["pitch"])

        if pitch_shift == "up":
            pitch_factor *= 1.04
        elif pitch_shift == "down":
            pitch_factor *= 0.95

        pitch_factor = max(0.75, min(1.25, pitch_factor))

        if abs(pitch_factor - 1.0) > 0.001:
            samples = resample_poly(
                samples,
                up=100,
                down=max(1, int(round(100 / pitch_factor))),
                axis=0,
            )

        peak = float(np.max(np.abs(samples))) if samples.size else 0

        if peak > 0:
            samples = samples / max(1.0, peak) * 0.92

        samples = np.clip(samples, -1.0, 1.0)
        stereo_int16 = (samples * 32767).astype(np.int16)

        wavfile.write(
            out_wav,
            fps,
            stereo_int16,
        )

        return out_wav

    finally:
        for tmp in (raw_mp3, decoded_wav):
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass

# ============================================================
# PHASE 4 — PROCEDURAL SCORE AND AMBIENCE
# ============================================================

def generate_foley_and_score(
    duration_sec,
    mood,
    foley,
    scene_timings,
    base_vol,
    out_wav,
):
    sr = 22050
    duration_sec = max(1.0, float(duration_sec))
    total_samples = int(sr * duration_sec)

    t = np.arange(total_samples, dtype=np.float64) / sr
    mix = np.zeros(total_samples, dtype=np.float64)

    if mood != "None" and base_vol > 0:
        if "Melancholic" in mood:
            freqs = [220.0, 261.63, 329.63, 392.0]
        elif "Hopeful" in mood:
            freqs = [261.63, 329.63, 392.0, 493.88]
        else:
            freqs = [146.83, 174.61, 207.65, 246.94]

        score = np.zeros(total_samples, dtype=np.float64)

        for index, frequency in enumerate(freqs):
            swell = (
                0.55
                + 0.45
                * np.sin(
                    2 * np.pi * (0.07 + index * 0.02) * t
                )
            )

            score += swell * np.sin(
                2 * np.pi * frequency * t
            )

        score /= max(1e-6, np.max(np.abs(score)))

        envelope = np.full(
            total_samples,
            float(base_vol),
            dtype=np.float64,
        )

        for start_s, end_s, intensity in scene_timings:
            start_i = max(0, int(start_s * sr))
            end_i = min(total_samples, int(end_s * sr))

            if end_i > start_i:
                envelope[start_i:end_i] = (
                    base_vol * float(intensity)
                )

        mix += score * envelope

    if foley != "None":
        rng = np.random.default_rng(42)
        noise = rng.normal(0, 1, total_samples)

        if "Rain" in foley:
            kernel_size = 15
            level = 0.035
        elif "Fireplace" in foley:
            kernel_size = 25
            level = 0.025
        else:
            kernel_size = 40
            level = 0.030

        kernel = np.ones(kernel_size) / kernel_size

        # Efficient moving-average ambience.
        ambience = np.convolve(
            noise,
            kernel,
            mode="same",
        ) * level

        if "Fireplace" in foley:
            crackles = (
                rng.random(total_samples) > 0.9985
            ).astype(float) * 0.12

            ambience += crackles

        mix += ambience

    fade = min(int(sr * 1.0), total_samples // 4)

    if fade > 0:
        mix[:fade] *= np.linspace(0, 1, fade)
        mix[-fade:] *= np.linspace(1, 0, fade)

    mix = np.clip(mix, -0.90, 0.90)

    stereo = np.column_stack([mix, mix])

    wavfile.write(
        out_wav,
        sr,
        (stereo * 32767).astype(np.int16),
    )

    return out_wav


# ============================================================
# PHASE 5 — COLOR GRADE AND CAPTIONS
# ============================================================

def load_font(size):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
        "DejaVuSans-Bold.ttf",
    ]

    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except Exception:
            continue

    return ImageFont.load_default()


def wrap_caption(draw, text, font, max_width):
    words = clean_text(text).split()
    lines = []
    current = ""

    for word in words:
        test = f"{current} {word}".strip()

        if draw.textbbox((0, 0), test, font=font)[2] <= max_width:
            current = test
        else:
            if current:
                lines.append(current)
            current = word

    if current:
        lines.append(current)

    return lines


def apply_color_lut_and_captions(
    pil_img,
    text,
    lut_name,
    grain_amt,
    cap_style,
):
    r_mul, g_mul, b_mul, contrast = COLOR_LUTS.get(
        lut_name,
        (1.0, 1.0, 1.0, 1.0),
    )

    arr = np.asarray(
        pil_img.convert("RGB"),
        dtype=np.float32,
    ).copy()

    arr[:, :, 0] *= r_mul
    arr[:, :, 1] *= g_mul
    arr[:, :, 2] *= b_mul

    if grain_amt > 0:
        rng = np.random.default_rng(123)
        grain = rng.normal(
            0,
            grain_amt,
            (arr.shape[0], arr.shape[1], 1),
        )
        arr += grain

    arr = np.clip(arr, 0, 255).astype(np.uint8)

    graded = ImageEnhance.Contrast(
        Image.fromarray(arr)
    ).enhance(contrast)

    if cap_style == "None" or not clean_text(text):
        return np.asarray(graded)

    draw = ImageDraw.Draw(graded, "RGBA")
    width, height = graded.size

    if cap_style == "Cinematic Letterbox":
        bar_height = int(height * 0.08)

        draw.rectangle(
            [(0, 0), (width, bar_height)],
            fill=(0, 0, 0, 255),
        )

        draw.rectangle(
            [(0, height - bar_height), (width, height)],
            fill=(0, 0, 0, 255),
        )

    font_size = max(20, int(width * 0.035))
    font = load_font(font_size)

    max_width = width - int(width * 0.14)
    lines = wrap_caption(
        draw,
        text,
        font,
        max_width,
    )

    # Keep captions readable and within the safe area.
    max_lines = 3
    lines = lines[:max_lines]

    line_height = int(font_size * 1.35)
    box_height = line_height * len(lines) + 32

    bottom_margin = int(height * 0.11)
    box_bottom = height - bottom_margin
    box_top = max(
        int(height * 0.60),
        box_bottom - box_height,
    )

    box_left = int(width * 0.06)
    box_right = width - box_left

    draw.rounded_rectangle(
        [(box_left, box_top), (box_right, box_bottom)],
        radius=16,
        fill=(5, 8, 15, 205),
    )

    y = box_top + 16

    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        text_width = bbox[2] - bbox[0]
        x = (width - text_width) // 2

        draw.text(
            (x + 2, y + 2),
            line,
            font=font,
            fill=(0, 0, 0, 255),
        )

        draw.text(
            (x, y),
            line,
            font=font,
            fill=(255, 250, 235, 255),
        )

        y += line_height

    return np.asarray(graded)


# ============================================================
# PHASE 3 — CINEMATIC CAMERA MOVEMENT
# ============================================================

def build_cinematic_shot(
    img_array,
    audio_wav,
    move="zoom_in",
    hold_sec=0.5,
    target_duration=7.0,
):
    audio = AudioFileClip(audio_wav)

    target_duration = clamp(
        target_duration,
        5.0,
        10.0,
        7.0,
    )

    hold_sec = clamp(
        hold_sec,
        0.3,
        1.5,
        0.7,
    )

    # Do not cut spoken dialogue. If speech is longer than the
    # requested shot, preserve the audio and extend the still.
    duration = max(
        target_duration,
        audio.duration + hold_sec,
    )

    duration = max(1.0, duration)

    base_clip = ImageClip(img_array).set_duration(duration)

    def camera_transform(get_frame, t):
        frame = get_frame(t)
        frame_h, frame_w = frame.shape[:2]

        progress = min(1.0, max(0.0, t / duration))

        if move == "zoom_in":
            scale = 1.0 + 0.10 * progress
            crop_w = int(frame_w / scale)
            crop_h = int(frame_h / scale)
            x1 = (frame_w - crop_w) // 2
            y1 = (frame_h - crop_h) // 2

        elif move == "zoom_out":
            scale = 1.10 - 0.10 * progress
            crop_w = int(frame_w / scale)
            crop_h = int(frame_h / scale)
            x1 = (frame_w - crop_w) // 2
            y1 = (frame_h - crop_h) // 2

        else:
            crop_w = int(frame_w * 0.90)
            crop_h = int(frame_h * 0.90)
            y1 = (frame_h - crop_h) // 2

            if move == "pan_left":
                x1 = int((frame_w - crop_w) * (1.0 - progress))
            else:
                x1 = int((frame_w - crop_w) * progress)

        x1 = max(0, min(frame_w - crop_w, x1))
        y1 = max(0, min(frame_h - crop_h, y1))

        cropped = frame[
            y1:y1 + crop_h,
            x1:x1 + crop_w,
        ]

        return np.asarray(
            Image.fromarray(cropped).resize(
                (frame_w, frame_h),
                Image.Resampling.BILINEAR,
            )
        )

    clip = base_clip.fl(camera_transform)
    clip = clip.set_audio(audio)

    return clip, audio


# ============================================================
# VIDEO VERIFICATION
# ============================================================

def verify_mp4(path):
    if not os.path.exists(path):
        raise RuntimeError("The MP4 file was not created.")

    if os.path.getsize(path) < 10000:
        raise RuntimeError("The MP4 file is unexpectedly small.")

    command = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        path,
        "-f",
        "null",
        "-",
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=180,
    )

    if result.returncode != 0:
        raise RuntimeError(
            "The exported MP4 failed its decode check: "
            + result.stderr[-1200:]
        )

    return True


# ============================================================
# MAIN USER INTERFACE
# ============================================================

story_prompt = st.text_area(
    "✍️ Describe your film idea, story, emotional theme or moral",
    placeholder=(
        "Example: A retired clockmaker repairs an antique music box "
        "for a young girl and discovers an unopened letter from his "
        "estranged son..."
    ),
    height=120,
    max_chars=3000,
)

st.caption(
    "Production note: the current renderer animates cinematic still "
    "images using camera moves. It does not yet generate true "
    "frame-to-frame AI video motion."
)

if st.button(
    "🎬 Execute Full 5-Phase Film Production",
    type="primary",
    use_container_width=True,
):
    if not gemini_key.strip():
        st.error("Add your Google Gemini API key in the sidebar.")
        st.stop()

    if not story_prompt.strip():
        st.warning("Enter a story concept before starting.")
        st.stop()

    width, height = (
        (720, 1280)
        if "9:16" in aspect_ratio
        else (1280, 720)
    )

    style_desc = VISUAL_STYLES[style_label]

    # All temporary files are removed after the MP4 bytes are loaded.
    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            client = genai.Client(
                api_key=gemini_key.strip()
            )

            clips = []
            audio_resources = []
            master_video = None
            final_audio = None

            video_bytes = None
            film_title = "Untitled Film"
            film_duration = 0.0
            fallback_count = 0
            script_scenes = []

            try:
                with st.status(
                    "🎥 Running the five-phase production pipeline...",
                    expanded=True,
                ) as status:

                    # ------------------------------------------------
                    # PHASE 1 — BLUEPRINT
                    # ------------------------------------------------

                    st.write(
                        "📝 **Phase 1/5 — Story, hook and screenplay**"
                    )

                    blueprint = generate_five_phase_blueprint(
                        client,
                        story_prompt,
                        style_desc,
                        num_scenes,
                    )

                    film_title = blueprint["title"]
                    script_scenes = blueprint["scenes"]

                    st.success(
                        f"**{film_title}** — "
                        f"{blueprint['three_second_hook']}"
                    )

                    st.info(
                        "**Director's story arc:** "
                        + blueprint["emotional_arc_summary"]
                    )

                    # ------------------------------------------------
                    # PHASE 2 — CHARACTER AND WORLD DESIGN
                    # ------------------------------------------------

                    st.write(
                        "🌍 **Phase 2/5 — Character and world design**"
                    )

                    characters = blueprint["characters"]

                    character_bible = " ".join(
                        f"{name}: {description}."
                        for name, description in characters.items()
                    )

                    with st.expander(
                        "🎭 Character Bible and Environment",
                        expanded=True,
                    ):
                        for name, description in characters.items():
                            st.markdown(
                                f"- **{name}:** {description}"
                            )

                        st.markdown(
                            "**Master environment:** "
                            + blueprint["primary_location_plate"]
                        )

                        if gen_plates:
                            plate_cols = st.columns(2)

                            lead_name = next(iter(characters))
                            lead_desc = characters[lead_name]

                            with plate_cols[0]:
                                character_plate = generate_verified_image(
                                    (
                                        "Character reference portrait and "
                                        "front-side appearance study. "
                                        f"{lead_desc}. {style_desc}"
                                    ),
                                    720,
                                    720,
                                    501,
                                    hf_token,
                                    cf_account,
                                    cf_token,
                                )

                                if isinstance(character_plate, tuple):
                                    character_plate = character_plate[0]

                                st.image(
                                    character_plate,
                                    caption=f"Character reference: {lead_name}",
                                    width=260,
                                )

                            with plate_cols[1]:
                                environment_plate = generate_verified_image(
                                    (
                                        "Empty master environment plate, "
                                        "no people, no characters. "
                                        f"{blueprint['primary_location_plate']}. "
                                        f"{style_desc}"
                                    ),
                                    width,
                                    height,
                                    502,
                                    hf_token,
                                    cf_account,
                                    cf_token,
                                )

                                if isinstance(environment_plate, tuple):
                                    environment_plate = environment_plate[0]

                                st.image(
                                    environment_plate,
                                    caption="Master environment reference",
                                    width=260,
                                )

                    # ------------------------------------------------
                    # PHASE 3 AND 4 — VISUALS AND VOICES
                    # ------------------------------------------------

                    st.write(
                        "🎥 **Phase 3/5 — Cinematic shot production**"
                    )

                    gallery = st.columns(min(num_scenes, 5))
                    scene_timings = []
                    cursor_t = 0.0

                    for index, scene in enumerate(script_scenes):
                        shot_number = scene["scene_number"]
                        role = scene["speaker_role"]

                        st.write(
                            f"**Shot {shot_number}/{num_scenes}** — "
                            f"{scene['shot_type']} | {role} | "
                            f"`{scene['camera_move']}`"
                        )

                        full_visual_prompt = (
                            f"{scene['shot_type']}. "
                            f"{scene['location_time']}. "
                            f"{scene['visual_prompt']}. "
                            f"Micro-expression: {scene['micro_expression']}. "
                            f"Living background: {scene['living_background']}. "
                            f"Character descriptions: {character_bible}. "
                            f"Global style: {style_desc}. "
                            "Keep the visual composition coherent."
                        )

                        image_result = generate_verified_image(
                            full_visual_prompt,
                            width,
                            height,
                            800 + index,
                            hf_token,
                            cf_account,
                            cf_token,
                        )

                        image_source = "AI image"

                        if isinstance(image_result, tuple):
                            image, image_source = image_result
                        else:
                            image = image_result

                        if image_source == "local_fallback":
                            fallback_count += 1

                        with gallery[index % len(gallery)]:
                            st.image(
                                image,
                                caption=f"Shot {shot_number}",
                                use_container_width=True,
                            )

                        voice_path = os.path.join(
                            temp_dir,
                            f"voice_{shot_number}.wav",
                        )

                        synthesize_character_voice(
                            scene["dialogue"],
                            role,
                            scene["pitch_shift"],
                            voice_path,
                        )

                        graded_frame = apply_color_lut_and_captions(
                            image,
                            scene["dialogue"],
                            lut_label,
                            film_grain,
                            caption_style,
                        )

                        clip, voice_audio = build_cinematic_shot(
                            graded_frame,
                            voice_path,
                            scene["camera_move"],
                            scene["hold_seconds"],
                            scene["shot_duration_seconds"],
                        )

                        clips.append(clip)
                        audio_resources.append(voice_audio)

                        scene_timings.append(
                            (
                                cursor_t,
                                cursor_t + clip.duration,
                                scene["score_intensity"],
                            )
                        )

                        cursor_t += clip.duration

                    # ------------------------------------------------
                    # PHASE 4 — SOUND MIX
                    # ------------------------------------------------

                    st.write(
                        "🎼 **Phase 4/5 — Voice, score and ambience mix**"
                    )

                    if not clips:
                        raise RuntimeError("No cinematic shots were produced.")

                    master_video = concatenate_videoclips(
                        clips,
                        method="compose",
                    )

                    if (
                        music_mood != "None"
                        and music_volume > 0
                    ) or foley_type != "None":

                        bed_path = os.path.join(
                            temp_dir,
                            "sound_bed.wav",
                        )

                        generate_foley_and_score(
                            master_video.duration,
                            music_mood,
                            foley_type,
                            scene_timings,
                            music_volume,
                            bed_path,
                        )

                        bed_audio = AudioFileClip(bed_path)
                        audio_resources.append(bed_audio)

                        bed_audio = bed_audio.set_duration(
                            master_video.duration
                        )

                        audio_tracks = [master_video.audio, bed_audio]

                        final_audio = CompositeAudioClip(
                            audio_tracks
                        ).set_duration(master_video.duration)

                        master_video = master_video.set_audio(
                            final_audio
                        )

                    # ------------------------------------------------
                    # PHASE 5 — EXPORT AND AUDIT
                    # ------------------------------------------------

                    st.write(
                        "🎞️ **Phase 5/5 — Assembly and MP4 verification**"
                    )

                    out_path = os.path.join(
                        temp_dir,
                        "cinema_master.mp4",
                    )

                    master_video.write_videofile(
                        out_path,
                        fps=24,
                        codec="libx264",
                        audio_codec="aac",
                        preset="medium",
                        threads=2,
                        logger=None,
                    )

                    verify_mp4(out_path)

                    with open(out_path, "rb") as video_file:
                        video_bytes = video_file.read()

                    film_duration = float(master_video.duration)

                    status.update(
                        label="✅ Production and MP4 decode check completed",
                        state="complete",
                        expanded=False,
                    )

            finally:
                # Close MoviePy resources before temporary files disappear.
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

            # --------------------------------------------------------
            # SCREENING ROOM
            # --------------------------------------------------------

            st.divider()
            st.subheader(f"🍿 Screening Room: {film_title}")

            st.video(video_bytes)

            st.download_button(
                label="⬇️ Download Master Film (.MP4)",
                data=video_bytes,
                file_name=(
                    f"{safe_filename(film_title)}_Cinema_Master.mp4"
                ),
                mime="video/mp4",
                type="primary",
                use_container_width=True,
            )

            st.success(
                f"MP4 decode check passed. "
                f"{len(script_scenes)} shots assembled. "
                f"Duration: {film_duration:.1f} seconds."
            )

            if fallback_count:
                st.warning(
                    f"{fallback_count} shot(s) used the local atmospheric "
                    "fallback because online image services were unavailable. "
                    "Review those shots before publishing."
                )

            st.markdown("### 📜 Production Script and Acting Cues")

            for scene in script_scenes:
                st.markdown(
                    f"**Shot {scene['scene_number']}** — "
                    f"`{scene['shot_type']}` | "
                    f"`{scene['camera_move']}`"
                )

                st.markdown(
                    f"**{scene['speaker_role']}** "
                    f"*{scene['vocal_cue']}*"
                )

                st.markdown(
                    f"> {scene['dialogue']}"
                )

                st.caption(
                    f"Location: {scene['location_time']} | "
                    f"Micro-expression: {scene['micro_expression']} | "
                    f"Background: {scene['living_background']}"
                )

            st.caption(
                "Technical audit: the exported MP4 was checked for "
                "successful decoding. This does not certify every frame's "
                "artistic quality, character consistency or story accuracy."
            )

    except Exception as exc:
        st.error(
            "Production stopped because an error occurred:"
        )
        st.exception(exc)
        st.info(
            "If the error mentions an API, check the corresponding key "
            "and service access. If it mentions FFmpeg or MoviePy, check "
            "the deployment environment and package installation."
        )
