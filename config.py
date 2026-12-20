import os
import streamlit as st


# --------------------------------------------------
# API KEYS
# --------------------------------------------------

def get_secret(name, default=""):
    """Read Streamlit secrets safely, then environment variables."""
    try:
        value = st.secrets.get(name, default)
        if value:
            return value
    except Exception:
        pass

    return os.getenv(name, default)


GEMINI_API_KEY = get_secret("GEMINI_API_KEY")
HF_TOKEN = get_secret("HF_TOKEN")

CF_ACCOUNT_ID = get_secret("CF_ACCOUNT_ID")
CF_API_TOKEN = get_secret("CF_API_TOKEN")


# --------------------------------------------------
# AI MODEL SETTINGS
# --------------------------------------------------

GEMINI_MODELS = [
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
]

HF_IMAGE_MODEL = "black-forest-labs/FLUX.1-schnell"

CLOUDFLARE_IMAGE_MODEL = "@cf/black-forest-labs/flux-1-schnell"

POLLINATIONS_MODELS = [
    "flux",
    "turbo",
]


# --------------------------------------------------
# VISUAL STYLE PRESETS
# --------------------------------------------------

VISUAL_STYLES = {
    "3D Pixar / Disney Animation":
        "high-quality stylized 3D animated film, expressive characters, "
        "cinematic lighting, detailed environments",

    "Makoto Shinkai Anime":
        "cinematic Japanese anime, breathtaking skies, rich atmosphere, "
        "detailed backgrounds, emotional lighting",

    "Hollywood 35mm Live-Action":
        "photorealistic Hollywood cinema, 35mm film aesthetic, "
        "natural skin texture, cinematic depth of field",

    "Studio Ghibli Watercolor":
        "hand-painted watercolor animation, whimsical environments, "
        "soft natural lighting, expressive characters",

    "Dark Graphic Novel / Noir":
        "cinematic graphic novel aesthetic, dramatic shadows, "
        "rich textures, atmospheric contrast",
}


# --------------------------------------------------
# COLOR GRADING PRESETS
# --------------------------------------------------

COLOR_LUTS = {
    "Warm Golden Nostalgia": (1.06, 1.02, 0.92, 1.08),
    "Moody Teal & Amber Cinema": (0.96, 1.00, 1.08, 1.12),
    "Crisp Natural Daylight": (1.00, 1.00, 1.00, 1.04),
    "Somber Cold Rain": (0.90, 0.96, 1.10, 1.06),
}


# --------------------------------------------------
# CHARACTER VOICE PROFILES
# --------------------------------------------------

VOICE_CAST = {
    "Narrator (Deep Male)": {
        "tld": "co.uk",
        "pitch": 0.88,
        "slow": False,
    },

    "Narrator (Warm Female)": {
        "tld": "com",
        "pitch": 1.04,
        "slow": False,
    },

    "Old Man / Wise Mentor": {
        "tld": "co.uk",
        "pitch": 0.83,
        "slow": True,
    },

    "Young Man / Hero": {
        "tld": "com",
        "pitch": 0.94,
        "slow": False,
    },

    "Young Woman / Emotional": {
        "tld": "com.au",
        "pitch": 1.08,
        "slow": False,
    },

    "Child / Innocent": {
        "tld": "ca",
        "pitch": 1.18,
        "slow": False,
    },

    "British Storyteller": {
        "tld": "co.uk",
        "pitch": 0.96,
        "slow": False,
    },

    "Dramatic Villain / Tense": {
        "tld": "co.za",
        "pitch": 0.81,
        "slow": True,
    },
}


# --------------------------------------------------
# AUDIO SETTINGS
# --------------------------------------------------

MUSIC_MOODS = [
    "Melancholic Piano",
    "Hopeful Cinematic",
    "Suspense and Tension",
    "Epic Orchestral",
    "Peaceful Ambient",
]

FOLEY_PRESETS = [
    "Rain",
    "Fireplace",
    "City Wind",
    "Forest Ambience",
    "Ocean Waves",
    "None",
]


# --------------------------------------------------
# VIDEO SETTINGS
# --------------------------------------------------

ASPECT_RATIOS = {
    "Vertical 9:16": (1080, 1920),
    "Widescreen 16:9": (1920, 1080),
}

DEFAULT_SHOT_COUNT = 6
MIN_SHOT_DURATION = 5
MAX_SHOT_DURATION = 10

DEFAULT_FILM_GRAIN = 0.08
DEFAULT_CAPTIONS = True


# --------------------------------------------------
# IMAGE GENERATION SETTINGS
# --------------------------------------------------

IMAGE_REQUEST_TIMEOUT = 90
IMAGE_RETRY_DELAY = 3
MIN_IMAGE_BYTES = 5000
MIN_IMAGE_STDDEV = 12

# Ordered fallback providers:
# 1. Cloudflare Workers AI
# 2. Hugging Face Inference Providers
# 3. Pollinations
# 4. Local Pillow/NumPy fallback
IMAGE_PROVIDER_ORDER = [
    "cloudflare",
    "huggingface",
    "pollinations",
    "local",
]


# --------------------------------------------------
# OUTPUT SETTINGS
# --------------------------------------------------

OUTPUT_DIR = "outputs"
TEMP_DIR = "temp"

VIDEO_CODEC = "libx264"
AUDIO_CODEC = "aac"
VIDEO_FPS = 24
VIDEO_PRESET = "medium"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(TEMP_DIR, exist_ok=True)

GENRE_MODES = {
    "Emotional Short Film / Drama": "Deeply moving human drama, subtext-rich dialogue, emotional pauses, cinematic lighting, heartfelt resolution.",
    "Funny Comedy Skit / Viral Humor": "Fast-paced comedy skit, witty jokes, exaggerated funny facial expressions, awkward pauses, comedic timing, hilarious twist ending.",
    "2D Animated Story / Brand Ad (Foodpanda Style)": "Upbeat, colorful 2D vector storytelling, relatable everyday characters, energetic friendly dialogue, clear visual humor, memorable hook.",
    "Action & Suspense Movie": "High-stakes thriller, tense confrontation, sharp fast dialogue, dramatic shadows, urgent pacing, cliffhanger climax.",
    "Kids & Family Cartoon Adventure": "Wholesome, imaginative animated adventure, warm humor, expressive cartoon reactions, uplifting moral."
}
    "2D Flat Vector Animation (Foodpanda Style)": (
        "modern 2D flat vector character animation, bold clean outlines, vibrant coral and warm colors, "
        "expressive cartoon faces, smooth commercial illustration style, Behance award-winning 2D art"
    ),

