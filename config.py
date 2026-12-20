import streamlit as st

def _secret(name):
    try:
        return str(st.secrets.get(name, "") or "")
    except Exception:
        return ""

GEMINI_API_KEY = _secret("GEMINI_API_KEY")
HF_TOKEN = _secret("HF_TOKEN")
CF_ACCOUNT_ID = _secret("CF_ACCOUNT_ID")
CF_API_TOKEN = _secret("CF_API_TOKEN")
COLAB_GPU_URL = _secret("COLAB_GPU_URL")

GEMINI_MODELS = [
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
]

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

GENRE_MODES = {
    "Emotional Short Film / Drama": "Deeply moving human drama, subtext-rich dialogue, emotional pauses, cinematic lighting, heartfelt resolution.",
    "Funny Comedy Skit / Viral Humor": "Fast-paced comedy skit, witty jokes, exaggerated funny facial expressions, awkward pauses, comedic timing, hilarious twist ending.",
    "2D Animated Story / Brand Ad (Foodpanda Style)": "Upbeat, colorful 2D vector storytelling, relatable everyday characters, energetic friendly dialogue, clear visual humor, memorable hook.",
    "Action & Suspense Movie": "High-stakes thriller, tense confrontation, sharp fast dialogue, dramatic shadows, urgent pacing, cliffhanger climax.",
    "Kids & Family Cartoon Adventure": "Wholesome, imaginative animated adventure, warm humor, expressive cartoon reactions, uplifting moral.",
}

VISUAL_STYLES = {
    "3D Animated Feature Film": (
        "high-quality stylized 3D animated feature film, expressive faces, "
        "detailed materials, cinematic volumetric lighting"
    ),
    "2D Flat Vector Animation (Foodpanda Style)": (
        "modern 2D flat vector character animation, bold clean outlines, vibrant coral and warm colors, "
        "expressive cartoon faces, smooth commercial illustration style, Behance award-winning 2D art"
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
