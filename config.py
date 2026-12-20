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
PIXABAY_API_KEY = _secret("59292740-4c0a1bc8defaf5799c29fc334")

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
    "Hollywood Short Film / Emotional Drama": "Deeply moving Hollywood cinema drama, natural subtext-rich dialogue, dramatic pauses, strong emotional payoff.",
    "Bollywood Cinema / Family & Romance": "Vibrant Bollywood cinematic storytelling, heartfelt family emotions, dramatic turning points, poetic dialogue, grand atmosphere.",
    "2D Brand Commercial (Foodpanda Style)": "Upbeat, colorful 2D brand storytelling, relatable everyday hero, witty energetic dialogue, clear problem-solution hook.",
    "Classic 3D Cartoon (Mickey / Pixar Style)": "Expressive slapstick and heartwarming cartoon adventure, exaggerated funny reactions, bouncy comedic timing, family moral.",
    "Single-Presenter Awareness / Explainer Video": "Direct-to-camera authoritative yet warm presenter speaking clearly to the audience, illustrating real-world facts and solutions.",
    "Funny Comedy Skit / Viral Humor": "Fast-paced comedy skit, sharp punchlines, awkward pauses, exaggerated expressions, hilarious twist ending.",
    "Action & Suspense Thriller": "High-stakes thriller, tense confrontation, crisp fast dialogue, dramatic shadows, urgent pacing.",
}

VISUAL_STYLES = {
    "3D Animated Feature Film (Pixar / Mickey Style)": (
        "high-quality stylized 3D animated feature film, big expressive cartoon eyes, "
        "smooth sculpted surfaces, cinematic volumetric lighting, 8k render"
    ),
    "2D Flat Vector Animation (Foodpanda Brand Style)": (
        "modern 2D flat vector character animation, bold clean outlines, vibrant coral and warm colors, "
        "expressive cartoon faces, commercial illustration style, Behance award-winning 2D art"
    ),
    "Bollywood Grand Cinema": (
        "rich Bollywood 35mm cinema still, warm golden festive lighting, vibrant colors, "
        "expressive emotional acting, shallow depth of field, cinematic framing"
    ),
    "Hollywood 35mm Live-Action": (
        "35mm anamorphic Hollywood cinema still, natural skin texture, "
        "moody chiaroscuro lighting, shallow depth of field, film grain"
    ),
    "Single-Presenter Studio / Real-World": (
        "clean 4K studio camera shot of an expressive human presenter speaking naturally, "
        "soft key lighting, realistic modern background, crisp focus"
    ),
    "Japanese Anime Cinema": (
        "beautiful Japanese animated cinema, detailed painted backgrounds, "
        "expressive characters, atmospheric skies, Makoto Shinkai lighting"
    ),
}

COLOR_LUTS = {
    "Warm Golden Nostalgia": (1.06, 1.02, 0.92, 1.08),
    "Moody Teal & Amber Cinema": (0.96, 1.00, 1.08, 1.12),
    "Vibrant Commercial Pop": (1.05, 1.04, 1.04, 1.10),
    "Crisp Natural Daylight": (1.00, 1.00, 1.00, 1.04),
    "Somber Cold Rain": (0.90, 0.96, 1.10, 1.06),
}
