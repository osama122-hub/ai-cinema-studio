import os
import re
import tempfile
import streamlit as st
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFont
from google import genai
from moviepy.editor import (
    ImageClip, AudioFileClip, CompositeAudioClip, concatenate_videoclips
)

from config import (
    GEMINI_API_KEY, HF_TOKEN, CF_ACCOUNT_ID, CF_API_TOKEN,
    VISUAL_STYLES, COLOR_LUTS
)
from phase1_script import generate_series_blueprint
from phase2_3_visuals import generate_verified_image
from phase4_audio import synthesize_character_voice, generate_foley_and_score

st.set_page_config(page_title="AI Cinema Studio Pro", page_icon="🎬", layout="wide")

st.title("🎬 AI Cinema & Multi-Episode Movie Studio")
st.caption("Stage 1: Full Series Script & Multi-Pass Emotion Audit • Stage 2: Episode Selector & HD Video Production")

# --- SIDEBAR CONTROLS ---
with st.sidebar:
    st.header("🎞️ Series & Visual Settings")
    num_episodes = st.slider("Number of Episodes in Movie/Series", 1, 5, 2)
    shots_per_ep = st.slider("Shots per Episode", 4, 8, 5)
    style_label = st.selectbox("Global Visual Style", list(VISUAL_STYLES.keys()))
    lut_label = st.selectbox("Color Grade (LUT)", list(COLOR_LUTS.keys()))
    film_grain = st.slider("35mm Film Grain", 0.0, 10.0, 2.5, 0.5)
    aspect_ratio = st.selectbox("Format", ["9:16 TikTok / Reels (720x1280)", "16:9 YouTube Cinema (1280x720)"])
    gen_plates = st.checkbox("Generate Character & World Plates", value=True)

    st.divider()
    st.header("🎼 Audio & Captions")
    music_mood = st.selectbox("Score Mood", ["Melancholic Piano", "Hopeful Cinematic", "Suspense and Tension", "None"])
    foley_type = st.selectbox("Foley Ambience", ["Rain", "Fireplace", "City Wind", "None"])
    music_volume = st.slider("Score Volume", 0.0, 0.25, 0.07, 0.01)
    caption_style = st.selectbox("Captions", ["TikTok Bold Safe-Zone", "Cinematic Letterbox", "None"])

    st.divider()
    with st.expander("🔑 API Keys", expanded=not bool(GEMINI_API_KEY)):
        gemini_key = st.text_input("Google Gemini API Key", value=GEMINI_API_KEY, type="password")
        cf_account = st.text_input("Cloudflare Account ID", value=CF_ACCOUNT_ID, type="password")
        cf_token = st.text_input("Cloudflare API Token", value=CF_API_TOKEN, type="password")
        hf_token = st.text_input("Hugging Face Token (Backup)", value=HF_TOKEN, type="password")


# --- VIDEO POLISH HELPERS ---
def _load_font(size):
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "DejaVuSans-Bold.ttf",
    ):
        try:
            return ImageFont.truetype(path, size=size)
        except Exception:
            pass
    return ImageFont.load_default()


def render_frame(pil_img, text, lut_name, grain_amt, cap_style):
    r_m, g_m, b_m, contrast = COLOR_LUTS.get(lut_name, (1.0, 1.0, 1.0, 1.0))
    arr = np.asarray(pil_img.convert("RGB"), dtype=np.float32).copy()
    arr[:, :, 0] *= r_m
    arr[:, :, 1] *= g_m
    arr[:, :, 2] *= b_m
    if grain_amt > 0:
        rng = np.random.default_rng(123)
        arr += rng.normal(0, grain_amt, (arr.shape[0], arr.shape[1], 1))
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    graded = ImageEnhance.Contrast(Image.fromarray(arr)).enhance(contrast)

    if cap_style == "None" or not text.strip():
        return np.asarray(graded)

    draw = ImageDraw.Draw(graded, "RGBA")
    w, h = graded.size
    if cap_style == "Cinematic Letterbox":
        bar = int(h * 0.08)
        draw.rectangle([(0, 0), (w, bar)], fill=(0, 0, 0, 255))
        draw.rectangle([(0, h - bar), (w, h)], fill=(0, 0, 0, 255))

    font = _load_font(max(20, int(w * 0.036)))
    max_w = w - int(w * 0.14)
    words, lines, cur = text.split(), [], ""
    for word in words:
        test = f"{cur} {word}".strip()
        if draw.textbbox((0, 0), test, font=font)[2] <= max_w:
            cur = test
        else:
            if cur:
                lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    lines = lines[:3]

    line_h = int(font.size * 1.35)
    box_h = line_h * len(lines) + 28
    box_b = h - int(h * 0.11)
    box_t = max(int(h * 0.58), box_b - box_h)
    box_l = int(w * 0.06)
    draw.rounded_rectangle([(box_l, box_t), (w - box_l, box_b)], radius=16, fill=(5, 8, 15, 205))

    y = box_t + 14
    for line in lines:
        tw = draw.textbbox((0, 0), line, font=font)[2]
        x = (w - tw) // 2
        draw.text((x + 2, y + 2), line, font=font, fill=(0, 0, 0, 255))
        draw.text((x, y), line, font=font, fill=(255, 250, 235, 255))
        y += line_h
    return np.asarray(graded)


def build_shot_clip(img_arr, wav_path, move="zoom_in", hold=0.6):
    audio = AudioFileClip(wav_path)
    dur = max(3.5, audio.duration + float(hold))
    base = ImageClip(img_arr).set_duration(dur)

    def transform(get_frame, t):
        frame = get_frame(t)
        fh, fw = frame.shape[:2]
        p = min(1.0, max(0.0, t / dur))
        if move == "zoom_in":
            s = 1.0 + 0.10 * p
            cw, ch = int(fw / s), int(fh / s)
            x1, y1 = (fw - cw) // 2, (fh - ch) // 2
        elif move == "zoom_out":
            s = 1.10 - 0.10 * p
            cw, ch = int(fw / s), int(fh / s)
            x1, y1 = (fw - cw) // 2, (fh - ch) // 2
        else:
            cw, ch = int(fw * 0.90), int(fh * 0.90)
            y1 = (fh - ch) // 2
            x1 = int((fw - cw) * (1.0 - p if move == "pan_left" else p))
        crop = frame[y1:y1 + ch, x1:x1 + cw]
        return np.asarray(Image.fromarray(crop).resize((fw, fh), Image.Resampling.BILINEAR))

    return base.fl(transform).set_audio(audio), audio


# --- STAGE 1: FULL STORY & MULTI-PASS SCRIPT AUDIT ---
story_prompt = st.text_area(
    "✍️ Enter your full movie or series story idea:",
    placeholder="Example: An aging lighthouse keeper named Thomas climbs the stairs every stormy night to keep a decades-old promise to his missing brother, until a coastal rescue volunteer named Clara spots a mysterious flare in the midnight fog...",
    height=110,
)

if st.button("📝 Stage 1: Write & Multi-Check Complete Series Script", type="primary", use_container_width=True):
    if not gemini_key.strip():
        st.error("Please enter your Google Gemini API Key in the sidebar.")
        st.stop()
    if not story_prompt.strip():
        st.warning("Please enter a story concept first.")
        st.stop()

    with st.spinner("🧠 Writing complete multi-episode script & running multi-pass emotion/voice/visual audit..."):
        try:
            client = genai.Client(api_key=gemini_key.strip())
            bp = generate_series_blueprint(
                client,
                story_prompt.strip(),
                VISUAL_STYLES[style_label],
                num_episodes,
                shots_per_ep,
            )
            st.session_state["series_bp"] = bp
            st.session_state.pop("last_video", None)
        except Exception as exc:
            st.error(f"Script Generation Error: {exc}")

# --- DISPLAY VERIFIED SERIES SCRIPT & STAGE 2 EPISODE RENDERER ---
if "series_bp" in st.session_state:
    bp = st.session_state["series_bp"]
    st.divider()
    st.subheader(f"🎬 {bp['movie_title']}")
    st.caption(f"**Logline:** {bp.get('logline', '')}")
    st.info(f"**Multi-Pass Script & Emotion Audit:** {bp.get('director_audit_report', '')}")

    with st.expander("🎭 Locked Character Bible & Master Location", expanded=True):
        for cname, cdesc in bp.get("characters", {}).items():
            st.markdown(f"- **{cname}:** {cdesc}")
        st.markdown(f"**Master Location Plate:** {bp.get('primary_location_plate', '')}")

    ep_list = bp.get("episodes", [])
    ep_tabs = st.tabs([f"Episode {e['episode_number']}: {e['episode_title']}" for e in ep_list])
    for tab, ep in zip(ep_tabs, ep_list):
        with tab:
            st.markdown(f"**Episode Summary:** {ep.get('episode_summary', '')}")
            st.markdown(f"**3-Second Hook:** *{ep.get('three_second_hook', '')}*")
            for sc in ep.get("scenes", []):
                st.markdown(
                    f"**Shot {sc['scene_number']}** (`{sc['shot_type']}` | `{sc['camera_move']}`) • "
                    f"**{sc['speaker_role']}** *{sc['vocal_cue']}*\n"
                    f"> \"{sc['dialogue']}\"\n"
                    f"*Check:* ✅ {sc['line_quality_check']} | *Micro-expression:* {sc['micro_expression']} | *Living BG:* {sc['living_background']}"
                )

    st.divider()
    st.subheader("🎥 Stage 2: Produce Full Episode Video")
    ep_options = {f"Episode {e['episode_number']}: {e['episode_title']}": e for e in ep_list}
    selected_ep_label = st.selectbox("Select Episode to Render into Video:", list(ep_options.keys()))

    if st.button("🚀 Produce Selected Episode Video (Visuals + Voices + Score)", type="primary", use_container_width=True):
        ep_data = ep_options[selected_ep_label]
        width, height = (720, 1280) if "9:16" in aspect_ratio else (1280, 720)
        style_desc = VISUAL_STYLES[style_label]
        char_bible = " ".join(f"{k}: {v}." for k, v in bp.get("characters", {}).items())

        try:
            with tempfile.TemporaryDirectory() as tmp:
                clips, audio_objs, timings = [], [], []
                master_vid = None
                cursor_t = 0.0

                try:
                    with st.status(f"🎬 Producing {selected_ep_label}...", expanded=True) as status:
                        if gen_plates:
                            st.write("🌍 **Generating Character & Master Environment Reference Plates...**")
                            p_cols = st.columns(2)
                            lead_name = next(iter(bp["characters"]))
                            with p_cols[0]:
                                c_prompt = f"Character reference sheet portrait. {bp['characters'][lead_name]}. {style_desc}"
