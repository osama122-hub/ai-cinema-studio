import re
import streamlit as st
from google import genai
from config import (
    GEMINI_API_KEY, HF_TOKEN, CF_ACCOUNT_ID, CF_API_TOKEN,
    VISUAL_STYLES, COLOR_LUTS, GENRE_MODES
)
from phase1_script import research_and_build_short_film
from phase5_render import render_episode_video

st.set_page_config(page_title="AI Cinema & Animation Studio", page_icon="🎬", layout="wide")
st.title("🎬 AI Cinema, Comedy & Animation Studio")
st.caption("One-Prompt Story Research • 3-Pass Script & Humor/Emotion Audit • Real Character Animation & Multi-Voice Acting")

with st.sidebar:
    st.header("🎭 Genre & Animation Style")
    genre_label = st.selectbox("Story Genre / Format", list(GENRE_MODES.keys()))
    style_label = st.selectbox("Visual / Animation Style", list(VISUAL_STYLES.keys()))
    real_video = st.checkbox("Animate Characters into Moving Video Clips (Wan2.1 GPU)", value=True)
    colab_url = st.text_input("Free Colab GPU Video URL (loca.lt)", placeholder="https://loca.lt")
    num_shots = st.slider("Film Length (Shots)", 4, 12, 8)
    aspect_ratio = st.selectbox("Screen Format", ["9:16 TikTok / Reels / Shorts (720x1280)", "16:9 YouTube Cinema (1280x720)"])

    st.divider()
    st.header("🎨 Color & Sound")
    lut_label = st.selectbox("Color Grade (LUT)", list(COLOR_LUTS.keys()))
    film_grain = st.slider("Film Grain", 0.0, 10.0, 2.0, 0.5)
    music_mood = st.selectbox("Score Mood", ["Hopeful Cinematic", "Melancholic Piano", "Suspense and Tension", "None"])
    foley_type = st.selectbox("Foley Ambience", ["City Wind", "Rain", "Fireplace", "None"])
    music_volume = st.slider("Score Volume", 0.0, 0.25, 0.06, 0.01)
    caption_style = st.selectbox("Captions", ["TikTok Bold Safe-Zone", "Cinematic Letterbox", "None"])
    gen_plates = st.checkbox("Lock Character Reference Sheet", value=True)

    st.divider()
    with st.expander("🔑 API Keys", expanded=not bool(GEMINI_API_KEY)):
        gemini_key = st.text_input("Google Gemini API Key", value=GEMINI_API_KEY, type="password")
        cf_account = st.text_input("Cloudflare Account ID", value=CF_ACCOUNT_ID, type="password")
        cf_token = st.text_input("Cloudflare API Token", value=CF_API_TOKEN, type="password")
        hf_token = st.text_input("Hugging Face Token (Video & Backup)", value=HF_TOKEN, type="password")

story_prompt = st.text_area(
    "✍️ Enter a brief idea (Comedy skit, Foodpanda-style 2D animated story, cartoon, or short movie):",
    placeholder="Example: A hungry office worker orders biryani during a chaotic rainy rush hour, and a heroic delivery rider crosses a flooded street to save his lunch break...",
    height=100,
)

if st.button("🎬 Create Complete Animated Film / Story", type="primary", use_container_width=True):
    if not gemini_key.strip() or not story_prompt.strip():
        st.error("Please enter your Gemini API Key and a brief story idea.")
        st.stop()

    settings = {
        "size": (720, 1280) if "9:16" in aspect_ratio else (1280, 720),
        "style_desc": VISUAL_STYLES[style_label],
        "lut": lut_label,
        "grain": film_grain,
        "captions": caption_style,
        "gen_plates": gen_plates,
        "real_video": real_video,
        "mood": music_mood,
        "foley": foley_type,
        "vol": music_volume,
    }
    keys = {"hf": hf_token, "cf_id": cf_account, "cf_tok": cf_token}

    try:
        with st.status("🎥 Directing, Animating & Mastering Your Film...", expanded=True) as status:
            client = genai.Client(api_key=gemini_key.strip())
            bp = research_and_build_short_film(
                client, story_prompt.strip(), settings["style_desc"], GENRE_MODES[genre_label], num_shots, st.write
            )
            ep_data = bp["episodes"][0]
            mp4_bytes, dur, previews = render_episode_video(bp, ep_data, settings, keys, st.write)

            cols = st.columns(min(len(previews), 4))
            for i, (cap, p_img) in enumerate(previews):
                with cols[i % len(cols)]:
                    st.image(p_img, caption=cap, use_container_width=True)

            st.session_state["film_result"] = {"bp": bp, "bytes": mp4_bytes, "duration": dur}
            status.update(label="✅ Complete Film Ready!", state="complete", expanded=False)
    except Exception as exc:
        st.error(f"Production Error: {exc}")

if "film_result" in st.session_state:
    res = st.session_state["film_result"]
    bp = res["bp"]
    ep = bp["episodes"][0]

    st.divider()
    st.subheader(f"🍿 {bp['movie_title']}")
    st.caption(f"**Logline:** {bp.get('logline', '')} | **3-Sec Hook:** *{ep.get('three_second_hook', '')}*")
    st.info(f"**Director's Multi-Pass Review:** {bp.get('director_audit_report', '')}")

    v_col, s_col = st.columns([1, 1])
    with v_col:
        st.video(res["bytes"])
        clean_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", bp["movie_title"])
        st.download_button("⬇️ Download Master MP4", res["bytes"], f"{clean_name}.mp4", "video/mp4", type="primary", use_container_width=True)
        st.success(f"Master complete ({res['duration']:.1f}s) • Genre: {genre_label} • Style: {style_label}")

    with s_col:
        st.markdown("### 📜 Multi-Reviewed Script & Acting Cues")
        for sc in ep.get("scenes", []):
            st.markdown(
                f"**Shot {sc['scene_number']}** (`{sc['shot_type']}`) • **{sc['speaker_role']}** *{sc['vocal_cue']}*\n"
                f"> \"{sc['dialogue']}\""
            )
