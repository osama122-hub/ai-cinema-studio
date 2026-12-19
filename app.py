import re
import streamlit as st
from google import genai
from config import GEMINI_API_KEY, HF_TOKEN, CF_ACCOUNT_ID, CF_API_TOKEN, VISUAL_STYLES, COLOR_LUTS
from phase1_script import research_and_build_short_film
from phase5_render import render_episode_video

st.set_page_config(page_title="AI Short Film Studio", page_icon="🎬", layout="wide")
st.title("🎬 AI Short Film & Story Studio")
st.caption("Paste any short idea → Autonomous Story Research → 3-Pass Script & Emotion Review → Complete HD Short Film")

with st.sidebar:
    st.header("🎞️ Film Direction")
    num_shots = st.slider("Short Film Length (Shots)", 4, 10, 6)
    style_label = st.selectbox("Visual Style", list(VISUAL_STYLES.keys()))
    lut_label = st.selectbox("Color Grade (LUT)", list(COLOR_LUTS.keys()))
    film_grain = st.slider("35mm Film Grain", 0.0, 10.0, 2.5, 0.5)
    aspect_ratio = st.selectbox("Format", ["9:16 TikTok / Reels / Shorts (720x1280)", "16:9 YouTube Cinema (1280x720)"])
    gen_plates = st.checkbox("Generate Character & Location Plates", value=True)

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

story_prompt = st.text_area(
    "✍️ Paste a short story prompt (even 1 sentence — the portal researches, multi-reviews & films the complete story):",
    placeholder="Example: An old street musician plays his violin every night outside a hospital window for a sick child...",
    height=100,
)

if st.button("🎬 Research, Multi-Review & Produce Complete Short Film", type="primary", use_container_width=True):
    if not gemini_key.strip() or not story_prompt.strip():
        st.error("Please enter your Gemini API Key and a short prompt.")
        st.stop()

    settings = {
        "size": (720, 1280) if "9:16" in aspect_ratio else (1280, 720),
        "style_desc": VISUAL_STYLES[style_label],
        "lut": lut_label,
        "grain": film_grain,
        "captions": caption_style,
        "gen_plates": gen_plates,
        "mood": music_mood,
        "foley": foley_type,
        "vol": music_volume,
    }
    keys = {"hf": hf_token, "cf_id": cf_account, "cf_tok": cf_token}

    try:
        with st.status("🎥 Running Autonomous Research, 3-Pass Script Review & Film Production...", expanded=True) as status:
            client = genai.Client(api_key=gemini_key.strip())
            bp = research_and_build_short_film(client, story_prompt.strip(), settings["style_desc"], num_shots, st.write)
            ep_data = bp["episodes"][0]

            mp4_bytes, dur, previews = render_episode_video(bp, ep_data, settings, keys, st.write)
            cols = st.columns(min(len(previews), 4))
            for i, (cap, p_img) in enumerate(previews):
                with cols[i % len(cols)]:
                    st.image(p_img, caption=cap, use_container_width=True)

            st.session_state["film_result"] = {
                "bp": bp,
                "bytes": mp4_bytes,
                "duration": dur,
            }
            status.update(label="✅ Complete Short Film Ready!", state="complete", expanded=False)
    except Exception as exc:
        st.error(f"Production Error: {exc}")

if "film_result" in st.session_state:
    res = st.session_state["film_result"]
    bp = res["bp"]
    ep = bp["episodes"][0]

    st.divider()
    st.subheader(f"🍿 {bp['movie_title']}")
    st.caption(f"**Logline:** {bp.get('logline', '')} | **3-Sec Hook:** *{ep.get('three_second_hook', '')}*")
    st.info(f"**Multi-Pass Script & Emotion Audit:** {bp.get('director_audit_report', '')}")

    v_col, s_col = st.columns([1, 1])
    with v_col:
        st.video(res["bytes"])
        clean_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", bp["movie_title"])
        st.download_button("⬇️ Download Complete Short Film (.MP4)", res["bytes"], f"{clean_name}.mp4", "video/mp4", type="primary", use_container_width=True)
        st.success(f"Short film complete ({res['duration']:.1f}s) • Researched, 3x script-reviewed & mastered.")

    with s_col:
        st.markdown("### 📜 Multi-Reviewed Production Script")
        for sc in ep.get("scenes", []):
            st.markdown(
                f"**Shot {sc['scene_number']}** (`{sc['shot_type']}` | `{sc['camera_move']}`) • "
                f"**{sc['speaker_role']}** *{sc['vocal_cue']}*\n"
                f"> \"{sc['dialogue']}\"\n"
                f"✅ *{sc['line_quality_check']}*"
            )
