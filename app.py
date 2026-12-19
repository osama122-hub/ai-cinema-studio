import re
import streamlit as st
from google import genai
from config import GEMINI_API_KEY, HF_TOKEN, CF_ACCOUNT_ID, CF_API_TOKEN, VISUAL_STYLES, COLOR_LUTS
from phase1_script import generate_series_blueprint
from phase5_render import render_episode_video

st.set_page_config(page_title="AI Cinema Studio Pro", page_icon="🎬", layout="wide")
st.title("🎬 AI Cinema & Multi-Episode Movie Studio")
st.caption("Stage 1: Full Series Script & Multi-Pass Emotion Audit • Stage 2: Episode Selector & HD Video Production")

with st.sidebar:
    st.header("🎞️ Series & Visual Settings")
    num_episodes = st.slider("Number of Episodes", 1, 5, 2)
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

story_prompt = st.text_area(
    "✍️ Enter your full movie or series story idea:",
    placeholder="Example: An aging lighthouse keeper named Thomas climbs the stairs every stormy night to keep a decades-old promise to his missing brother...",
    height=110,
)

if st.button("📝 Stage 1: Write & Multi-Check Complete Series Script", type="primary", use_container_width=True):
    if not gemini_key.strip() or not story_prompt.strip():
        st.error("Please enter both your Gemini API Key and a story concept.")
        st.stop()
    with st.spinner("🧠 Writing complete multi-episode script & running multi-pass emotion audit..."):
        try:
            client = genai.Client(api_key=gemini_key.strip())
            st.session_state["series_bp"] = generate_series_blueprint(
                client, story_prompt.strip(), VISUAL_STYLES[style_label], num_episodes, shots_per_ep
            )
            st.session_state.pop("last_video", None)
        except Exception as exc:
            st.error(f"Script Error: {exc}")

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
    for tab, ep in zip(st.tabs([f"Episode {e['episode_number']}: {e['episode_title']}" for e in ep_list]), ep_list):
        with tab:
            st.markdown(f"**Summary:** {ep.get('episode_summary', '')} | **3-Sec Hook:** *{ep.get('three_second_hook', '')}*")
            for sc in ep.get("scenes", []):
                st.markdown(
                    f"**Shot {sc['scene_number']}** (`{sc['shot_type']}` | `{sc['camera_move']}`) • "
                    f"**{sc['speaker_role']}** *{sc['vocal_cue']}* → \"{sc['dialogue']}\"  \n"
                    f"✅ {sc['line_quality_check']} | *Micro-expression:* {sc['micro_expression']}"
                )

    st.divider()
    st.subheader("🎥 Stage 2: Produce Full Episode Video")
    ep_options = {f"Episode {e['episode_number']}: {e['episode_title']}": e for e in ep_list}
    selected_ep = st.selectbox("Select Episode to Render:", list(ep_options.keys()))

    if st.button("🚀 Produce Selected Episode Video", type="primary", use_container_width=True):
        ep_data = ep_options[selected_ep]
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
            with st.status(f"🎬 Producing {selected_ep}...", expanded=True) as status:
                mp4_bytes, dur, previews = render_episode_video(bp, ep_data, settings, keys, st.write)
                cols = st.columns(min(len(previews), 4))
                for i, (cap, p_img) in enumerate(previews):
                    with cols[i % len(cols)]:
                        st.image(p_img, caption=cap, use_container_width=True)
                st.session_state["last_video"] = {
                    "bytes": mp4_bytes,
                    "title": f"{bp['movie_title']}_Ep{ep_data['episode_number']}_{ep_data['episode_title']}",
                    "duration": dur,
                }
                status.update(label="✅ Episode Video Complete!", state="complete", expanded=False)
        except Exception as exc:
            st.error(f"Production Error: {exc}")

if "last_video" in st.session_state:
    vid = st.session_state["last_video"]
    st.divider()
    st.subheader(f"🍿 Screening Room: {vid['title']}")
    st.video(vid["bytes"])
    clean_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", vid["title"])
    st.download_button("⬇️ Download Episode MP4", vid["bytes"], f"{clean_name}.mp4", "video/mp4", type="primary", use_container_width=True)
    st.success(f"Rendered cleanly ({vid['duration']:.1f}s) with real AI visuals, multi-character voices, and dynamic score.")
