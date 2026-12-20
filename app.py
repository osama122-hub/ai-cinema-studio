import re
import streamlit as st
from google import genai
from config import (
    GEMINI_API_KEY, HF_TOKEN, CF_ACCOUNT_ID, CF_API_TOKEN, PIXABAY_API_KEY,
    VISUAL_STYLES, COLOR_LUTS, GENRE_MODES
)
from phase1_script import research_and_build_short_film
from phase5_render import render_episode_video, merge_movie_chapters

st.set_page_config(page_title="AI Cinema Factory", page_icon="🎬", layout="wide")
st.title("🎬 AI Cinema & Animation Factory")
st.caption("Hybrid Real HD Video Harvester + Lip-Synced AI Characters • Hollywood & Bollywood • 2D Brand Ads • Chapter Merger")

if "saved_chapters" not in st.session_state:
    st.session_state["saved_chapters"] = []

with st.sidebar:
    st.header("🎭 Production Engine & Genre")
    engine_mode = st.selectbox(
        "Visual Production Engine",
        [
            "Hybrid (Real HD Video + AI Characters)",
            "Real Natural Video Only (Pixabay Harvester)",
            "AI Animated Cartoons & Characters Only",
        ],
    )
    genre_label = st.selectbox("Production Format / Genre", list(GENRE_MODES.keys()))
    style_label = st.selectbox("AI Character / Art Style", list(VISUAL_STYLES.keys()))
    num_shots = st.slider("Chapter / Short Film Length (Shots)", 4, 12, 8)
    aspect_ratio = st.selectbox("Screen Format", ["9:16 TikTok / Reels / Shorts (720x1280)", "16:9 YouTube / Cinema (1280x720)"])

    st.divider()
    st.header("🎨 Color & Sound")
    lut_label = st.selectbox("Color Grade (LUT)", list(COLOR_LUTS.keys()))
    film_grain = st.slider("Film Grain", 0.0, 10.0, 2.0, 0.5)
    music_mood = st.selectbox("Score Mood", ["Hopeful Cinematic", "Melancholic Piano", "Suspense and Tension", "None"])
    foley_type = st.selectbox("Foley Ambience", ["City Wind", "Rain", "Fireplace", "None"])
    music_volume = st.slider("Score Volume", 0.0, 0.25, 0.06, 0.01)
    caption_style = st.selectbox("Captions", ["Clean Cinema Transparent", "Cinematic Letterbox", "None"])
    gen_plates = st.checkbox("Lock Character Reference Sheet", value=True)

    st.divider()
    with st.expander("🔑 API Keys", expanded=not bool(GEMINI_API_KEY)):
        gemini_key = st.text_input("Google Gemini API Key", value=GEMINI_API_KEY, type="password")
        pixabay_key = st.text_input("Pixabay API Key (Real HD Videos)", value=PIXABAY_API_KEY, type="password")
        cf_account = st.text_input("Cloudflare Account ID", value=CF_ACCOUNT_ID, type="password")
        cf_token = st.text_input("Cloudflare API Token", value=CF_API_TOKEN, type="password")
        hf_token = st.text_input("Hugging Face Token (Backup)", value=HF_TOKEN, type="password")

tab_create, tab_merge = st.tabs(["🎥 1. Create Film / Brand Ad / Chapter", f"🎞️ 2. Long Movie Merger ({len(st.session_state['saved_chapters'])} Chapters)"])

with tab_create:
    story_prompt = st.text_area(
        "✍️ Enter your idea (Hollywood/Bollywood movie chapter, Foodpanda-style 2D ad, 3D cartoon, or awareness video):",
        placeholder="Example: A moving awareness video about saving clean mountain water in northern Pakistan, showing flowing glacial rivers, rainstorms, and a local teacher inspiring students...",
        height=100,
    )

    if st.button("🎬 Research, Multi-Review & Produce Video", type="primary", use_container_width=True):
        if not gemini_key.strip() or not story_prompt.strip():
            st.error("Please enter your Gemini API Key and a story idea.")
            st.stop()

        settings = {
            "size": (720, 1280) if "9:16" in aspect_ratio else (1280, 720),
            "engine_mode": engine_mode,
            "style_desc": VISUAL_STYLES[style_label],
            "lut": lut_label,
            "grain": film_grain,
            "captions": caption_style,
            "gen_plates": gen_plates,
            "mood": music_mood,
            "foley": foley_type,
            "vol": music_volume,
        }
        keys = {"hf": hf_token, "cf_id": cf_account, "cf_tok": cf_token, "pixabay": pixabay_key}

        try:
            with st.status("🎥 Running Autonomous Research, Media Harvesting & Animation...", expanded=True) as status:
                client = genai.Client(api_key=gemini_key.strip())
                bp = research_and_build_short_film(
                    client, story_prompt.strip(), settings["style_desc"], GENRE_MODES[genre_label], num_shots, st.write
                )
                ep_data = bp["episodes"][0]
                mp4_bytes, dur, previews = render_episode_video(bp, ep_data, settings, keys, st.write)

                if previews:
                    cols = st.columns(min(len(previews), 4))
                    for i, (cap, p_img) in enumerate(previews):
                        with cols[i % len(cols)]:
                            st.image(p_img, caption=cap, use_container_width=True)

                st.session_state["film_result"] = {"bp": bp, "bytes": mp4_bytes, "duration": dur}
                status.update(label="✅ Production Complete!", state="complete", expanded=False)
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
            if st.button("➕ Add This Video to Long Movie Merger Queue", use_container_width=True):
                st.session_state["saved_chapters"].append({"title": bp["movie_title"], "bytes": res["bytes"], "duration": res["duration"]})
                st.success(f"Added '{bp['movie_title']}' to Merger Queue! Switch to Tab 2 to stitch chapters.")

        with s_col:
            st.markdown("### 📜 Multi-Reviewed Script & Acting Cues")
            for sc in ep.get("scenes", []):
                st.markdown(
                    f"**Shot {sc['scene_number']}** (`{sc['shot_type']}`) • **{sc['speaker_role']}** *{sc['vocal_cue']}*\n"
                    f"> \"{sc['dialogue']}\""
                )

with tab_merge:
    st.subheader("🎞️ Long-Form Movie & Series Chapter Merger")
    st.caption("Build 10-minute to 2-hour movies safely by generating chapters in Tab 1 and stitching them here in 2 seconds with zero RAM crashes.")
    chapters = st.session_state["saved_chapters"]
    if not chapters:
        st.info("No chapters in queue yet. Produce a chapter in Tab 1 and click '➕ Add This Video to Long Movie Merger Queue'.")
    else:
        total_dur = sum(c["duration"] for c in chapters)
        for idx, ch in enumerate(chapters, start=1):
            st.markdown(f"**Chapter {idx}:** {ch['title']} ({ch['duration']:.1f}s)")
        st.write(f"**Total Combined Movie Length:** {total_dur:.1f} seconds ({len(chapters)} chapters)")

        c1, c2 = st.columns(2)
        with c1:
            if st.button("🎬 Stitch All Chapters into One Long Movie MP4", type="primary", use_container_width=True):
                merged = merge_movie_chapters([c["bytes"] for c in chapters])
                st.session_state["merged_movie"] = merged
        with c2:
            if st.button("🗑️ Clear Chapter Queue", use_container_width=True):
                st.session_state["saved_chapters"] = []
                st.session_state.pop("merged_movie", None)
                st.rerun()

        if "merged_movie" in st.session_state:
            st.video(st.session_state["merged_movie"])
            st.download_button("⬇️ Download Full Stitched Movie (.MP4)", st.session_state["merged_movie"], "Full_Feature_Movie.mp4", "video/mp4", type="primary", use_container_width=True)
