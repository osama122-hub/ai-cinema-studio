import re
import streamlit as st
from PIL import Image
from config import VOICE_CAST, VISUAL_STYLES, COLOR_LUTS, GENRE_MODES
from phase1_script import research_and_build_short_film
from phase5_render import render_episode_video, merge_movie_chapters

st.set_page_config(page_title="AI Cinema Factory", page_icon="🎬", layout="wide")
st.title("🎬 AI Cinema & Natural Character Factory")
st.caption("Short Story -> 3-Pass Detailed Shooting Script -> Automated Videography with Your Natural Character Pictures • 100% Free & Online")

if "saved_chapters" not in st.session_state:
    st.session_state["saved_chapters"] = []

with st.sidebar:
    st.header("🎭 Cinema & Videography Settings")
    genre_label = st.selectbox("Story Genre / Format", list(GENRE_MODES.keys()))
    style_label = st.selectbox("Environment / Cinematography Style", list(VISUAL_STYLES.keys()))
    num_shots = st.slider("Number of Shots", 4, 12, 6)
    aspect_ratio = st.selectbox("Screen Format", ["9:16 TikTok / Reels / Shorts (720x1280)", "16:9 YouTube / Cinema (1280x720)"])

    st.divider()
    st.header("🎨 Color Grade & Sound")
    lut_label = st.selectbox("Color Grade (LUT)", list(COLOR_LUTS.keys()))
    film_grain = st.slider("Film Grain", 0.0, 8.0, 1.5, 0.5)
    music_mood = st.selectbox("Score Mood", ["Hopeful Cinematic", "Melancholic Piano", "Suspense and Tension", "None"])
    foley_type = st.selectbox("Foley Ambience", ["City Wind", "Rain", "Fireplace", "None"])
    music_volume = st.slider("Score Volume", 0.0, 0.25, 0.06, 0.01)
    caption_style = st.selectbox("Captions", ["Clean Cinema Transparent", "Cinematic Letterbox", "None"])

tab_create, tab_merge = st.tabs([
    "🎥 1. Short Story -> Script & Videography",
    f"🎞️ 2. Long Movie Merger ({len(st.session_state['saved_chapters'])} Chapters)",
])

with tab_create:
    # STEP 1: Natural Character Casting
    st.subheader("1️⃣ Cast Your Natural Characters (Upload Pictures)")
    num_chars = st.number_input("How many characters appear in this story?", min_value=1, max_value=5, value=2)

    character_assets = {}
    cols = st.columns(min(int(num_chars), 3))
    for i in range(int(num_chars)):
        with cols[i % len(cols)]:
            default_name = "Tariq" if i == 0 else ("Ayesha" if i == 1 else f"Character_{i+1}")
            c_name = st.text_input(f"Character {i+1} Name", value=default_name, key=f"cname_{i}")
            c_role = st.selectbox(f"Voice Cast ({c_name})", list(VOICE_CAST.keys()), index=i % len(VOICE_CAST), key=f"crole_{i}")
            c_file = st.file_uploader(f"Upload {c_name} Picture (PNG/JPG)", type=["png", "jpg", "jpeg"], key=f"cimg_{i}")
            if c_file and c_name.strip():
                pil_c = Image.open(c_file)
                st.image(pil_c, width=130)
                character_assets[c_name.strip()] = {"image": pil_c, "role": c_role}

    st.divider()

    # STEP 2: Short Story Input
    st.subheader("2️⃣ Enter Your Short Story Idea")
    story_prompt = st.text_area(
        "Write a short story or concept (the AI will expand it into a 4-Act script and film each shot with your characters):",
        placeholder="Example: In a quiet mountain town, Tariq prepares to leave his family tea shop for the city, until Ayesha reminds him why their small shop is the heart of the entire village.",
        height=110,
    )

    btn_col1, btn_col2 = st.columns(2)
    with btn_col1:
        build_script_only = st.button("📝 Stage 1: Build Detailed 4-Act Script First", use_container_width=True)
    with btn_col2:
        run_full_pipeline = st.button("🎬 Stage 1 + 2: Build Script & Film Full Video", type="primary", use_container_width=True)

    # Execute Stage 1 (Detailed 3-Pass Scripting)
    if build_script_only or run_full_pipeline:
        if not story_prompt.strip():
            st.error("Please enter a short story idea first.")
            st.stop()
        try:
            with st.status("✍️ Writing & Auditing 4-Act Shooting Script...", expanded=True) as s_status:
                bp = research_and_build_short_film(
                    story_prompt.strip(),
                    VISUAL_STYLES[style_label],
                    GENRE_MODES[genre_label],
                    num_shots,
                    uploaded_char_names=list(character_assets.keys()),
                    progress_cb=st.write,
                )
                st.session_state["draft_bp"] = bp
                s_status.update(label="✅ 4-Act Shooting Script Ready!", state="complete", expanded=False)
        except Exception as exc:
            st.error(f"Scriptwriting Error: {exc}")
            st.stop()

    # Display & Allow Editing of the Detailed Script Before/After Filming
    if "draft_bp" in st.session_state:
        bp = st.session_state["draft_bp"]
        ep = bp["episodes"][0]

        st.divider()
        st.subheader(f"📜 Shooting Script: {bp.get('movie_title', 'Untitled Story')}")
        st.caption(f"**Logline:** {bp.get('logline', '')} | **3-Sec Hook:** *{ep.get('three_second_hook', '')}*")
        st.info(f"**Director's Videography Plan:** {bp.get('director_audit_report', '')}")

        with st.expander("🎬 Review & Fine-Tune Shot-by-Shot Script & Camera Angles", expanded=not run_full_pipeline):
            for sc in ep.get("scenes", []):
                c1, c2, c3 = st.columns([1.2, 2.5, 1.3])
                with c1:
                    st.markdown(f"**Shot {sc['scene_number']}** (`{sc.get('act_label', '')}`)")
                    sc["character_name"] = st.text_input("Speaker", value=sc.get("character_name", "Narrator"), key=f"spk_{sc['scene_number']}")
                with c2:
                    sc["dialogue"] = st.text_input("Dialogue", value=sc["dialogue"], key=f"dlg_{sc['scene_number']}")
                    st.caption(f"🎥 *{sc.get('shot_type', 'Medium Shot')}* • {sc.get('location_time', '')} — {sc.get('visual_prompt', '')[:90]}...")
                with c3:
                    moves = ["zoom_in", "zoom_out", "pan_left", "pan_right"]
                    cur_m = sc.get("camera_move", "zoom_in")
                    sc["camera_move"] = st.selectbox("Camera Move", moves, index=moves.index(cur_m) if cur_m in moves else 0, key=f"mov_{sc['scene_number']}")

        film_now = st.button("🎥 Stage 2: Film Videography from This Script", type="primary", use_container_width=True)

        if run_full_pipeline or film_now:
            if not character_assets:
                st.error("Please upload at least one natural character picture in Step 1 before filming.")
                st.stop()

            settings = {
                "size": (720, 1280) if "9:16" in aspect_ratio else (1280, 720),
                "style_desc": VISUAL_STYLES[style_label],
                "lut": lut_label,
                "grain": film_grain,
                "captions": caption_style,
                "mood": music_mood,
                "foley": foley_type,
                "vol": music_volume,
            }
            try:
                with st.status("🎬 Filming Shots, Lip-Syncing Characters & Mastering Audio...", expanded=True) as v_status:
                    mp4_bytes, dur, previews = render_episode_video(bp, ep, character_assets, settings, st.write)
                    st.session_state["film_result"] = {
                        "bp": bp,
                        "bytes": mp4_bytes,
                        "duration": dur,
                        "previews": previews,
                    }
                    v_status.update(label="✅ Videography Complete!", state="complete", expanded=False)
            except Exception as exc:
                st.error(f"Videography Error: {exc}")

    # Render Final Video Player & Storyboard Frames
    if "film_result" in st.session_state:
        res = st.session_state["film_result"]
        st.divider()
        st.subheader("🍿 Master Video Output")

        if res.get("previews"):
            p_cols = st.columns(min(len(res["previews"]), 4))
            for i, (cap, p_img) in enumerate(res["previews"][:4]):
                with p_cols[i]:
                    st.image(p_img, caption=cap, use_container_width=True)

        st.video(res["bytes"])
        clean_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", res["bp"].get("movie_title", "Short_Film"))
        c_dl, c_add = st.columns(2)
        with c_dl:
            st.download_button("⬇️ Download Master MP4", res["bytes"], f"{clean_name}.mp4", "video/mp4", type="primary", use_container_width=True)
        with c_add:
            if st.button("➕ Add Chapter to Long Movie Merger", use_container_width=True):
                st.session_state["saved_chapters"].append({
                    "title": res["bp"].get("movie_title", f"Chapter {len(st.session_state['saved_chapters'])+1}"),
                    "bytes": res["bytes"],
                    "duration": res["duration"],
                })
                st.success("Added to Long Movie Merger! Open Tab 2 to stitch chapters.")

with tab_merge:
    st.subheader("🎞️ Multi-Chapter Movie Merger")
    chapters = st.session_state["saved_chapters"]
    if not chapters:
        st.info("No chapters added yet. Create a chapter in Tab 1 and click '➕ Add Chapter to Long Movie Merger'.")
    else:
        for idx, ch in enumerate(chapters, start=1):
            st.markdown(f"**Chapter {idx}:** {ch['title']} ({ch['duration']:.1f}s)")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("🎬 Stitch All Chapters into Full Movie", type="primary", use_container_width=True):
                st.session_state["merged_movie"] = merge_movie_chapters([c["bytes"] for c in chapters])
        with c2:
            if st.button("🗑️ Clear Queue", use_container_width=True):
                st.session_state["saved_chapters"] = []
                st.session_state.pop("merged_movie", None)
                st.rerun()

        if "merged_movie" in st.session_state:
            st.video(st.session_state["merged_movie"])
