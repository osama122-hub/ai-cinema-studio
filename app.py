from io import BytesIO
import os
import re
import tempfile
import zipfile
import streamlit as st
from PIL import Image
from config import VOICE_CAST, VISUAL_STYLES, COLOR_LUTS, GENRE_MODES
from phase1_script import build_timed_detailed_story
from phase4_audio import synthesize_character_voice
from media_engine import (
    extract_character_cutout,
    build_scene_layers,
    compose_preview_frame,
    render_timeline_to_mp4,
)

st.set_page_config(page_title="4-Stage AI Cinema Engine", page_icon="🎬", layout="wide")
st.title("🎬 4-Stage AI Cinema Studio (Self-Hosted Media Engine)")
st.caption("1. Duration-Paced Story & Events -> 2. 2.5D Scene Composer & Save -> 3. Voice Studio -> 4. Direct FFmpeg Render")

with st.sidebar:
    st.header("⚙️ Global Studio Settings")
    aspect_ratio = st.selectbox("Screen Format", ["9:16 TikTok / Reels / Shorts (720x1280)", "16:9 YouTube / Cinema (1280x720)"])
    style_label = st.selectbox("Visual Style", list(VISUAL_STYLES.keys()))
    genre_label = st.selectbox("Story Genre", list(GENRE_MODES.keys()))
    lut_label = st.selectbox("Color Grade (LUT)", list(COLOR_LUTS.keys()))
    film_grain = st.slider("Film Grain", 0.0, 6.0, 1.0, 0.5)
    music_mood = st.selectbox("Score Mood", ["Hopeful Cinematic", "Melancholic Piano", "Suspense and Tension", "None"])
    foley_type = st.selectbox("Foley Ambience", ["City Wind", "Rain", "None"])
    music_volume = st.slider("Score Volume", 0.0, 0.25, 0.06, 0.01)
    caption_style = st.selectbox("Captions", ["Clean Cinema Transparent", "Cinematic Letterbox", "None"])

size = (720, 1280) if "9:16" in aspect_ratio else (1280, 720)

# ==============================================================================
# STAGE 1: DURATION & DETAILED STORY / SCRIPT BUILDER
# ==============================================================================
st.header("1️⃣ Stage 1: Target Duration & Detailed Story Expansion")
c1, c2 = st.columns([1.2, 2.8])
with c1:
    target_minutes = st.select_slider(
        "Select Target Video Duration (Minutes)",
        options=[0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0],
        value=1.0,
        format_func=lambda m: f"{m} min (~{int(round(m * 12))} shots)",
    )
    char_names_input = st.text_input("Character Names (comma-separated)", value="Tariq, Ayesha")
with c2:
    short_story = st.text_area(
        "Enter Your Short Story Idea:",
        placeholder="Example: Tariq and Ayesha run a struggling tech startup in Islamabad. On a rainy night, investors pull out, forcing them to choose between selling out or risking everything on a live demo.",
        height=115,
    )

if st.button("📝 Generate Detailed Duration-Paced Story & Script", type="primary", use_container_width=True):
    if not short_story.strip():
        st.error("Please enter a short story idea first.")
    else:
        names = [n.strip() for n in char_names_input.split(",") if n.strip()]
        with st.status("Building detailed multi-event screenplay...", expanded=True) as st1:
            bp = build_timed_detailed_story(
                short_story.strip(),
                VISUAL_STYLES[style_label],
                GENRE_MODES[genre_label],
                target_minutes,
                names,
                progress_cb=st.write,
            )
            st.session_state["bp"] = bp
            st.session_state["saved_layers"] = {}
            st.session_state["saved_previews"] = {}
            st.session_state["saved_audio"] = {}
            st.session_state.pop("final_video", None)
            st1.update(label=f"✅ Generated {len(bp['episodes'][0]['scenes'])}-Shot Script (~{target_minutes} min)!", state="complete", expanded=False)

if "bp" in st.session_state:
    bp = st.session_state["bp"]
    scenes = bp["episodes"][0]["scenes"]
    st.success(f"**{bp.get('movie_title', 'Expanded Story')}** — {bp.get('story_summary', '')}")

    with st.expander("📜 View & Edit Expanded Shot-by-Shot Script", expanded=False):
        for sc in scenes:
            col_a, col_b, col_c = st.columns([1.2, 2.6, 1.2])
            with col_a:
                st.markdown(f"**Shot {sc['scene_number']}** (`{sc.get('act_label', '')}`)")
                sc["character_name"] = st.text_input("Speaker", value=sc["character_name"], key=f"s_spk_{sc['scene_number']}")
            with col_b:
                sc["dialogue"] = st.text_input("Spoken Line", value=sc["dialogue"], key=f"s_dlg_{sc['scene_number']}")
                sc["visual_prompt"] = st.text_input("Scene Background", value=sc["visual_prompt"], key=f"s_vis_{sc['scene_number']}")
            with col_c:
                shot_opts = ["Wide Establishing", "Medium Shot", "Two-Shot", "Close-Up"]
                cur_s = sc.get("shot_type", "Medium Shot")
                sc["shot_type"] = st.selectbox("Framing", shot_opts, index=shot_opts.index(cur_s) if cur_s in shot_opts else 1, key=f"s_frm_{sc['scene_number']}")

    # ==========================================================================
    # STAGE 2: IN-PORTAL SCENE IMAGE CREATION & SAVING
    # ==========================================================================
    st.divider()
    st.header("2️⃣ Stage 2: Cast Characters & Create / Save 2.5D Scene Images")
    cast_names = [n.strip() for n in char_names_input.split(",") if n.strip()] or ["Tariq", "Ayesha"]

    char_uploads = {}
    u_cols = st.columns(min(len(cast_names), 4))
    for idx, cname in enumerate(cast_names):
        with u_cols[idx % len(u_cols)]:
            up = st.file_uploader(f"Upload {cname} Photo", type=["png", "jpg", "jpeg"], key=f"up_char_{cname}")
            if up:
                img = Image.open(up)
                st.image(img, width=110)
                char_uploads[cname] = img

    with st.expander("🖼️ Optional: Upload Custom Background Plate (Used Instead of Built-in 2.5D Scenery)"):
        custom_bg_up = st.file_uploader("Upload Background Image (PNG/JPG)", type=["png", "jpg", "jpeg"], key="custom_bg_all")
        custom_bg_pil = Image.open(custom_bg_up) if custom_bg_up else None

    if st.button("🎨 Create & Save All Scene Images Inside Portal", type="primary", use_container_width=True):
        if not char_uploads:
            st.error("Please upload at least one character photo above before generating scene images.")
        else:
            with st.status("Composing and saving 2.5D scene layers for every shot...", expanded=True) as st2:
                cutouts = {k: extract_character_cutout(v) for k, v in char_uploads.items()}
                saved_layers = {}
                saved_previews = {}
                for sc in scenes:
                    sn = sc["scene_number"]
                    spk = sc["character_name"]
                    st.write(f"🖼️ Composing & saving **Shot {sn}/{len(scenes)}** ({spk} — {sc['shot_type']})...")

                    lead_cut = cutouts.get(spk)
                    if lead_cut is None and spk.lower() != "narrator":
                        lead_cut = next(iter(cutouts.values()))
                    co_cut = next((v for k, v in cutouts.items() if k != spk), None)

                    bg_pil, fg_pil = build_scene_layers(
                        sc["visual_prompt"],
                        lead_cut,
                        co_cut,
                        size[0],
                        size[1],
                        shot_type=sc["shot_type"],
                        custom_bg_pil=custom_bg_pil,
                        seed=500 + sn,
                    )
                    saved_layers[sn] = (bg_pil, fg_pil)
                    saved_previews[sn] = compose_preview_frame(bg_pil, fg_pil)

                st.session_state["saved_layers"] = saved_layers
                st.session_state["saved_previews"] = saved_previews
                st2.update(label=f"✅ All {len(saved_previews)} Scene Images Created & Saved!", state="complete", expanded=False)

    if st.session_state.get("saved_previews"):
        saved_previews = st.session_state["saved_previews"]
        st.subheader(f"🖼️ Saved Storyboard Gallery ({len(saved_previews)} Images Ready)")

        zip_buf = BytesIO()
        with zipfile.ZipFile(zip_buf, "w") as zf:
            for sn, im in saved_previews.items():
                img_b = BytesIO()
                im.save(img_b, format="PNG")
                zf.writestr(f"shot_{sn:02d}.png", img_b.getvalue())
        st.download_button("⬇️ Download All Saved Scene Images (.ZIP)", zip_buf.getvalue(), "saved_scene_images.zip", "application/zip")

        g_cols = st.columns(4)
        for idx, sc in enumerate(scenes):
            sn = sc["scene_number"]
            if sn in saved_previews:
                with g_cols[idx % 4]:
                    st.image(saved_previews[sn], caption=f"Shot {sn}: {sc['character_name']} ({sc['shot_type']})", use_container_width=True)

    # ==========================================================================
    # STAGE 3: VOICE CREATION & AUDIO PREVIEW
    # ==========================================================================
    if len(st.session_state.get("saved_layers", {})) == len(scenes):
        st.divider()
        st.header("3️⃣ Stage 3: Character Voice Creation")

        v_cols = st.columns(min(len(cast_names) + 1, 4))
        voice_map = {}
        for idx, cname in enumerate(cast_names):
            with v_cols[idx % len(v_cols)]:
                default_v = "Young Man / Hero" if idx == 0 else "Young Woman / Emotional"
                voice_map[cname] = st.selectbox(f"Voice for {cname}", list(VOICE_CAST.keys()), index=list(VOICE_CAST.keys()).index(default_v), key=f"vmap_{cname}")
        with v_cols[len(cast_names) % len(v_cols)]:
            voice_map["Narrator"] = st.selectbox("Voice for Narrator", list(VOICE_CAST.keys()), index=0, key="vmap_narr")

        if st.button("🎙️ Generate All Character Voice Tracks", type="primary", use_container_width=True):
            with st.status("Synthesizing voices for all shots...", expanded=True) as st3:
                saved_aud = {}
                with tempfile.TemporaryDirectory() as tmp:
                    for sc in scenes:
                        sn = sc["scene_number"]
                        spk = sc["character_name"]
                        role = voice_map.get(spk, voice_map["Narrator"])
                        st.write(f"🔊 Synthesizing **Shot {sn}/{len(scenes)}** ({spk} -> {role})...")
                        wav_path = os.path.join(tmp, f"s_{sn}.wav")
                        synthesize_character_voice(sc["dialogue"], role, "neutral", wav_path)
                        with open(wav_path, "rb") as af:
                            saved_aud[sn] = af.read()
                st.session_state["saved_audio"] = saved_aud
                st3.update(label=f"✅ All {len(saved_aud)} Voice Tracks Ready!", state="complete", expanded=False)

        if st.session_state.get("saved_audio"):
            with st.expander("🎧 Preview Generated Voice Tracks", expanded=False):
                for sc in scenes:
                    sn = sc["scene_number"]
                    if sn in st.session_state["saved_audio"]:
                        st.markdown(f"**Shot {sn} ({sc['character_name']}):** *{sc['dialogue']}*")
                        st.audio(st.session_state["saved_audio"][sn], format="audio/wav")

    # ==========================================================================
    # STAGE 4: DIRECT FFMPEG VIDEO PRODUCTION
    # ==========================================================================
    if len(st.session_state.get("saved_audio", {})) == len(scenes):
        st.divider()
        st.header("4️⃣ Stage 4: Complete Video Production (Direct FFmpeg Engine)")

        if st.button("🎬 Produce Complete Final Movie (.MP4)", type="primary", use_container_width=True):
            settings = {
                "size": size,
                "lut": lut_label,
                "grain": film_grain,
                "captions": caption_style,
                "mood": music_mood,
                "foley": foley_type,
                "vol": music_volume,
            }
            with st.status("Piping 2.5D parallax frames & audio directly into FFmpeg...", expanded=True) as st4:
                mp4_bytes, total_dur = render_timeline_to_mp4(
                    scenes,
                    st.session_state["saved_layers"],
                    st.session_state["saved_audio"],
                    settings,
                    st.write,
                )
                st.session_state["final_video"] = {"bytes": mp4_bytes, "duration": total_dur}
                st4.update(label=f"✅ Final Movie Produced ({total_dur:.1f}s)!", state="complete", expanded=False)

        if "final_video" in st.session_state:
            fv = st.session_state["final_video"]
            st.success(f"🎉 Complete Movie Ready! Total Runtime: **{fv['duration']:.1f} seconds**")
            st.video(fv["bytes"])
            clean_title = re.sub(r"[^a-zA-Z0-9_-]+", "_", bp.get("movie_title", "Complete_Story"))
            st.download_button("⬇️ Download Complete Movie (.MP4)", fv["bytes"], f"{clean_title}.mp4", "video/mp4", type="primary", use_container_width=True)
