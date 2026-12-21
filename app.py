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
    CHARACTER_PRESETS,
    extract_character_cutout,
    paint_2d_background,
    render_2d_shot_frame,
    render_timeline_to_mp4,
)

st.set_page_config(page_title="2D AI Animation Factory", page_icon="🎨", layout="wide")
st.title("🎨 2D Animated Story & Character Factory")
st.caption("1. Duration-Paced Story & Events -> 2. 2D Character & Scene Studio -> 3. Voice Studio -> 4. Animated MP4 Render")

with st.sidebar:
    st.header("⚙️ Animation & Studio Settings")
    aspect_ratio = st.selectbox("Screen Format", ["9:16 TikTok / Reels / Shorts (720x1280)", "16:9 YouTube / Cinema (1280x720)"])
    style_label = st.selectbox("Story Visual Tone", list(VISUAL_STYLES.keys()))
    genre_label = st.selectbox("Story Genre", list(GENRE_MODES.keys()))
    lut_label = st.selectbox("Color Grade (LUT)", list(COLOR_LUTS.keys()))
    film_grain = st.slider("Film Grain", 0.0, 5.0, 0.5, 0.5)
    music_mood = st.selectbox("Score Mood", ["Hopeful Cinematic", "Melancholic Piano", "Suspense and Tension", "None"])
    foley_type = st.selectbox("Foley Ambience", ["City Wind", "Rain", "None"])
    music_volume = st.slider("Score Volume", 0.0, 0.25, 0.06, 0.01)
    caption_style = st.selectbox("Captions", ["Clean Cinema Transparent", "Cinematic Letterbox", "None"])

size = (720, 1280) if "9:16" in aspect_ratio else (1280, 720)

st.header("1️⃣ Stage 1: Target Duration & Detailed Animated Story")
c1, c2 = st.columns([1.2, 2.8])
with c1:
    target_minutes = st.select_slider(
        "Select Target Video Duration",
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

if st.button("📝 Generate Detailed 2D Animated Story & Script", type="primary", use_container_width=True):
    if not short_story.strip():
        st.error("Please enter a short story idea first.")
    else:
        names = [n.strip() for n in char_names_input.split(",") if n.strip()]
        with st.status("Building detailed multi-event animated script...", expanded=True) as st1:
            bp = build_timed_detailed_story(
                short_story.strip(),
                VISUAL_STYLES[style_label],
                GENRE_MODES[genre_label],
                target_minutes,
                names,
                progress_cb=st.write,
            )
            st.session_state["bp"] = bp
            st.session_state["saved_scene_data"] = {}
            st.session_state["saved_previews"] = {}
            st.session_state["saved_audio"] = {}
            st.session_state.pop("final_video", None)
            st1.update(label=f"✅ Generated {len(bp['episodes'][0]['scenes'])}-Shot Animated Script (~{target_minutes} min)!", state="complete", expanded=False)

if "bp" in st.session_state:
    bp = st.session_state["bp"]
    scenes = bp["episodes"][0]["scenes"]
    st.success(f"**{bp.get('movie_title', 'Animated Story')}** — {bp.get('story_summary', '')}")

    with st.expander("📜 View & Edit Shot-by-Shot Script", expanded=False):
        for sc in scenes:
            col_a, col_b, col_c = st.columns([1.2, 2.6, 1.2])
            with col_a:
                st.markdown(f"**Shot {sc['scene_number']}** (`{sc.get('act_label', '')}`)")
                sc["character_name"] = st.text_input("Speaker", value=sc["character_name"], key=f"s_spk_{sc['scene_number']}")
            with col_b:
                sc["dialogue"] = st.text_input("Dialogue", value=sc["dialogue"], key=f"s_dlg_{sc['scene_number']}")
                sc["visual_prompt"] = st.text_input("Scene Setting", value=sc["visual_prompt"], key=f"s_vis_{sc['scene_number']}")
            with col_c:
                shot_opts = ["Wide Establishing", "Medium Shot", "Two-Shot", "Close-Up"]
                cur_s = sc.get("shot_type", "Medium Shot")
                sc["shot_type"] = st.selectbox("Framing", shot_opts, index=shot_opts.index(cur_s) if cur_s in shot_opts else 1, key=f"s_frm_{sc['scene_number']}")

    st.divider()
    st.header("2️⃣ Stage 2: Choose 2D Character Looks & Create Scene Art")
    cast_names = [n.strip() for n in char_names_input.split(",") if n.strip()] or ["Tariq", "Ayesha"]
    preset_keys = list(CHARACTER_PRESETS.keys())

    char_configs = {}
    u_cols = st.columns(min(len(cast_names), 4))
    for idx, cname in enumerate(cast_names):
        with u_cols[idx % len(u_cols)]:
            default_idx = 0 if idx == 0 else (1 if idx == 1 else idx % len(preset_keys))
            chosen_preset = st.selectbox(f"{cname} 2D Look", preset_keys, index=default_idx, key=f"preset_{cname}")
            custom_up = st.file_uploader(f"Or Upload Custom 2D Avatar ({cname})", type=["png", "jpg", "jpeg"], key=f"up_2d_{cname}")
            custom_rgba = extract_character_cutout(Image.open(custom_up)) if custom_up else None
            char_configs[cname] = {"preset": chosen_preset, "custom_rgba": custom_rgba}

    if st.button("🎨 Create & Save All 2D Animated Scenes", type="primary", use_container_width=True):
        with st.status("Painting 2D backgrounds & staging animated characters...", expanded=True) as st2:
            saved_data = {}
            saved_previews = {}
            lead_default = cast_names[0]
            co_default = cast_names[1] if len(cast_names) > 1 else None

            for sc in scenes:
                sn = sc["scene_number"]
                spk = sc["character_name"].strip()
                is_narrator = (spk.lower() == "narrator")
                st.write(f"🎨 Creating **2D Shot {sn}/{len(scenes)}** ({spk} — {sc['shot_type']})...")

                bg_pil = paint_2d_background(sc["visual_prompt"], size[0], size[1], seed=300 + sn)
                lead_name = spk if spk in char_configs else lead_default
                lead_cfg = char_configs[lead_name]
                co_name = next((c for c in cast_names if c != lead_name), co_default)
                co_cfg = char_configs.get(co_name) if co_name else None

                shot_cfg = {
                    "shot_type": sc["shot_type"],
                    "lead_name": lead_name,
                    "lead_preset": lead_cfg["preset"],
                    "custom_lead_rgba": lead_cfg["custom_rgba"],
                    "co_name": co_name,
                    "co_preset": co_cfg["preset"] if co_cfg else None,
                    "custom_co_rgba": co_cfg["custom_rgba"] if co_cfg else None,
                    "is_narrator": is_narrator,
                }

                preview_img = render_2d_shot_frame(
                    bg_pil,
                    shot_type=shot_cfg["shot_type"],
                    lead_name=shot_cfg["lead_name"],
                    lead_preset=shot_cfg["lead_preset"],
                    co_name=shot_cfg["co_name"],
                    co_preset=shot_cfg["co_preset"],
                    custom_lead_rgba=shot_cfg["custom_lead_rgba"],
                    custom_co_rgba=shot_cfg["custom_co_rgba"],
                    mouth_state=1 if not is_narrator else 0,
                    blink=False,
                    gesture_phase=0.6 if not is_narrator else 0.0,
                    is_narrator=is_narrator,
                )

                saved_data[sn] = {"bg_pil": bg_pil, "shot_cfg": shot_cfg}
                saved_previews[sn] = preview_img

            st.session_state["saved_scene_data"] = saved_data
            st.session_state["saved_previews"] = saved_previews
            st2.update(label=f"✅ All {len(saved_previews)} 2D Scenes Created & Saved!", state="complete", expanded=False)

    if st.session_state.get("saved_previews"):
        saved_previews = st.session_state["saved_previews"]
        st.subheader(f"🖼️ Saved 2D Storyboard Gallery ({len(saved_previews)} Scenes Ready)")

        zip_buf = BytesIO()
        with zipfile.ZipFile(zip_buf, "w") as zf:
            for sn, im in saved_previews.items():
                img_b = BytesIO()
                im.save(img_b, format="PNG")
                zf.writestr(f"2d_shot_{sn:02d}.png", img_b.getvalue())
        st.download_button("⬇️ Download All 2D Scene Images (.ZIP)", zip_buf.getvalue(), "2d_animated_scenes.zip", "application/zip")

        g_cols = st.columns(4)
        for idx, sc in enumerate(scenes):
            sn = sc["scene_number"]
            if sn in saved_previews:
                with g_cols[idx % 4]:
                    st.image(saved_previews[sn], caption=f"Shot {sn}: {sc['character_name']} ({sc['shot_type']})", use_container_width=True)

    if len(st.session_state.get("saved_scene_data", {})) == len(scenes):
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
            with st.status("Synthesizing character voices...", expanded=True) as st3:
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

    if len(st.session_state.get("saved_audio", {})) == len(scenes):
        st.divider()
        st.header("4️⃣ Stage 4: Complete 2D Animated Video Production")

        if st.button("🎬 Produce Complete 2D Animated Video (.MP4)", type="primary", use_container_width=True):
            settings = {
                "size": size,
                "lut": lut_label,
                "grain": film_grain,
                "captions": caption_style,
                "mood": music_mood,
                "foley": foley_type,
                "vol": music_volume,
            }
            with st.status("Animating mouth shapes, blinks, hand gestures & rendering MP4...", expanded=True) as st4:
                mp4_bytes, total_dur = render_timeline_to_mp4(
                    scenes,
                    st.session_state["saved_scene_data"],
                    st.session_state["saved_audio"],
                    settings,
                    st.write,
                )
                st.session_state["final_video"] = {"bytes": mp4_bytes, "duration": total_dur}
                st4.update(label=f"✅ 2D Animated Video Produced ({total_dur:.1f}s)!", state="complete", expanded=False)

        if "final_video" in st.session_state:
            fv = st.session_state["final_video"]
            st.success(f"🎉 Complete 2D Animated Story Ready! Total Runtime: **{fv['duration']:.1f} seconds**")
            st.video(fv["bytes"])
            clean_title = re.sub(r"[^a-zA-Z0-9_-]+", "_", bp.get("movie_title", "Animated_Story"))
            st.download_button("⬇️ Download 2D Animated Movie (.MP4)", fv["bytes"], f"{clean_title}.mp4", "video/mp4", type="primary", use_container_width=True)
