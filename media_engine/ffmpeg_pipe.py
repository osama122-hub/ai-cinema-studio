import os
import subprocess
import tempfile
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFont
from scipy.io import wavfile
from config import COLOR_LUTS
from phase4_audio import generate_foley_and_score
from .motion_rig import ParallaxActorRig

def _load_font(size):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(p, size=size)
        except Exception:
            pass
    return ImageFont.load_default()

def _extract_audio_envelope(wav_path, fps=16):
    sr, data = wavfile.read(wav_path)
    mono = data.mean(axis=1) if data.ndim > 1 else data.astype(np.float32)
    duration = len(mono) / float(max(1, sr))
    mono = np.abs(mono) / (np.max(np.abs(mono)) + 1e-6)
    step = max(1, int(sr / fps))
    env = [float(np.mean(mono[i:i + step])) for i in range(0, len(mono), step)]
    return env, duration

def _grade_and_caption(arr_rgb, text, active_word_idx, settings):
    rm, gm, bm, contrast = COLOR_LUTS.get(settings["lut"], (1.0, 1.0, 1.0, 1.0))
    arr = arr_rgb.astype(np.float32)
    arr[:, :, 0] *= rm
    arr[:, :, 1] *= gm
    arr[:, :, 2] *= bm
    if settings["grain"] > 0:
        arr += np.random.default_rng(123).normal(0, settings["grain"], (arr.shape[0], arr.shape[1], 1))
    pil_img = ImageEnhance.Contrast(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))).enhance(contrast)

    cap_style = settings["captions"]
    if cap_style == "None" or not text.strip():
        return np.asarray(pil_img)

    draw = ImageDraw.Draw(pil_img, "RGBA")
    w, h = pil_img.size
    if cap_style == "Cinematic Letterbox":
        bar = int(h * 0.08)
        draw.rectangle([(0, 0), (w, bar)], fill=(0, 0, 0, 255))
        draw.rectangle([(0, h - bar), (w, h)], fill=(0, 0, 0, 255))

    font = _load_font(max(22, int(w * 0.040)))
    max_w = w - int(w * 0.14)
    words = text.split()
    lines, cur = [], []
    for idx, word in enumerate(words):
        test_str = " ".join([x[1] for x in cur] + [word])
        if draw.textbbox((0, 0), test_str, font=font)[2] <= max_w:
            cur.append((idx, word))
        else:
            if cur:
                lines.append(cur)
            cur = [(idx, word)]
    if cur:
        lines.append(cur)
    lines = lines[:3]

    lh = int(font.size * 1.38)
    y = h - int(h * 0.13) - (lh * len(lines))
    space_w = draw.textbbox((0, 0), " ", font=font)[2]

    for line_items in lines:
        full_line = " ".join(x[1] for x in line_items)
        tw = draw.textbbox((0, 0), full_line, font=font)[2]
        x = (w - tw) // 2
        for w_idx, w_str in line_items:
            color = (255, 215, 64, 255) if w_idx == active_word_idx else (255, 255, 255, 255)
            for ox, oy in ((-2, 2), (2, 2), (-2, -2), (2, -2)):
                draw.text((x + ox, y + oy), w_str, font=font, fill=(0, 0, 0, 230))
            draw.text((x, y), w_str, font=font, fill=color)
            x += draw.textbbox((0, 0), w_str, font=font)[2] + space_w
        y += lh
    return np.asarray(pil_img)

def render_timeline_to_mp4(scenes, saved_layers, saved_audio_bytes, settings, status_cb):
    fps = 16
    w, h = settings["size"]

    with tempfile.TemporaryDirectory() as tmp:
        raw_video_mp4 = os.path.join(tmp, "video_only.mp4")
        concat_txt = os.path.join(tmp, "audio_list.txt")
        merged_voice_wav = os.path.join(tmp, "voices_all.wav")
        final_mp4 = os.path.join(tmp, "master.mp4")

        ffmpeg_cmd = [
            "ffmpeg", "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-s", f"{w}x{h}",
            "-pix_fmt", "rgb24",
            "-r", str(fps),
            "-i", "-",
            "-c:v", "libx264",
            "-preset", "ultrafast",
            "-pix_fmt", "yuv420p",
            raw_video_mp4,
        ]
        proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

        timings = []
        cursor = 0.0

        try:
            with open(concat_txt, "w", encoding="utf-8") as af_list:
                for sc in scenes:
                    sn = sc["scene_number"]
                    status_cb(f"🎞️ Piping Shot {sn}/{len(scenes)} ({sc.get('character_name', 'Scene')}) directly to FFmpeg...")

                    wav_p = os.path.join(tmp, f"v_{sn}.wav")
                    padded_wav_p = os.path.join(tmp, f"v_pad_{sn}.wav")
                    with open(wav_p, "wb") as wf:
                        wf.write(saved_audio_bytes[sn])

                    env, speech_dur = _extract_audio_envelope(wav_p, fps=fps)
                    hold = float(sc.get("hold_seconds", 0.45))
                    shot_dur = max(2.6, speech_dur + hold)
                    total_frames = max(1, int(round(shot_dur * fps)))

                    subprocess.run(
                        ["ffmpeg", "-y", "-i", wav_p, "-af", f"apad=whole_dur={shot_dur:.3f}", "-ar", "24000", "-ac", "2", padded_wav_p],
                        capture_output=True,
                        check=True,
                    )
                    af_list.write(f"file '{padded_wav_p}'\n")

                    bg_pil, fg_pil = saved_layers[sn]
                    bg_arr = np.asarray(bg_pil.resize((w, h), Image.Resampling.LANCZOS))
                    fg_arr = np.asarray(fg_pil.resize((w, h), Image.Resampling.LANCZOS))
                    rig = ParallaxActorRig(bg_arr, fg_arr)

                    is_narrator = (sc.get("character_name", "").strip().lower() == "narrator")
                    words = sc["dialogue"].split()
                    move = sc.get("camera_move", "zoom_in")

                    for f_idx in range(total_frames):
                        t = f_idx / float(fps)
                        prog = f_idx / float(max(1, total_frames - 1))
                        energy = env[min(len(env) - 1, f_idx)] if env else 0.0

                        raw_frame = rig.render_frame(t, prog, energy, move=move, is_narrator=is_narrator)
                        active_w = int((t / max(0.1, speech_dur)) * len(words)) if (words and t <= speech_dur) else -1
                        final_frame = _grade_and_caption(raw_frame, sc["dialogue"] if t <= speech_dur + 0.3 else "", active_w, settings)
                        proc.stdin.write(final_frame.tobytes())

                    timings.append((cursor, cursor + shot_dur, 1.0))
                    cursor += shot_dur

            proc.stdin.close()
            proc.wait(timeout=120)
            if proc.returncode != 0:
                err_msg = proc.stderr.read().decode("utf-8", errors="ignore")
                raise RuntimeError(f"FFmpeg pipe error: {err_msg[-300:]}")
        finally:
            if proc.poll() is None:
                proc.kill()

        status_cb("🎼 Mixing Voice Tracks & Cinematic Score via FFmpeg...")
        subprocess.run(
            ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_txt, "-c", "copy", merged_voice_wav],
            capture_output=True,
            check=True,
        )

        if (settings["mood"] != "None" and settings["vol"] > 0) or settings["foley"] != "None":
            bed_wav = os.path.join(tmp, "bed.wav")
            generate_foley_and_score(cursor, settings["mood"], settings["foley"], timings, settings["vol"], bed_wav)
            subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-i", raw_video_mp4,
                    "-i", merged_voice_wav,
                    "-i", bed_wav,
                    "-filter_complex", "[1:a][2:a]amix=inputs=2:duration=first:dropout_transition=2[aout]",
                    "-map", "0:v", "-map", "[aout]",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                    final_mp4,
                ],
                capture_output=True,
                check=True,
            )
        else:
            subprocess.run(
                ["ffmpeg", "-y", "-i", raw_video_mp4, "-i", merged_voice_wav, "-c:v", "copy", "-c:a", "aac", final_mp4],
                capture_output=True,
                check=True,
            )

        with open(final_mp4, "rb") as f:
            return f.read(), float(cursor)
