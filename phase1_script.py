import json
import re
import time
import requests
from config import VOICE_CAST

CAMERA_MOVES = {"zoom_in", "zoom_out", "pan_left", "pan_right"}
PITCH_OPTIONS = {"up", "down", "neutral"}


def _extract_json(text):
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("Model did not return valid JSON.")
    return json.loads(text[start:end + 1])


def _call_free_llm(prompt, is_json=False, temp=0.75):
    url = "https://pollinations.ai"
    payload = {
        "model": "openai",
        "messages": [
            {
                "role": "system",
                "content": "You are an Academy Award-winning Screenwriter and Film Director. Follow formatting instructions strictly.",
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": temp,
    }
    if is_json:
        payload["response_format"] = {"type": "json_object"}

    last_err = "HTTP non-200 response"
    for _ in range(2):
        try:
            resp = requests.post(url, json=payload, timeout=45)
            if resp.status_code == 200:
                data = resp.json()
                content = data["choices"][0]["message"]["content"]
                if content and content.strip():
                    return content
                last_err = "Empty response content"
            else:
                last_err = f"HTTP {resp.status_code}"
        except Exception as exc:
            last_err = str(exc)
        time.sleep(1.5)
    raise RuntimeError(f"Free Script Engine busy: {last_err}")


def _build_local_fallback_blueprint(short_idea, style_desc, num_shots, uploaded_char_names):
    chars = [c.strip() for c in (uploaded_char_names or []) if c.strip()]
    text = (short_idea or "").strip()

    if not chars:
        found = re.findall(r"\b([A-Z][a-z]{2,15})\b", text)
        stop = {"The", "And", "But", "For", "With", "Without", "After", "Before", "Looks", "Good", "Because", "Islamabad", "Tuesday", "Karachi", "Sector", "Inside", "Slowly", "Taking"}
        seen = []
        for w in found:
            if w not in stop and w not in seen:
                seen.append(w)
        chars = seen[:4] if seen else ["Narrator"]

    raw_beats = []
    for para in text.splitlines():
        para = para.strip()
        if not para:
            continue
        sents = [s.strip() for s in re.split(r'(?<=[.!?])\s+(?=[A-Z"])', para) if s.strip()]
        raw_beats.extend(sents or [para])

    if not raw_beats:
        raw_beats = [text]

    raw_beats = raw_beats[:max(num_shots, 12)]

    acts = ["Act 1: Hook", "Act 2: Rising Conflict", "Act 3: Turning Point", "Act 4: Resolution"]
    shots = ["Wide Establishing", "Medium Shot", "Two-Shot", "Close-Up"]
    moves = ["zoom_in", "pan_left", "zoom_out", "pan_right"]

    scenes = []
    active_quote_speaker = None

    for idx, beat in enumerate(raw_beats, start=1):
        speaker = None
        is_spoken_dialogue = False

        # Detect opening/closing quotation marks across multi-sentence speeches
        starts_quote = beat.startswith('"') or ('"' in beat and active_quote_speaker is None)
        ends_quote = beat.endswith('"') or (beat.count('"') % 2 == 1 and active_quote_speaker is not None)

        if active_quote_speaker is not None:
            speaker = active_quote_speaker
            is_spoken_dialogue = True
            if ends_quote:
                active_quote_speaker = None
        elif starts_quote:
            is_spoken_dialogue = True
            narrative_outside = re.sub(r'"[^"]*"?', "", beat).strip()
            if "she said" in narrative_outside.lower() or "her " in narrative_outside.lower():
                speaker = chars[1] if len(chars) > 1 else chars[0]
            elif "he said" in narrative_outside.lower() or "his " in narrative_outside.lower():
                speaker = chars[0]
            else:
                for cname in chars:
                    if re.search(rf"\b{re.escape(cname)}\b", narrative_outside, flags=re.IGNORECASE):
                        speaker = cname
                        break
            if speaker is None and len(chars) > 1:
                for c_idx, cname in enumerate(chars):
                    if re.search(rf",\s*{re.escape(cname)}[.!?]?", beat, flags=re.IGNORECASE):
                        speaker = chars[(c_idx + 1) % len(chars)]
                        break
            if speaker is None:
                speaker = chars[1] if len(chars) > 1 else chars[0]

            if beat.count('"') % 2 == 1:
                active_quote_speaker = speaker
        else:
            speaker = "Narrator"
            for cname in chars:
                if re.search(rf"\b{re.escape(cname)}\b", beat, flags=re.IGNORECASE):
                    speaker = cname
                    break

        spoken_line = re.sub(r'"', "", beat).strip()
        act_label = acts[min(3, int(((idx - 1) / max(1, len(raw_beats))) * 4))]
        role = "Narrator (Deep Male)" if speaker == "Narrator" else "Young Man / Hero"
        shot_type = ("Two-Shot" if len(chars) > 1 and idx % 2 == 0 else "Close-Up") if is_spoken_dialogue else shots[(idx - 1) % len(shots)]

        scenes.append({
            "scene_number": idx,
            "act_label": act_label,
            "character_name": speaker,
            "location_time": "Moody rainy cafe & warm workshop in Islamabad",
            "shot_type": shot_type,
            "camera_move": moves[(idx - 1) % len(moves)],
            "speaker_role": role,
            "vocal_cue": "[natural, emotionally grounded]",
            "dialogue": spoken_line,
            "pitch_shift": "neutral",
            "hold_seconds": 0.45,
            "score_intensity": 1.0,
            "micro_expression": "Expressive eye contact and natural pause",
            "living_background": "Warm amber rain reflections and drifting dust",
            "visual_prompt": f"{spoken_line}, {style_desc}",
        })

    return {
        "movie_title": "Custom Character Story",
        "logline": raw_beats[0][:120],
        "director_audit_report": f"Built {len(scenes)}-shot shooting script cast with {', '.join(chars)}.",
        "characters": {c: f"Natural appearance of {c}" for c in chars},
        "episodes": [
            {
                "episode_number": 1,
                "episode_title": "Complete Short Film",
                "three_second_hook": raw_beats[0][:100],
                "scenes": scenes,
            }
        ],
    }

def research_and_build_short_film(short_idea, style_desc, genre_desc, num_shots, uploaded_char_names=None, progress_cb=None):
    cast_hint = ""
    if uploaded_char_names:
        cast_hint = f"\nMANDATORY CAST (Use these exact character names as the lead characters): {', '.join(uploaded_char_names)}"

    try:
        if progress_cb:
            progress_cb("🔍 **Pass 1/3 — Detailed Story Expansion:** Building a 4-Act emotional screenplay from your short story...")
        pass1_prompt = f"""
Expand this short story idea into a rich, complete, deeply emotional 4-Act screenplay—never a rushed summary:
SHORT STORY IDEA: "{short_idea}"
GENRE & TONE: {genre_desc}{cast_hint}

Structure across 4 Acts:
- ACT 1 (Hook & Ordinary World — 25% of shots): Sensory 3-second hook, daily environment, and emotional stakes.
- ACT 2 (Rising Conflict — 30% of shots): Authentic human conversation with pauses, tension, and subtext.
- ACT 3 (Darkest Moment & Turning Point — 25% of shots): Emotional peak before a visual or heartfelt breakthrough.
- ACT 4 (Climax & Resolution — 20% of shots): Unforgettable payoff.

Write the scene-by-scene narrative treatment.
"""
        draft_story = _call_free_llm(pass1_prompt, is_json=False, temp=0.8)

        if progress_cb:
            progress_cb("🧐 **Pass 2/3 — Script Doctor & Videography Audit:** Refining dialogue acting cues, camera angles & continuity...")
        pass2_prompt = f"""
Review and polish this 4-Act story into a production-ready shooting script:
TREATMENT:
{draft_story}
{cast_hint}

Rules:
1. Every spoken line must sound natural and human (10-18 words per shot) with an acting cue like [voice trembling] or [warm smile].
2. Specify exact videography for each shot: Shot Type (Wide Establishing, Medium Shot, Over-the-Shoulder, Close-Up), camera movement, and living background details.
Output the polished shooting script.
"""
        reviewed_script = _call_free_llm(pass2_prompt, is_json=False, temp=0.7)

        if progress_cb:
            progress_cb("🎬 **Pass 3/3 — Videography Shot Blueprint:** Locking camera choreography, character casting & audio timing...")
        roles = list(VOICE_CAST.keys())
        pass3_prompt = f"""
Convert this shooting script into a valid JSON production blueprint with EXACTLY {num_shots} sequential shots.
GLOBAL VISUAL STYLE: {style_desc}
{cast_hint}

SHOOTING SCRIPT:
{reviewed_script}

Return ONLY valid JSON:
{{
  "movie_title": "Movie Title",
  "logline": "One-sentence emotional hook",
  "director_audit_report": "3-sentence summary of the 4-Act arc and videography plan.",
  "characters": {{
    "Character Name": "Locked visual appearance description"
  }},
  "episodes": [
    {{
      "episode_number": 1,
      "episode_title": "Complete Short Film",
      "three_second_hook": "Opening visual and audio hook",
      "scenes": [
        {{
          "scene_number": 1,
          "act_label": "Act 1: Hook",
          "character_name": "Exact character speaking (or Narrator)",
          "location_time": "Location and time of day",
          "shot_type": "Wide Establishing / Medium Shot / Over-the-Shoulder / Close-Up",
          "camera_move": "zoom_in",
          "speaker_role": "Must match one of: {roles}",
          "vocal_cue": "[warm, natural]",
          "dialogue": "Natural spoken line.",
          "pitch_shift": "neutral",
          "hold_seconds": 0.6,
          "score_intensity": 1.0,
          "micro_expression": "Specific facial/body expression",
          "living_background": "Subtle environmental motion",
          "visual_prompt": "Detailed background & environment prompt without extra faces"
        }}
      ]
    }}
  ]
}}
"""
        raw_json = _call_free_llm(pass3_prompt, is_json=True, temp=0.55)
        data = _extract_json(raw_json)

        ep = data["episodes"][0]
        ep["episode_number"] = 1
        default_char = uploaded_char_names[0] if uploaded_char_names else "Narrator"
        for idx, sc in enumerate(ep.get("scenes", []), start=1):
            sc["scene_number"] = idx
            if sc.get("speaker_role") not in VOICE_CAST:
                sc["speaker_role"] = "Narrator (Deep Male)"
            if sc.get("camera_move") not in CAMERA_MOVES:
                sc["camera_move"] = ("zoom_in", "zoom_out", "pan_left", "pan_right")[idx % 4]
            if sc.get("pitch_shift") not in PITCH_OPTIONS:
                sc["pitch_shift"] = "neutral"
            sc["hold_seconds"] = max(0.4, min(1.3, float(sc.get("hold_seconds", 0.6))))
            sc["score_intensity"] = max(0.3, min(1.8, float(sc.get("score_intensity", 1.0))))
            sc.setdefault("character_name", default_char)
            sc.setdefault("vocal_cue", "[warm, natural]")
            sc.setdefault("micro_expression", "Subtle expressive gaze")
            sc.setdefault("living_background", "Gentle atmospheric motion")
        return data
    except Exception:
        if progress_cb:
            progress_cb("⚡ **Local Story-to-Screenplay Engine Active:** Structuring your story into 4-Act shots & camera angles...")
        return _build_local_fallback_blueprint(short_idea, style_desc, num_shots, uploaded_char_names)
