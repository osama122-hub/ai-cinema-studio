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
    """Calls keyless OpenAI-compatible Pollinations endpoint (zero API keys, zero credit caps)."""
    url = "https://pollinations.ai"
    payload = {
        "model": "openai",
        "messages": [
            {"role": "system", "content": "You are an Academy Award-winning Screenwriter and Film Director. Follow formatting instructions strictly."},
            {"role": "user", "content": prompt},
        ],
        "temperature": temp,
    }
    if is_json:
        payload["response_format"] = {"type": "json_object"}

    last_err = None
    for _ in range(3):
        try:
            resp = requests.post(url, json=payload, timeout=60)
            if resp.status_code == 200:
                data = resp.json()
                content = data["choices"][0]["message"]["content"]
                if content and content.strip():
                    return content
        except Exception as exc:
            last_err = exc
            time.sleep(2)
    raise RuntimeError(f"Free Script Engine busy: {last_err}")


def research_and_build_short_film(short_idea, style_desc, genre_desc, num_shots, uploaded_char_names=None, progress_cb=None):
    cast_hint = ""
    if uploaded_char_names:
        cast_hint = f"\nMANDATORY CAST (Use these exact character names as the lead characters): {', '.join(uploaded_char_names)}"

    # PASS 1: Deep Story Research & 4-Act Narrative Expansion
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

    # PASS 2: Script Doctor & Cinematography Audit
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

    # PASS 3: Final Shot Blueprint JSON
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
        sc.setdefault("character_name", uploaded_char_names[0] if uploaded_char_names else "Narrator")
        sc.setdefault("vocal_cue", "[warm, natural]")
        sc.setdefault("micro_expression", "Subtle expressive gaze")
        sc.setdefault("living_background", "Gentle atmospheric motion")
    return data
