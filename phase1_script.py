import json
import re
import time
from google.genai import types
from config import GEMINI_MODELS, VOICE_CAST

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


def _call_gemini(client, prompt, is_json=False, temp=0.8):
    last_err = None
    cfg = types.GenerateContentConfig(temperature=temp)
    if is_json:
        cfg = types.GenerateContentConfig(response_mime_type="application/json", temperature=temp)
    for model_name in GEMINI_MODELS:
        for _ in range(2):
            try:
                res = client.models.generate_content(model=model_name, contents=prompt, config=cfg)
                return res.text
            except Exception as exc:
                last_err = exc
                time.sleep(2)
    raise RuntimeError(f"Gemini Engine busy: {last_err}")


def research_and_build_short_film(client, short_idea, style_desc, num_shots, progress_cb=None):
    # PASS 1: Autonomous Story Research & Full Narrative Expansion
    if progress_cb:
        progress_cb("🔍 **Pass 1/3 — Story Research & World Expansion:** Researching setting details, character depth & full story arc...")
    pass1_prompt = f"""
You are a master story researcher and feature screenwriter.
Take this short prompt and expand it into a complete, deeply moving short film story:
SHORT PROMPT: "{short_idea}"

Research and include:
1. Authentic setting details, sensory atmosphere, and historical/cultural accuracy.
2. Compelling character backstories, emotional wounds, and a clear 4-part arc (3-second hook, rising tension, emotional climax, unforgettable resolution).
3. Natural, subtext-rich dialogue moments where actions speak louder than words.
Write a detailed story treatment and rough draft script.
"""
    draft_story = _call_gemini(client, pass1_prompt, is_json=False, temp=0.85)

    # PASS 2: Multi-Pass Script Doctor & Emotional Audit
    if progress_cb:
        progress_cb("🧐 **Pass 2/3 — Multi-Pass Script Audit:** Reviewing pacing, dialogue emotion, vocal cues & visual continuity...")
    pass2_prompt = f"""
You are an Academy Award-winning Script Doctor. Perform a strict two-round review of this draft story:
DRAFT:
{draft_story}

Review Checklist:
- Round 1 (Emotional & Dialogue Polish): Cut any robotic or over-explained lines. Make every spoken line short (under 18 words), deeply human, and pair it with an explicit acting cue like [whispering, hesitant] or [voice trembling].
- Round 2 (Visual & Continuity Check): Ensure characters have locked physical descriptions (age, face, hair, exact clothing colors) and every scene has clear micro-expressions and living background motion.

Output the final, polished director's script plus a 3-bullet summary of the improvements made during your review.
"""
    reviewed_script = _call_gemini(client, pass2_prompt, is_json=False, temp=0.7)

    # PASS 3: Final Shot-by-Shot Production Blueprint
    if progress_cb:
        progress_cb("🎬 **Pass 3/3 — Final Shot Blueprint:** Locking camera angles, voice casting & score beats...")
    roles = list(VOICE_CAST.keys())
    pass3_prompt = f"""
Convert this reviewed short film script into a final production JSON blueprint with EXACTLY {num_shots} shots.
GLOBAL VISUAL STYLE: {style_desc}

REVIEWED SCRIPT:
{reviewed_script}

Return ONLY valid JSON:
{{
  "movie_title": "Short Film Title",
  "logline": "One-sentence emotional hook",
  "director_audit_report": "Summary of the multi-pass story research and emotional script refinements.",
  "primary_location_plate": "Detailed empty setting description with ZERO people",
  "characters": {{
    "Character Name": "Locked physical description (age, face, hair, exact outfit colors/textures)"
  }},
  "episodes": [
    {{
      "episode_number": 1,
      "episode_title": "Complete Short Film",
      "episode_summary": "Complete arc summary",
      "three_second_hook": "Opening 3-second visual and audio hook",
      "scenes": [
        {{
          "scene_number": 1,
          "location_time": "Location and time of day",
          "shot_type": "Wide Establishing / Medium / Over-the-Shoulder / Extreme Close-Up",
          "camera_move": "zoom_in",
          "speaker_role": "Must match one of: {roles}",
          "vocal_cue": "[whispering, hesitant]",
          "dialogue": "Short, natural spoken line.",
          "line_quality_check": "Multi-checked: emotion, pacing & visual continuity verified",
          "pitch_shift": "neutral",
          "hold_seconds": 0.7,
          "score_intensity": 1.0,
          "micro_expression": "Specific facial/body cue",
          "living_background": "Subtle environmental motion",
          "visual_prompt": "Detailed visual prompt"
        }}
      ]
    }}
  ]
}}
"""
    raw_json = _call_gemini(client, pass3_prompt, is_json=True, temp=0.6)
    data = _extract_json(raw_json)

    ep = data["episodes"][0]
    ep["episode_number"] = 1
    for idx, sc in enumerate(ep.get("scenes", []), start=1):
        sc["scene_number"] = idx
        if sc.get("speaker_role") not in VOICE_CAST:
            sc["speaker_role"] = "Narrator (Deep Male)"
        if sc.get("camera_move") not in CAMERA_MOVES:
            sc["camera_move"] = "zoom_in"
        if sc.get("pitch_shift") not in PITCH_OPTIONS:
            sc["pitch_shift"] = "neutral"
        sc["hold_seconds"] = max(0.4, min(1.4, float(sc.get("hold_seconds", 0.7))))
        sc["score_intensity"] = max(0.3, min(1.8, float(sc.get("score_intensity", 1.0))))
        sc.setdefault("vocal_cue", "[warm, natural]")
        sc.setdefault("line_quality_check", "Multi-checked & verified")
        sc.setdefault("micro_expression", "Subtle expressive gaze")
        sc.setdefault("living_background", "Gentle atmospheric motion")
    return data
