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


def generate_series_blueprint(client, idea, style_desc, num_episodes, shots_per_ep):
    roles = list(VOICE_CAST.keys())
    prompt = f"""
You are an Academy Award-winning Film Director, Showrunner, and Script Doctor.
Create a complete, emotionally gripping {num_episodes}-episode movie blueprint from this story concept:

STORY CONCEPT: {idea}
GLOBAL VISUAL STYLE: {style_desc}
STRUCTURE: Exactly {num_episodes} episodes, and each episode MUST have exactly {shots_per_ep} shots.

STRICT RULES:
1. MULTI-CHECKED SCRIPT & EMOTIONAL ARC: Every single line must be reviewed for emotional intelligence, natural human pauses, and subtext. Keep dialogue short (under 20 words per shot) and visually driven.
2. EPISODE CONTINUITY: Episode 1 hooks the viewer in 3 seconds; middle episodes deepen tension; the final episode delivers an unforgettable emotional payoff.
3. LOCKED CHARACTER BIBLE: Specify exact age, facial structure, hair, outfit colors, and textures so characters look identical across every episode.
4. MASTER ENVIRONMENT PLATE: Describe the main location with ZERO people.
5. SHOT VARIETY & ACTING CUES: Mix Wide Establishing, Medium, Over-the-Shoulder, and Extreme Close-Up shots. Include explicit `[vocal_cue]`, `micro_expression`, `living_background`, `camera_move` ({list(CAMERA_MOVES)}), `speaker_role` ({roles}), `pitch_shift` ("up", "down", "neutral"), `hold_seconds` (0.4 to 1.4), and `score_intensity` (0.3 to 1.8).

Return ONLY valid JSON:
{{
  "movie_title": "Series or Movie Title",
  "logline": "One-sentence emotional hook",
  "director_audit_report": "3-sentence multi-pass audit confirming emotional pacing, character voice balance, and visual clarity across all lines.",
  "primary_location_plate": "Empty location description with zero people",
  "characters": {{
    "Character Name": "Locked appearance, age, hair, and exact outfit"
  }},
  "episodes": [
    {{
      "episode_number": 1,
      "episode_title": "Episode Title",
      "episode_summary": "2-sentence summary of this episode's arc",
      "three_second_hook": "Opening visual and audio hook",
      "scenes": [
        {{
          "scene_number": 1,
          "location_time": "Location and time of day",
          "shot_type": "Extreme Close-Up",
          "camera_move": "zoom_in",
          "speaker_role": "Narrator (Deep Male)",
          "vocal_cue": "[whispering, hesitant]",
          "dialogue": "Short emotional spoken line.",
          "line_quality_check": "Verified: natural pacing, clear emotion, matches character voice.",
          "pitch_shift": "neutral",
          "hold_seconds": 0.7,
          "score_intensity": 1.0,
          "micro_expression": "Eyes glistening, slight furrow of brow",
          "living_background": "Rain streaks sliding down glass, warm lamp flicker",
          "visual_prompt": "Detailed cinematic visual prompt"
        }}
      ]
    }}
  ]
}}
"""
    last_err = None
    for model_name in GEMINI_MODELS:
        for attempt in range(2):
            try:
                res = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.8,
                    ),
                )
                data = _extract_json(res.text)
                if not data.get("episodes"):
                    raise ValueError("No episodes returned.")
                for ep_idx, ep in enumerate(data["episodes"], start=1):
                    ep["episode_number"] = ep_idx
                    for sc_idx, sc in enumerate(ep.get("scenes", []), start=1):
                        sc["scene_number"] = sc_idx
                        if sc.get("speaker_role") not in VOICE_CAST:
                            sc["speaker_role"] = "Narrator (Deep Male)"
                        if sc.get("camera_move") not in CAMERA_MOVES:
                            sc["camera_move"] = "zoom_in"
                        if sc.get("pitch_shift") not in PITCH_OPTIONS:
                            sc["pitch_shift"] = "neutral"
                        sc["hold_seconds"] = max(0.4, min(1.4, float(sc.get("hold_seconds", 0.7))))
                        sc["score_intensity"] = max(0.3, min(1.8, float(sc.get("score_intensity", 1.0))))
                        sc.setdefault("vocal_cue", "[warm, natural]")
                        sc.setdefault("line_quality_check", "Verified emotion, pacing & visual match")
                        sc.setdefault("micro_expression", "Subtle expressive gaze")
                        sc.setdefault("living_background", "Gentle atmospheric motion")
                return data
            except Exception as exc:
                last_err = exc
                time.sleep(2)
    raise RuntimeError(f"Script Engine failed: {last_err}")
