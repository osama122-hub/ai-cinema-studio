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

def research_and_build_short_film(client, short_idea, style_desc, genre_desc, num_shots, progress_cb=None):
    # PASS 1: Deep Story Research & 4-Act Narrative Expansion
    if progress_cb:
        progress_cb("🔍 **Pass 1/3 — Deep Story Research:** Expanding brief prompt into a complete 4-Act emotional movie...")
    pass1_prompt = f"""
You are an Academy Award-winning Screenwriter and Story Researcher.
Take this brief prompt and build a rich, complete, deeply emotional short film story—never a rushed summary:
BRIEF PROMPT: "{short_idea}"
GENRE & TONE DIRECTION: {genre_desc}

Expand it into a full 4-Act narrative with real emotional depth:
- ACT 1 (Hook & Ordinary World — 25% of shots): Open with a 3-second sensory hook. Establish the main character's quiet daily routine, physical environment, and hidden emotional wound.
- ACT 2 (Rising Tension & Conflict — 30% of shots): Introduce a secondary character or moral dilemma that challenges the protagonist. Build authentic, human conversation with pauses and subtext.
- ACT 3 (Darkest Moment & Turning Point — 25% of shots): Push the emotion to its peak—regret, fear, or sacrifice—before a sudden visual or emotional breakthrough.
- ACT 4 (Climax & Heartfelt Resolution — 20% of shots): Deliver an unforgettable, tear-jerking payoff that leaves the viewer thinking long after the video ends.

Write the complete scene-by-scene narrative treatment with rich character interactions.
"""
    draft_story = _call_gemini(client, pass1_prompt, is_json=False, temp=0.85)

    # PASS 2: Multi-Pass Script Doctor & Character Consistency Audit
    if progress_cb:
        progress_cb("🧐 **Pass 2/3 — Script Doctor Audit:** Refining dialogue subtext, vocal acting cues & locked character appearances...")
    pass2_prompt = f"""
You are a Hollywood Script Doctor. Review and polish this 4-Act story treatment so it plays like a real movie:
TREATMENT:
{draft_story}

Audit Rules:
1. DIALOGUE & SUBTEXT: Every spoken line must sound natural, warm, and emotionally acted (12–20 words per shot)—never robotic exposition. Tag each line with an acting cue like [voice trembling], [soft chuckle], or [whispering].
2. CHARACTER CONSISTENCY: Lock each character's exact age, face, hair, and outfit colors so their visual appearance never changes across shots.
3. VISUAL STORYTELLING: Vary camera angles (Wide Establishing, Medium Two-Shot, Over-the-Shoulder, Extreme Close-Up) and specify living background motion (rain streaks, drifting dust, flickering lantern).

Output the final polished screenplay.
"""
    reviewed_script = _call_gemini(client, pass2_prompt, is_json=False, temp=0.7)

    # PASS 3: Final Shot Blueprint
    if progress_cb:
        progress_cb("🎬 **Pass 3/3 — Cinema Shot Blueprint:** Locking camera choreography, voice casting & score swells...")
    roles = list(VOICE_CAST.keys())
    pass3_prompt = f"""
Convert this polished screenplay into a final production JSON blueprint with EXACTLY {num_shots} sequential shots covering all 4 Acts.
GLOBAL VISUAL STYLE: {style_desc}

SCREENPLAY:
{reviewed_script}

Return ONLY valid JSON:
{{
  "movie_title": "Movie Title",
  "logline": "One-sentence emotional hook",
  "director_audit_report": "3-sentence summary of the 4-Act emotional arc, character dynamics, and visual pacing.",
  "primary_location_plate": "Detailed empty setting description with ZERO people",
  "characters": {{
    "Character Name": "Locked physical description (exact age, facial features, hair, outfit colors and textures)"
  }},
  "episodes": [
    {{
      "episode_number": 1,
      "episode_title": "Complete Short Film",
      "episode_summary": "Complete 4-Act story summary",
      "three_second_hook": "Opening 3-second visual and audio hook",
      "scenes": [
        {{
          "scene_number": 1,
          "act_label": "Act 1: Hook",
          "location_time": "Location and time of day",
          "shot_type": "Wide Establishing / Medium / Over-the-Shoulder / Extreme Close-Up",
          "camera_move": "zoom_in",
          "speaker_role": "Must match one of: {roles}",
          "vocal_cue": "[whispering, hesitant]",
          "dialogue": "Natural, emotionally acted spoken line.",
          "line_quality_check": "Verified: 4-Act pacing, acting cue & visual continuity locked",
          "pitch_shift": "neutral",
          "hold_seconds": 0.7,
          "score_intensity": 1.0,
          "micro_expression": "Specific facial/body cue",
          "living_background": "Subtle environmental motion",
          "visual_prompt": "Detailed visual prompt describing characters, action, framing, and lighting"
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
        sc.setdefault("line_quality_check", "Verified & locked")
        sc.setdefault("micro_expression", "Subtle expressive gaze")
        sc.setdefault("living_background", "Gentle atmospheric motion")
    return data
