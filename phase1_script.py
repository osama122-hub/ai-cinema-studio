import json
import re
import time
from google.genai import types
from config import GEMINI_MODELS, VOICE_CAST

CAMERA_MOVES = {"zoom_in", "zoom_out", "pan_left", "pan_right"}
PITCH_OPTIONS = {"up", "down", "neutral"}
TRANSITIONS = {"cut", "hard_cut", "fade", "whip_pan", "flash", "impact_cut"}
MAX_DIALOGUE_WORDS = 14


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


def _clean_dialogue(text):
    text = re.sub(r"\[[^\]]*\]", "", str(text or "")).strip()
    words = text.split()
    if len(words) > MAX_DIALOGUE_WORDS:
        text = " ".join(words[:MAX_DIALOGUE_WORDS]).rstrip(",;:-") + "..."
    return text


def research_and_build_short_film(client, short_idea, style_desc, genre_desc, num_shots, progress_cb=None):
    # PASS 1: Action-first story expansion
    if progress_cb:
        progress_cb("🔍 **Pass 1/3 — Story Research:** Expanding your idea into an action-driven 4-Act film...")
    pass1_prompt = f"""
You are an award-winning film director and screenwriter known for high-retention, visually driven cinema.
Take this brief prompt and build a complete short film told mainly through ACTION and IMAGE, not talking:
BRIEF PROMPT: "{short_idea}"
GENRE & TONE DIRECTION: {genre_desc}

Core principle: SHOW, DON'T TELL. The visuals carry about 80% of the story.
Characters physically DO things: run, swim, climb, push, turn, react, press buttons, look back in fear.
Never have anyone explain what the audience can already see.

4-Act structure:
- ACT 1 (Hook, 25% of shots): Open mid-action or mid-danger with a striking 3-second visual hook. No slow setup.
- ACT 2 (Rising Tension, 30%): Obstacles escalate. A secondary character or threat appears. Physical problem-solving.
- ACT 3 (Darkest Moment, 25%): The protagonist is at their limit. A sudden discovery or breakthrough.
- ACT 4 (Climax & Payoff, 20%): A decisive physical action, then a memorable final image or line.

Write the scene-by-scene treatment. For each beat describe what the camera SEES first.
Dialogue is rare: only short, punchy lines when emotion or plot truly demands it.
"""
    draft_story = _call_gemini(client, pass1_prompt, is_json=False, temp=0.85)

    # PASS 2: Action-first script doctor
    if progress_cb:
        progress_cb("🧐 **Pass 2/3 — Script Doctor:** Cutting exposition, sharpening action & locking characters...")
    pass2_prompt = f"""
You are a ruthless Hollywood Script Doctor. Polish this treatment into a lean, action-first screenplay:
TREATMENT:
{draft_story}

Audit Rules:
1. CUT EXPOSITION: Delete any line that describes what is already visible on screen. No narrator explaining the plot.
2. SILENT
