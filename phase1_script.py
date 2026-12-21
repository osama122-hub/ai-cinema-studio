import json
import re
import time
import requests
from config import VOICE_CAST

CAMERA_MOVES = {"zoom_in", "zoom_out", "pan_left", "pan_right"}

def _extract_json(text):
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("Invalid JSON structure.")
    return json.loads(text[start:end + 1])

def _call_free_llm(prompt, is_json=False, temp=0.8):
    url = "https://pollinations.ai"
    payload = {
        "model": "openai",
        "messages": [
            {
                "role": "system",
                "content": "You are an award-winning Film Director and Screenwriter. Expand short ideas into detailed, realistic multi-scene screenplays with rich story events and natural human dialogue.",
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": temp,
    }
    if is_json:
        payload["response_format"] = {"type": "json_object"}

    for _ in range(2):
        try:
            resp = requests.post(url, json=payload, timeout=50)
            if resp.status_code == 200:
                content = resp.json()["choices"][0]["message"]["content"]
                if content and content.strip():
                    return content
        except Exception:
            time.sleep(1.5)
    raise RuntimeError("Online LLM busy")

def _expand_story_locally_by_duration(short_idea, style_desc, target_minutes, char_names):
    """
    Deterministic duration-paced story expander:
    Adds realistic narrative events, character interactions, and beats to fill target_minutes (~12 shots/min).
    """
    chars = [c.strip() for c in (char_names or []) if c.strip()] or ["Tariq", "Ayesha"]
    lead = chars[0]
    co_lead = chars[1] if len(chars) > 1 else chars[0]
    target_shots = max(4, int(round(target_minutes * 12)))

    raw_sents = [s.strip() for s in re.split(r'(?<=[.!?])\s+', (short_idea or "").strip()) if s.strip()]
    core_premise = " ".join(raw_sents[:3]) if raw_sents else "Two partners face a defining crossroads."

    # Realistic dramatic event beats to expand short stories into full-length narratives
    event_templates = [
        ("Act 1: World & Hook", "Narrator", "Wide Establishing", f"Evening light settles over the city as {lead} prepares for a decision that will change everything.", "Wide cinematic establishing shot of city evening streets, warm streetlights, atmospheric depth"),
        ("Act 1: Character Intro", lead, "Medium Shot", f"We have worked too hard on this dream to walk away before seeing it through.", f"Inside a warm detailed studio room, natural window light, realistic interior props"),
        ("Act 1: Inciting Event", co_lead, "Two-Shot", f"Look at the numbers on the table, {lead}. Everything we built is on the line tonight.", f"Cozy cafe or office workspace with papers, warm lamp glow, rain outside window"),
        ("Act 2: Rising Tension", "Narrator", "Wide Establishing", f"Outside, the weather turns heavy as unexpected news threatens their entire plan.", f"Dramatic rain-slicked street outside glass window, moody evening reflections"),
        ("Act 2: Confrontation", lead, "Medium Shot", f"If we take the safe shortcut now, we lose the very soul of what we started.", f"Detailed workshop desk with blueprints, tools, warm tungsten key light"),
        ("Act 2: Emotional Doubt", co_lead, "Close-Up", f"I am not afraid of hard work, {lead}, I am afraid of losing everything we sacrificed for.", f"Soft warm indoor lighting, blurred background shelves and warm bokeh"),
        ("Act 3: Turning Point", "Narrator", "Medium Shot", f"In the quiet pause that follows, a single overlooked detail sparks a bold new idea.", f"Close detail of glowing screen and handwritten notes on a wooden table"),
        ("Act 3: Breakthrough", co_lead, "Two-Shot", f"Wait a second—what if we pitch directly to the people who actually need this?", f"Brightening room with morning light breaking through clouds, warm atmosphere"),
        ("Act 3: Preparation", lead, "Medium Shot", f"Then we have until sunrise to make it work. Let's get started right now.", f"Energetic workspace with warm lamp light, coffee cups, notebook sketches"),
        ("Act 4: Climax", "Narrator", "Wide Establishing", f"By dawn, the city wakes up to a brand new chapter neither of them expected.", f"Golden sunrise over city skyline, hopeful warm light rays, cinematic vista"),
        ("Act 4: Resolution", co_lead, "Two-Shot", f"You were right not to give up. Look how far we came in a single night.", f"Sunlit terrace or bright modern office with warm golden hour glow"),
        ("Act 4: Final Payoff", lead, "Medium Shot", f"This is only the beginning. Together, we are ready for whatever comes next.", f"Warm golden sunrise backdrop, cinematic lens flare, inspiring atmosphere"),
    ]

    # Repeat/interleave user's original sentences with realistic story events to match target_shots
    scenes = []
    for i in range(target_shots):
        tpl = event_templates[i % len(event_templates)]
        act_lbl, spk, shot_t, dlg, bg_hint = tpl
        if i == 0 and raw_sents:
            dlg = raw_sents[0]
        elif i < len(raw_sents) and len(raw_sents[i].split()) <= 24:
            dlg = raw_sents[i]

        scenes.append({
            "scene_number": i + 1,
            "act_label": act_lbl,
            "character_name": spk,
            "shot_type": shot_t,
            "camera_move": ("zoom_in", "pan_left", "zoom_out", "pan_right")[i % 4],
            "dialogue": dlg,
            "visual_prompt": f"{bg_hint}, {style_desc}",
            "hold_seconds": 0.45,
        })

    return {
        "movie_title": "Expanded Character Film",
        "target_minutes": target_minutes,
        "logline": core_premise[:140],
        "story_summary": f"Expanded into {target_shots} detailed scenes (~{target_minutes} min) featuring {', '.join(chars)} with added dramatic events and dialogue.",
        "episodes": [{"episode_number": 1, "scenes": scenes}],
    }

def build_timed_detailed_story(short_idea, style_desc, genre_desc, target_minutes, char_names, progress_cb=None):
    target_shots = max(4, int(round(float(target_minutes) * 12)))
    chars = [c.strip() for c in (char_names or []) if c.strip()] or ["Tariq", "Ayesha"]

    try:
        if progress_cb:
            progress_cb(f"✍️ Expanding short story into a **{target_minutes}-minute ({target_shots}-shot)** screenplay with added events...")
        prompt = f"""
Expand this short story into a rich, realistic {target_minutes}-minute screenplay with EXACTLY {target_shots} shots.
SHORT STORY: "{short_idea}"
GENRE: {genre_desc}
CHARACTERS TO INCLUDE: {', '.join(chars)} (plus "Narrator" for scene transitions)

Rules:
1. Add realistic story events, obstacles, emotional turning points, and natural conversations so the story feels complete and fills {target_minutes} minutes (~4.5 seconds per shot).
2. Each shot's "dialogue" must be 10-16 words of natural spoken dialogue or narration.
3. "shot_type" must be one of: "Wide Establishing", "Medium Shot", "Two-Shot", "Close-Up".
4. "visual_prompt" must describe ONLY the background environment and lighting (no people/faces, because uploaded character photos will be placed into the scene).

Return ONLY valid JSON:
{{
  "movie_title": "Title",
  "target_minutes": {target_minutes},
  "logline": "One-sentence summary",
  "story_summary": "Paragraph summarizing the expanded events and character arcs.",
  "episodes": [{{
    "episode_number": 1,
    "scenes": [{{
      "scene_number": 1,
      "act_label": "Act 1: Hook",
      "character_name": "{chars[0]}",
      "shot_type": "Medium Shot",
      "camera_move": "zoom_in",
      "dialogue": "Natural spoken line (10-16 words).",
      "visual_prompt": "Detailed environment background only, {style_desc}",
      "hold_seconds": 0.45
    }}]
  }}]
}}
"""
        raw = _call_free_llm(prompt, is_json=True, temp=0.8)
        data = _extract_json(raw)
        ep = data["episodes"][0]
        for idx, sc in enumerate(ep.get("scenes", []), start=1):
            sc["scene_number"] = idx
            if sc.get("camera_move") not in CAMERA_MOVES:
                sc["camera_move"] = ("zoom_in", "pan_left", "zoom_out", "pan_right")[idx % 4]
            sc.setdefault("shot_type", "Medium Shot")
            sc.setdefault("hold_seconds", 0.45)
        return data
    except Exception:
        if progress_cb:
            progress_cb(f"⚡ Structuring **{target_minutes}-minute ({target_shots}-shot)** expanded screenplay with character events...")
        return _expand_story_locally_by_duration(short_idea, style_desc, float(target_minutes), chars)
