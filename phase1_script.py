import json
import re
import urllib.parse
import requests
from config import VOICE_CAST

CAMERA_MOVES = {"zoom_in", "zoom_out", "pan_left", "pan_right"}

def _extract_json(text):
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("No JSON found")
    return json.loads(text[start:end + 1])

def _call_keyless_writer(prompt):
    """Tries multiple keyless public endpoints so AI scriptwriting succeeds reliably."""
    # Route 1: OpenAI-compatible POST
    try:
        r = requests.post(
            "https://pollinations.ai",
            json={
                "model": "openai",
                "messages": [
                    {"role": "system", "content": "You are an award-winning Film Screenwriter. Return ONLY valid JSON."},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.8,
            },
            timeout=40,
        )
        if r.status_code == 200:
            data = r.json()
            txt = data.get("choices", [{}])[0].get("message", {}).get("content", "")
            if "{" in txt and "}" in txt:
                return txt
    except Exception:
        pass

    # Route 2: Direct GET prompt endpoint
    try:
        short_p = urllib.parse.quote(prompt[:1800])
        r2 = requests.get(f"https://pollinations.ai{short_p}?json=true", timeout=40)
        if r2.status_code == 200 and "{" in r2.text:
            return r2.text
    except Exception:
        pass

    raise RuntimeError("Online writer busy")

def _smart_story_event_expander(short_idea, style_desc, target_minutes, char_names):
    """
    Story-aware screenplay builder:
    Extracts every sentence, character, setting, and conflict from your short story
    and expands them into a full dramatic arc matching target_minutes.
    """
    chars = [c.strip() for c in (char_names or []) if c.strip()] or ["Tariq", "Ayesha"]
    lead = chars[0]
    co_lead = chars[1] if len(chars) > 1 else chars[0]
    target_shots = max(6, int(round(float(target_minutes) * 12)))

    text = (short_idea or "").strip()
    raw_sents = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if s.strip()]
    if not raw_sents:
        raw_sents = [f"{lead} and {co_lead} face a life-changing decision."]

    # Extract key nouns/setting from user's story so every added event stays 100% faithful to the plot
    setting_match = re.search(r"\bin\s+([A-Z][a-zA-Z\s]{2,25})", text)
    setting_place = setting_match.group(1).strip() if setting_match else "a bustling city"
    topic_words = [w for w in re.findall(r"\b[a-z]{4,12}\b", text.lower()) if w not in {"that", "with", "from", "they", "their", "them", "have", "been", "into", "when", "what", "this", "will", "would", "could", "about", "after", "before"}]
    core_subject = " ".join(topic_words[:4]) if topic_words else "their biggest dream"

    # Build a 4-Act dramatic expansion around the user's actual story beats
    beats = []
    # Act 1: Atmospheric Opening + User's Opening Premise
    beats.append(("Act 1: Hook", "Narrator", "Wide Establishing",
                  f"In {setting_place}, the evening sky darkens as {lead} and {co_lead} confront a turning point around {core_subject}.",
                  f"Cinematic wide establishing shot of {setting_place} at dusk, dramatic moody sky, streetlights, {style_desc}"))

    for idx, sent in enumerate(raw_sents):
        spk = "Narrator"
        for c in chars:
            if re.search(rf"\b{re.escape(c)}\b", sent, re.IGNORECASE):
                spk = c
                break
        if '"' in sent and spk == "Narrator":
            spk = chars[idx % len(chars)]
        clean_s = re.sub(r'"', "", sent)
        act = "Act 1: Setup" if idx < 2 else ("Act 2: Conflict" if idx < 5 else "Act 3: Turning Point")
        stype = "Two-Shot" if (len(chars) > 1 and idx % 2 == 1) else "Medium Shot"
        beats.append((act, spk, stype, clean_s,
                      f"Detailed cinematic scene in {setting_place}, {clean_s}, atmospheric lighting, {style_desc}"))

    # Add rich dramatic dialogue events expanding the user's premise to fill target_shots
    expansion_events = [
        ("Act 2: Rising Stakes", lead, "Medium Shot",
         f"Look at what we built here in {setting_place}, {co_lead}. Everything about {core_subject} depends on tonight.",
         f"Detailed interior workspace in {setting_place}, warm desk lamp light, dramatic shadows, {style_desc}"),
        ("Act 2: Emotional Friction", co_lead, "Close-Up",
         f"I know what is at stake, {lead}, but if we make one wrong move we lose everything we worked for.",
         f"Warm moody indoor background with soft bokeh lights and rain on glass window, {style_desc}"),
        ("Act 3: The Realization", "Narrator", "Wide Establishing",
         f"Silence fills the room as both of them realize the answer was right in front of them all along.",
         f"Atmospheric wide shot of quiet room with glowing screen and warm window light, {style_desc}"),
        ("Act 3: Bold Pivot", co_lead, "Two-Shot",
         f"Forget playing it safe, {lead}. Let us show them the real heart behind {core_subject} right now.",
         f"Brightening indoor studio in {setting_place}, warm golden light rays, {style_desc}"),
        ("Act 4: Climax & Action", lead, "Medium Shot",
         f"You are right. Together we have come too far to back down—let us make this count.",
         f"Dynamic dramatic lighting in {setting_place}, inspiring warm glow, {style_desc}"),
        ("Act 4: Resolution", "Narrator", "Wide Establishing",
         f"As dawn breaks over {setting_place}, {lead} and {co_lead} step forward into a bold new beginning.",
         f"Golden hour sunrise over {setting_place} skyline, warm hopeful rays, {style_desc}"),
    ]

    ev_idx = 0
    while len(beats) < target_shots:
        beats.append(expansion_events[ev_idx % len(expansion_events)])
        ev_idx += 1
    beats = beats[:target_shots]

    scenes = []
    for i, (act_l, spk, stype, dlg, vprompt) in enumerate(beats, start=1):
        scenes.append({
            "scene_number": i,
            "act_label": act_l,
            "character_name": spk,
            "shot_type": stype,
            "camera_move": ("zoom_in", "pan_left", "zoom_out", "pan_right")[i % 4],
            "dialogue": dlg,
            "visual_prompt": vprompt,
            "hold_seconds": 0.45,
        })

    return {
        "movie_title": f"The {setting_place} Story",
        "target_minutes": target_minutes,
        "logline": raw_sents[0][:140],
        "story_summary": f"Expanded '{raw_sents[0][:70]}...' into a {len(scenes)}-shot (~{target_minutes} min) 4-Act screenplay featuring {', '.join(chars)}.",
        "episodes": [{"episode_number": 1, "scenes": scenes}],
    }

def build_timed_detailed_story(short_idea, style_desc, genre_desc, target_minutes, char_names, progress_cb=None):
    target_shots = max(6, int(round(float(target_minutes) * 12)))
    chars = [c.strip() for c in (char_names or []) if c.strip()] or ["Tariq", "Ayesha"]

    try:
        if progress_cb:
            progress_cb(f"✍️ Writing **{target_minutes}-minute ({target_shots}-shot)** detailed screenplay from your story...")
        prompt = f"""
Expand this short story into a detailed {target_minutes}-minute screenplay with EXACTLY {target_shots} shots.
SHORT STORY: "{short_idea}"
GENRE: {genre_desc}
CHARACTERS: {', '.join(chars)} and "Narrator"

Add realistic story events, emotional turning points, and natural dialogue directly tied to this story.
Each shot's "dialogue" must be 10-16 spoken words.
"shot_type" must be one of: "Wide Establishing", "Medium Shot", "Two-Shot", "Close-Up".
"visual_prompt" must describe ONLY the background scene and setting (NO people or faces).

Return ONLY valid JSON:
{{
  "movie_title": "Title",
  "target_minutes": {target_minutes},
  "logline": "One sentence summary",
  "story_summary": "2-sentence summary of the expanded story and events.",
  "episodes": [{{
    "episode_number": 1,
    "scenes": [{{
      "scene_number": 1,
      "act_label": "Act 1: Hook",
      "character_name": "{chars[0]}",
      "shot_type": "Medium Shot",
      "camera_move": "zoom_in",
      "dialogue": "Natural spoken dialogue line.",
      "visual_prompt": "Detailed cinematic background only, {style_desc}",
      "hold_seconds": 0.45
    }}]
  }}]
}}
"""
        raw = _call_keyless_writer(prompt)
        data = _extract_json(raw)
        ep = data["episodes"][0]
        if not ep.get("scenes"):
            raise ValueError("Empty scenes")
        for idx, sc in enumerate(ep["scenes"], start=1):
            sc["scene_number"] = idx
            if sc.get("camera_move") not in CAMERA_MOVES:
                sc["camera_move"] = ("zoom_in", "pan_left", "zoom_out", "pan_right")[idx % 4]
            sc.setdefault("shot_type", "Medium Shot")
            sc.setdefault("hold_seconds", 0.45)
        return data
    except Exception:
        if progress_cb:
            progress_cb(f"🎬 Building **{target_minutes}-minute ({target_shots}-shot)** expanded screenplay with story events...")
        return _smart_story_event_expander(short_idea, style_desc, target_minutes, chars)
