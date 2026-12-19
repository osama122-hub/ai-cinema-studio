import json
import re
import time

from google.genai import types
from config import GEMINI_MODELS, VOICE_CAST


CAMERA_MOVES = {
    "zoom_in",
    "zoom_out",
    "pan_left",
    "pan_right",
}

PITCH_OPTIONS = {"up", "down", "neutral"}


def _extract_json(text):
    """Extract JSON safely, including when a model adds code fences."""
    text = (text or "").strip()

    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)

    start = text.find("{")
    end = text.rfind("}")

    if start < 0 or end < start:
        raise ValueError("Gemini did not return a valid JSON object.")

    return json.loads(text[start:end + 1])


def _validate_blueprint(data, scenes_count):
    """Validate and normalize the five-phase production blueprint."""

    if not isinstance(data, dict):
        raise ValueError("Blueprint must be a JSON object.")

    required_top = [
        "title",
        "three_second_hook",
        "emotional_arc_summary",
        "primary_location_plate",
        "characters",
        "scenes",
    ]

    for key in required_top:
        if key not in data:
            raise ValueError(f"Blueprint is missing: {key}")

    if not isinstance(data["characters"], dict) or not data["characters"]:
        raise ValueError("The character bible is empty or invalid.")

    if not isinstance(data["scenes"], list):
        raise ValueError("Scenes must be a list.")

    if len(data["scenes"]) != scenes_count:
        raise ValueError(
            f"Expected {scenes_count} scenes, received {len(data['scenes'])}."
        )

    valid_roles = set(VOICE_CAST.keys())

    for index, scene in enumerate(data["scenes"], start=1):
        if not isinstance(scene, dict):
            raise ValueError(f"Scene {index} is not a valid object.")

        scene["scene_number"] = index

        required_scene_fields = [
            "location_time",
            "shot_type",
            "speaker_role",
            "dialogue",
            "visual_prompt",
        ]

        for field in required_scene_fields:
            if not str(scene.get(field, "")).strip():
                raise ValueError(f"Scene {index} is missing {field}.")

        if scene["speaker_role"] not in valid_roles:
            scene["speaker_role"] = "Narrator (Deep Male)"

        if scene.get("camera_move") not in CAMERA_MOVES:
            scene["camera_move"] = "zoom_in"

        if scene.get("pitch_shift") not in PITCH_OPTIONS:
            scene["pitch_shift"] = "neutral"

        try:
            duration = float(scene.get("shot_duration_seconds", 7))
        except (TypeError, ValueError):
            duration = 7

        scene["shot_duration_seconds"] = max(5, min(10, duration))

        try:
            hold = float(scene.get("hold_seconds", 0.6))
        except (TypeError, ValueError):
            hold = 0.6

        scene["hold_seconds"] = max(0.3, min(1.5, hold))

        try:
            intensity = float(scene.get("score_intensity", 1.0))
        except (TypeError, ValueError):
            intensity = 1.0

        scene["score_intensity"] = max(0.2, min(1.8, intensity))

        scene.setdefault("vocal_cue", "[natural, emotionally engaged]")
        scene.setdefault("micro_expression", "Subtle, believable facial expression.")
        scene.setdefault("living_background", "Gentle environmental movement.")

    return data


def generate_five_phase_blueprint(client, idea, style_desc, scenes_count):
    """
    Generate the Phase 1 screenplay and production blueprint.

    Compatible with the original app.py function call.
    """

    roles = list(VOICE_CAST.keys())

    prompt = f"""
You are an award-winning film director, screenwriter and sound designer.

Create a complete five-phase cinema production blueprint from this concept:

STORY CONCEPT:
{idea}

GLOBAL VISUAL STYLE:
{style_desc}

NUMBER OF SCENES:
Exactly {scenes_count} scenes.

STORY REQUIREMENTS:

1. OPENING HOOK
The first three seconds must create immediate curiosity, emotional impact,
surprise or tension. Describe the exact opening visual and audio.

2. EMOTIONAL STORY ARC
Build a clear progression:
- Immediate hook
- Character introduction
- Rising tension
- Meaningful turning point
- Emotional climax
- Satisfying emotional resolution

3. DIALOGUE AND ACTING
Keep dialogue natural, short and visually driven.
Every spoken line must include a specific acting or vocal cue.
Examples:
[whispering, hesitant]
[voice trembling]
[quiet warmth]
[angry, controlled]
[barely holding back tears]

4. CHARACTER CONTINUITY
Create locked character descriptions containing:
- Exact approximate age
- Facial structure and distinguishing features
- Hairstyle and hair color
- Clothing and clothing colors
- Clothing textures
- Distinctive accessories where relevant

Never change these details between scenes.

5. ENVIRONMENT
Describe a master environment plate with ZERO PEOPLE.
Include architecture, lighting, atmosphere, props and spatial details.

6. CINEMATOGRAPHY
Vary the shot types across the story:
- Wide establishing shot
- Medium shot
- Close-up
- Extreme close-up
- Over-the-shoulder shot

Use only these camera movements:
zoom_in, zoom_out, pan_left, pan_right.

7. SHOT TIMING
Every scene must have a shot_duration_seconds value between 5 and 10.
This is the planned scene duration, not the emotional hold duration.

Set hold_seconds between 0.3 and 1.5 for emotional pauses.
Set score_intensity between 0.2 and 1.8.

8. LIVING ENVIRONMENTS
Describe subtle background motion and specific micro-expressions.
Examples: drifting dust, rain on glass, trembling fingers,
eyes glistening, flickering candles.

9. SOUND
Choose a suitable speaker_role from this exact list:
{roles}

Use pitch_shift: up, down or neutral.

RETURN ONLY VALID JSON. Do not use Markdown or explanations.

Use this exact structure:

{{
  "title": "Film Title",
  "three_second_hook": "Exact opening visual and audio hook",
  "emotional_arc_summary": "Brief description of the story's emotional progression",
  "primary_location_plate": "Detailed empty environment description with zero people",
  "characters": {{
    "Character Name": "Locked character appearance and clothing description"
  }},
  "scenes": [
    {{
      "scene_number": 1,
      "location_time": "Location and time of day",
      "shot_type": "Extreme Close-Up",
      "camera_move": "zoom_in",
      "shot_duration_seconds": 7,
      "speaker_role": "Narrator (Deep Male)",
      "vocal_cue": "[whispering, hesitant]",
      "dialogue": "Short spoken line.",
      "pitch_shift": "neutral",
      "hold_seconds": 0.6,
      "score_intensity": 1.0,
      "micro_expression": "Specific physical or facial detail",
      "living_background": "Specific environmental movement",
      "visual_prompt": "Complete cinematic image-generation description"
    }}
  ]
}}

IMPORTANT:
Return exactly {scenes_count} scenes.
Do not omit any required field.
Keep character appearance consistent throughout.
"""

    last_error = None

    for model_name in GEMINI_MODELS:
        for attempt in range(2):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.85,
                    ),
                )

                blueprint = _extract_json(response.text)

                return _validate_blueprint(
                    blueprint,
                    scenes_count,
                )

            except Exception as exc:
                last_error = exc

                if attempt == 0:
                    time.sleep(2)

    raise RuntimeError(
        f"Phase 1 Blueprint Engine failed after model retries: {last_error}"
    )
