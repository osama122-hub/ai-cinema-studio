import cv2
import numpy as np
from .scene_composer import render_2d_shot_frame

class CartoonDirectorRig:
    """
    Drives 2D animated character visemes (mouth shapes), eye blinks,
    hand gestures, and smooth cinema camera pan/zoom per frame.
    """

    def __init__(self, bg_rgb_pil, shot_cfg):
        self.bg_pil = bg_rgb_pil
        self.cfg = shot_cfg
        self.w, self.h = bg_rgb_pil.size

    def render_frame(self, t, progress, speak_energy, move="zoom_in"):
        # 1. Determine mouth shape (0=closed, 1=half-open, 2=wide-open) from voice energy
        if self.cfg.get("is_narrator", False) or speak_energy < 0.04:
            mouth_state = 0
        elif speak_energy < 0.16:
            mouth_state = 1
        else:
            mouth_state = 2

        # 2. Natural periodic eye blink (~every 3.2 seconds)
        blink_cycle = t % 3.2
        blink = 2.95 <= blink_cycle <= 3.10

        # 3. Conversational hand gesture phase
        gesture_phase = t * 5.2

        # 4. Draw full 2D animated character frame onto background
        frame_pil = render_2d_shot_frame(
            self.bg_pil,
            shot_type=self.cfg.get("shot_type", "Medium Shot"),
            lead_name=self.cfg.get("lead_name", "Character"),
            lead_preset=self.cfg.get("lead_preset", "Young Man (Casual Olive Jacket)"),
            co_name=self.cfg.get("co_name"),
            co_preset=self.cfg.get("co_preset"),
            custom_lead_rgba=self.cfg.get("custom_lead_rgba"),
            custom_co_rgba=self.cfg.get("custom_co_rgba"),
            mouth_state=mouth_state,
            blink=blink,
            gesture_phase=gesture_phase,
            is_narrator=self.cfg.get("is_narrator", False),
        )

        arr = np.asarray(frame_pil)

        # 5. Smooth camera zoom/pan
        s = (1.0 + 0.10 * progress) if move in ("zoom_in", "pan_left", "pan_right") else (1.10 - 0.10 * progress)
        cw, ch = max(1, int(self.w / s)), max(1, int(self.h / s))
        max_x, max_y = max(0, self.w - cw), max(0, self.h - ch)

        if move == "pan_left":
            x1, y1 = int(max_x * (1.0 - progress)), max_y // 2
        elif move == "pan_right":
            x1, y1 = int(max_x * progress), max_y // 2
        else:
            x1, y1 = max_x // 2, max_y // 2

        cropped = arr[y1:y1 + ch, x1:x1 + cw]
        return cv2.resize(cropped, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
