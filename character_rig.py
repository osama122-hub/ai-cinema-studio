import cv2
import numpy as np

class CharacterRigAnimator:
    """Self-contained facial lip-sync, eye-blink, and head-motion animator using OpenCV & NumPy."""

    def __init__(self, base_rgb_arr):
        self.base = base_rgb_arr.copy()
        self.h, self.w = self.base.shape[:2]
        self.face_box = self._detect_face()

    def _detect_face(self):
        gray = cv2.cvtColor(self.base, cv2.COLOR_RGB2GRAY)
        for cascade_name in ("haarcascade_frontalface_default.xml", "haarcascade_frontalface_alt2.xml"):
            path = cv2.data.haarcascades + cascade_name
            clf = cv2.CascadeClassifier(path)
            if not clf.empty():
                faces = clf.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(int(self.w * 0.14), int(self.h * 0.10)))
                if len(faces) > 0:
                    # Pick largest face
                    fx, fy, fw, fh = max(faces, key=lambda b: b[2] * b[3])
                    return int(fx), int(fy), int(fw), int(fh)
        # Smart upper-center portrait fallback for stylized 2D/3D cartoons
        fw = int(self.w * 0.36)
        fh = int(self.h * 0.24)
        fx = (self.w - fw) // 2
        fy = int(self.h * 0.22)
        return fx, fy, fw, fh

    def render_animated_character(self, t, speak_energy, is_narrator=False):
        frame = self.base.copy()
        fx, fy, fw, fh = self.face_box

        # 1. Natural Eye Blink every 3.2 seconds (duration ~0.14s)
        blink_cycle = t % 3.2
        blink_amount = 0.0
        if 2.85 <= blink_cycle <= 2.99:
            blink_amount = np.sin(((blink_cycle - 2.85) / 0.14) * np.pi)

        if blink_amount > 0.05:
            eye_y = int(fy + fh * 0.36)
            eye_h = max(2, int(fh * 0.08 * blink_amount))
            for ex_ratio in (0.32, 0.68):
                ex = int(fx + fw * ex_ratio)
                ew = max(6, int(fw * 0.13))
                y0 = max(0, eye_y - eye_h)
                y1 = min(self.h, eye_y + eye_h)
                x0 = max(0, ex - ew)
                x1 = min(self.w, ex + ew)
                if y1 > y0 and x1 > x0:
                    # Blend upper eyelid skin tone smoothly over eye
                    lid_color = np.median(frame[max(0, y0 - 4):y0 + 1, x0:x1], axis=(0, 1))
                    frame[y0:y1, x0:x1] = (frame[y0:y1, x0:x1] * (1 - blink_amount) + lid_color * blink_amount).astype(np.uint8)

        # 2. Voice-Synced Mouth & Jaw Lip-Sync (active when character speaks)
        mouth_open = 0.0 if is_narrator else min(1.0, speak_energy * 2.4)
        if mouth_open > 0.08:
            mx = int(fx + fw * 0.50)
            my = int(fy + fh * 0.74)
            mw = max(8, int(fw * 0.18))
            mh = max(3, int(fh * 0.085 * mouth_open))

            y_top = max(0, my - mh)
            y_bot = min(self.h, my + mh * 2)
            x_left = max(0, mx - mw)
            x_right = min(self.w, mx + mw)

            if y_bot > y_top + 4 and x_right > x_left + 4:
                # Pull lower jaw pixels downward proportionally to syllable volume
                jaw_patch = frame[my:y_bot, x_left:x_right].copy()
                shift = max(1, int(mh * 0.75))
                if jaw_patch.shape[0] > shift:
                    frame[my + shift:y_bot, x_left:x_right] = jaw_patch[:-shift]
                # Render natural shaded inner mouth cavity
                cv2.ellipse(
                    frame,
                    (mx, my + max(1, shift // 2)),
                    (max(3, int(mw * 0.65)), max(2, int(mh * 0.65))),
                    0, 0, 360,
                    (32, 18, 20),
                    -1,
                )

        # 3. Subtle Conversational Head Tilt & Micro-Movement
        tilt_angle = (speak_energy * 1.6 * np.sin(2 * np.pi * 2.2 * t)) + (0.4 * np.sin(2 * np.pi * 0.35 * t))
        center = (fx + fw // 2, fy + fh // 2)
        rot_mat = cv2.getRotationMatrix2D(center, tilt_angle, 1.015)
        frame = cv2.warpAffine(frame, rot_mat, (self.w, self.h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        return frame
