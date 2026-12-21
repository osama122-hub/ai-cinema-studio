import cv2
import numpy as np


class CharacterRigAnimator:
    """CPU facial lip-sync, eye-blink, and head-motion animator with safe fallback (zero floating ovals)."""

    def __init__(self, base_rgb_arr):
        self.base = base_rgb_arr.copy()
        self.h, self.w = self.base.shape[:2]
        self.landmarks = self._detect_mediapipe_landmarks()
        self.face_box = None if self.landmarks is not None else self._detect_haar_face()

    def _detect_mediapipe_landmarks(self):
        try:
            import mediapipe as mp
            with mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.35,
            ) as fm:
                res = fm.process(self.base)
                if res.multi_face_landmarks:
                    pts = res.multi_face_landmarks[0].landmark
                    return np.array([(int(p.x * self.w), int(p.y * self.h)) for p in pts], dtype=np.int32)
        except Exception:
            pass
        return None

    def _detect_haar_face(self):
        gray = cv2.cvtColor(self.base, cv2.COLOR_RGB2GRAY)
        for cascade in ("haarcascade_frontalface_default.xml", "haarcascade_frontalface_alt2.xml"):
            clf = cv2.CascadeClassifier(cv2.data.haarcascades + cascade)
            if not clf.empty():
                faces = clf.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=3, minSize=(28, 28))
                if len(faces) > 0:
                    return tuple(int(v) for v in max(faces, key=lambda b: b[2] * b[3]))
        return None

    def _warp_region_vertical(self, frame, cx, cy, rx, ry, shift_y):
        x0, x1 = max(0, cx - rx), min(self.w, cx + rx)
        y0, y1 = max(0, cy - ry), min(self.h, cy + ry)
        if x1 <= x0 + 4 or y1 <= y0 + 4 or abs(shift_y) < 0.3:
            return

        patch = frame[y0:y1, x0:x1].astype(np.float32)
        ph, pw = patch.shape[:2]
        yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float32)

        nx = (xx - pw * 0.5) / max(1.0, pw * 0.5)
        ny = (yy - ph * 0.5) / max(1.0, ph * 0.5)
        weight = np.exp(-2.8 * (nx * nx + ny * ny))

        map_y = np.clip(yy - shift_y * weight, 0, ph - 1)
        warped = cv2.remap(patch, xx, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        frame[y0:y1, x0:x1] = warped.astype(np.uint8)

    def render_animated_character(self, t, speak_energy, is_narrator=False):
        frame = self.base.copy()
        blink_cycle = t % 3.4
        blink = np.sin(((blink_cycle - 3.05) / 0.14) * np.pi) if 3.05 <= blink_cycle <= 3.19 else 0.0
        mouth_open = 0.0 if is_narrator else min(1.0, speak_energy * 2.6)

        if self.landmarks is not None:
            pts = self.landmarks
            lip_top, lip_bot, chin = pts[13], pts[14], pts[152]
            face_h = max(16, int(np.linalg.norm(pts[10] - chin)))
            face_w = max(16, int(np.linalg.norm(pts[234] - pts[454])))

            if blink > 0.05:
                for eye_idx in (159, 386):
                    ex, ey = pts[eye_idx]
                    self._warp_region_vertical(frame, ex, ey, int(face_w * 0.11), int(face_h * 0.06), blink * face_h * 0.032)

            if mouth_open > 0.06:
                mx, my = int((lip_top[0] + lip_bot[0]) // 2), int(lip_bot[1])
                jaw_drop = mouth_open * face_h * 0.055
                self._warp_region_vertical(frame, mx, my + int(face_h * 0.04), int(face_w * 0.24), int(face_h * 0.14), jaw_drop)
                cavity_h = max(1, int(jaw_drop * 0.50))
                cavity_w = max(3, int(face_w * 0.10))
                cv2.ellipse(frame, (mx, int(lip_top[1]) + cavity_h), (cavity_w, cavity_h), 0, 0, 360, (28, 16, 18), -1)

            center = (int(pts[1][0]), int(pts[1][1]))
        elif self.face_box is not None:
            fx, fy, fw, fh = self.face_box
            if blink > 0.05:
                for rx_ratio in (0.33, 0.67):
                    self._warp_region_vertical(frame, int(fx + fw * rx_ratio), int(fy + fh * 0.36), int(fw * 0.12), int(fh * 0.07), blink * fh * 0.04)
            if mouth_open > 0.06:
                mx, my = int(fx + fw * 0.50), int(fy + fh * 0.76)
                drop = mouth_open * fh * 0.060
                self._warp_region_vertical(frame, mx, my, int(fw * 0.20), int(fh * 0.12), drop)
                cv2.ellipse(frame, (mx, my), (max(3, int(fw * 0.09)), max(1, int(drop * 0.50))), 0, 0, 360, (28, 16, 18), -1)
            center = (fx + fw // 2, fy + fh // 2)
        else:
            # If face is too small in a wide shot, never draw an artificial oval—use subtle breathing & head-bob only
            center = (self.w // 2, int(self.h * 0.35))

        tilt_angle = (speak_energy * 1.1 * np.sin(2 * np.pi * 2.1 * t)) + (0.30 * np.sin(2 * np.pi * 0.35 * t))
        rot_mat = cv2.getRotationMatrix2D(center, tilt_angle, 1.012)
        return cv2.warpAffine(frame, rot_mat, (self.w, self.h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
