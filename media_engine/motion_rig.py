import cv2
import numpy as np

class ParallaxActorRig:
    """
    2.5D Parallax Camera + Facial Mesh Rig.
    Moves background at 0.45x camera speed and foreground actor at 1.0x speed
    while warping lip/eyelid pixels smoothly without drawing artificial shapes.
    """

    def __init__(self, bg_rgb_arr, fg_rgba_arr):
        self.bg = bg_rgb_arr.copy()
        self.fg_rgb = fg_rgba_arr[:, :, :3].copy()
        self.fg_alpha = fg_rgba_arr[:, :, 3].astype(np.float32) / 255.0
        self.h, self.w = self.bg.shape[:2]
        self.has_actor = float(np.max(self.fg_alpha)) > 0.05
        self.landmarks = self._detect_mediapipe_landmarks() if self.has_actor else None
        self.face_box = self._detect_haar_face() if (self.has_actor and self.landmarks is None) else None

    def _detect_mediapipe_landmarks(self):
        try:
            import mediapipe as mp
            with mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.35,
            ) as fm:
                res = fm.process(self.fg_rgb)
                if res.multi_face_landmarks:
                    pts = res.multi_face_landmarks[0].landmark
                    return np.array([(int(p.x * self.w), int(p.y * self.h)) for p in pts], dtype=np.int32)
        except Exception:
            pass
        return None

    def _detect_haar_face(self):
        gray = cv2.cvtColor(self.fg_rgb, cv2.COLOR_RGB2GRAY)
        for cascade in ("haarcascade_frontalface_default.xml", "haarcascade_frontalface_alt2.xml"):
            clf = cv2.CascadeClassifier(cv2.data.haarcascades + cascade)
            if not clf.empty():
                faces = clf.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=4, minSize=(36, 36))
                valid = [f for f in faces if f[1] < int(self.h * 0.60)]
                if valid:
                    return tuple(int(v) for v in max(valid, key=lambda b: b[2] * b[3]))
        return None

    def _warp_patch_y(self, img_arr, cx, cy, rx, ry, shift_y):
        x0, x1 = max(0, cx - rx), min(self.w, cx + rx)
        y0, y1 = max(0, cy - ry), min(self.h, cy + ry)
        if x1 <= x0 + 4 or y1 <= y0 + 4 or abs(shift_y) < 0.3:
            return

        patch = img_arr[y0:y1, x0:x1].astype(np.float32)
        ph, pw = patch.shape[:2]
        yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float32)

        nx = (xx - pw * 0.5) / max(1.0, pw * 0.5)
        ny = (yy - ph * 0.5) / max(1.0, ph * 0.5)
        weight = np.exp(-2.8 * (nx * nx + ny * ny))

        map_y = np.clip(yy - shift_y * weight, 0, ph - 1)
        warped = cv2.remap(patch, xx, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        img_arr[y0:y1, x0:x1] = warped.astype(np.uint8)

    def _zoom_pan_layer(self, arr, scale, p, move):
        cw, ch = max(1, int(self.w / scale)), max(1, int(self.h / scale))
        max_x, max_y = max(0, self.w - cw), max(0, self.h - ch)
        if move == "pan_left":
            x1, y1 = int(max_x * (1.0 - p)), max_y // 2
        elif move == "pan_right":
            x1, y1 = int(max_x * p), max_y // 2
        else:
            x1, y1 = max_x // 2, max_y // 2
        cropped = arr[y1:y1 + ch, x1:x1 + cw]
        return cv2.resize(cropped, (self.w, self.h), interpolation=cv2.INTER_LINEAR)

    def render_frame(self, t, progress, speak_energy, move="zoom_in", is_narrator=False):
        bg_scale = (1.0 + 0.04 * progress) if move in ("zoom_in", "pan_left", "pan_right") else (1.04 - 0.04 * progress)
        bg_frame = self._zoom_pan_layer(self.bg, bg_scale, progress, move)

        if not self.has_actor:
            return bg_frame

        fg_rgb = self.fg_rgb.copy()
        fg_alpha = self.fg_alpha.copy()

        blink_cycle = t % 3.4
        blink = np.sin(((blink_cycle - 3.05) / 0.14) * np.pi) if 3.05 <= blink_cycle <= 3.19 else 0.0
        mouth_open = 0.0 if is_narrator else min(1.0, speak_energy * 2.8)

        if self.landmarks is not None:
            pts = self.landmarks
            lip_top, lip_bot, chin = pts[13], pts[14], pts[152]
            face_h = max(16, int(np.linalg.norm(pts[10] - chin)))
            face_w = max(16, int(np.linalg.norm(pts[234] - pts[454])))
            if blink > 0.05:
                for eye_idx in (159, 386):
                    self._warp_patch_y(fg_rgb, pts[eye_idx][0], pts[eye_idx][1], int(face_w * 0.11), int(face_h * 0.06), blink * face_h * 0.035)
            if mouth_open > 0.05:
                mx, my = int((lip_top[0] + lip_bot[0]) // 2), int(lip_bot[1])
                self._warp_patch_y(fg_rgb, mx, my + int(face_h * 0.03), int(face_w * 0.24), int(face_h * 0.15), mouth_open * face_h * 0.065)
            pivot = (int(pts[1][0]), int(pts[1][1]))
        elif self.face_box is not None:
            fx, fy, fw, fh = self.face_box
            if blink > 0.05:
                for rx_r in (0.33, 0.67):
                    self._warp_patch_y(fg_rgb, int(fx + fw * rx_r), int(fy + fh * 0.36), int(fw * 0.12), int(fh * 0.07), blink * fh * 0.04)
            if mouth_open > 0.05:
                self._warp_patch_y(fg_rgb, int(fx + fw * 0.50), int(fy + fh * 0.78), int(fw * 0.22), int(fh * 0.14), mouth_open * fh * 0.070)
            pivot = (fx + fw // 2, fy + fh // 2)
        else:
            pivot = (self.w // 2, int(self.h * 0.40))

        tilt = (speak_energy * 0.95 * np.sin(2 * np.pi * 2.1 * t)) + (0.25 * np.sin(2 * np.pi * 0.35 * t))
        rot_mat = cv2.getRotationMatrix2D(pivot, tilt, 1.008)
        fg_rgb = cv2.warpAffine(fg_rgb, rot_mat, (self.w, self.h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        fg_alpha = cv2.warpAffine(fg_alpha, rot_mat, (self.w, self.h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

        fg_scale = (1.0 + 0.09 * progress) if move in ("zoom_in", "pan_left", "pan_right") else (1.09 - 0.09 * progress)
        fg_rgb = self._zoom_pan_layer(fg_rgb, fg_scale, progress, move)
        fg_alpha = self._zoom_pan_layer(fg_alpha, fg_scale, progress, move)[:, :, None]

        comp = fg_rgb.astype(np.float32) * fg_alpha + bg_frame.astype(np.float32) * (1.0 - fg_alpha)
        return np.clip(comp, 0, 255).astype(np.uint8)
