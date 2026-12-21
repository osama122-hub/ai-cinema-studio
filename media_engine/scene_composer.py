import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

CHARACTER_PRESETS = {
    "Young Man (Casual Olive Jacket)": {
        "gender": "male",
        "skin": (224, 178, 142),
        "hair": (32, 26, 24),
        "shirt": (76, 98, 68),
        "pants": (44, 52, 64),
        "beard": True,
    },
    "Young Woman (Denim & Warm Scarf)": {
        "gender": "female",
        "skin": (232, 188, 154),
        "hair": (38, 26, 22),
        "shirt": (66, 108, 152),
        "pants": (42, 56, 78),
        "beard": False,
    },
    "Tech Founder (Navy Blazer)": {
        "gender": "male",
        "skin": (218, 170, 134),
        "hair": (28, 24, 22),
        "shirt": (42, 58, 88),
        "pants": (34, 38, 46),
        "beard": False,
    },
    "Creative Lead (Coral Top)": {
        "gender": "female",
        "skin": (228, 182, 148),
        "hair": (48, 30, 24),
        "shirt": (214, 88, 76),
        "pants": (44, 48, 58),
        "beard": False,
    },
    "Wise Mentor (Warm Shawl & Beard)": {
        "gender": "male",
        "skin": (212, 166, 132),
        "hair": (185, 188, 194),
        "shirt": (124, 86, 56),
        "pants": (54, 46, 40),
        "beard": True,
    },
}

def extract_character_cutout(pil_img):
    """Isolates uploaded 2D character avatar cleanly."""
    rgba = pil_img.convert("RGBA")
    alpha_arr = np.asarray(rgba)[:, :, 3]
    if np.min(alpha_arr) < 200 and np.mean(alpha_arr < 240) > 0.08:
        bbox = rgba.getbbox()
        return rgba.crop(bbox) if bbox else rgba
    return rgba

def paint_2d_background(prompt_text, width, height, seed=42):
    """Draws a crisp, vibrant 2D illustrated animated background matching the story scene."""
    p = (prompt_text or "").lower()
    rng = np.random.default_rng(seed)

    if any(k in p for k in ("rain", "monsoon", "night", "dark", "street", "storm")):
        mode = "night_rain"
        sky_top, sky_bot = np.array([18, 30, 54], dtype=np.float32), np.array([38, 62, 96], dtype=np.float32)
    elif any(k in p for k in ("sunrise", "dawn", "morning", "golden", "hopeful", "terrace")):
        mode = "golden"
        sky_top, sky_bot = np.array([82, 118, 178], dtype=np.float32), np.array([252, 176, 92], dtype=np.float32)
    elif any(k in p for k in ("office", "laptop", "screen", "desk", "startup", "lab", "workshop")):
        mode = "office"
        sky_top, sky_bot = np.array([42, 54, 74], dtype=np.float32), np.array([78, 96, 122], dtype=np.float32)
    else:
        mode = "cafe"
        sky_top, sky_bot = np.array([88, 54, 42], dtype=np.float32), np.array([168, 108, 64], dtype=np.float32)

    y_grad = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
    bg = Image.fromarray(np.broadcast_to(sky_top * (1.0 - y_grad) + sky_bot * y_grad, (height, width, 3)).astype(np.uint8).copy(), "RGB")
    draw = ImageDraw.Draw(bg, "RGBA")

    if mode in ("night_rain", "golden"):
        # 2D Illustrated City Skyline & Street
        x = 0
        while x < width:
            bw = int(rng.integers(int(width * 0.14), int(width * 0.25)))
            bh = int(rng.integers(int(height * 0.24), int(height * 0.48)))
            y0 = int(height * 0.74) - bh
            b_col = (22, 34, 56, 255) if mode == "night_rain" else (78, 62, 88, 255)
            draw.rectangle([(x, y0), (x + bw, int(height * 0.74))], fill=b_col, outline=(12, 18, 30, 255), width=2)
            for wy in range(y0 + 16, int(height * 0.70), 24):
                for wx in range(x + 12, x + bw - 16, 20):
                    if rng.random() > 0.38:
                        w_col = (255, 212, 102, 210) if mode == "night_rain" else (255, 240, 175, 190)
                        draw.rectangle([(wx, wy), (wx + 10, wy + 14)], fill=w_col)
            x += bw + 4

        # Street & glowing 2D streetlamp
        draw.rectangle([(0, int(height * 0.74)), (width, height)], fill=(28, 34, 44, 255))
        draw.line([(0, int(height * 0.74)), (width, int(height * 0.74))], fill=(90, 110, 140, 255), width=3)
        lx = int(width * 0.16)
        draw.rectangle([(lx - 3, int(height * 0.36)), (lx + 3, int(height * 0.76))], fill=(20, 24, 32, 255))
        draw.ellipse([(lx - 45, int(height * 0.31)), (lx + 45, int(height * 0.41))], fill=(255, 220, 120, 55))
        draw.ellipse([(lx - 12, int(height * 0.34)), (lx + 12, int(height * 0.38))], fill=(255, 242, 180, 240))

        if mode == "night_rain":
            for _ in range(110):
                rx = int(rng.integers(0, width))
                ry = int(rng.integers(0, int(height * 0.76)))
                draw.line([(rx, ry), (rx - 8, ry + 28)], fill=(190, 225, 255, 95), width=2)

    elif mode == "office":
        # 2D Modern Startup Office with Window, Bookshelf & Glowing Monitor
        draw.rectangle([(int(width * 0.10), int(height * 0.14)), (int(width * 0.90), int(height * 0.56))],
                       fill=(26, 42, 68, 255), outline=(34, 40, 52, 255), width=6)
        draw.line([(width // 2, int(height * 0.14)), (width // 2, int(height * 0.56))], fill=(34, 40, 52, 255), width=5)
        # Rain outside window
        for _ in range(45):
            rx = int(rng.integers(int(width * 0.12), int(width * 0.88)))
            ry = int(rng.integers(int(height * 0.16), int(height * 0.54)))
            draw.line([(rx, ry), (rx - 5, ry + 18)], fill=(170, 210, 250, 90), width=1)
        # Wooden Desk & Glowing Laptop
        draw.rectangle([(0, int(height * 0.74)), (width, height)], fill=(112, 74, 48, 255), outline=(62, 38, 24, 255), width=3)
        mx = int(width * 0.72)
        my = int(height * 0.63)
        draw.rectangle([(mx - 42, my), (mx + 42, my + 52)], fill=(30, 36, 46, 255), outline=(18, 22, 28, 255), width=2)
        draw.rectangle([(mx - 36, my + 5), (mx + 36, my + 44)], fill=(110, 195, 255, 230))
        draw.rectangle([(mx - 52, my + 52), (mx + 52, my + 58)], fill=(54, 62, 74, 255))

    else:
        # 2D Warm Cozy Cafe with Hanging Pendant Lamps & Wooden Table
        for idx_w, wx in enumerate((0.18, 0.52)):
            x0, x1 = int(width * wx), int(width * (wx + 0.30))
            draw.rectangle([(x0, int(height * 0.15)), (x1, int(height * 0.58))],
                           fill=(36, 48, 72, 255), outline=(58, 36, 26, 255), width=6)
        for lx_r in (0.30, 0.70):
            lx = int(width * lx_r)
            draw.line([(lx, 0), (lx, int(height * 0.16))], fill=(35, 25, 20, 255), width=3)
            draw.polygon([(lx - 26, int(height * 0.20)), (lx + 26, int(height * 0.20)), (lx + 12, int(height * 0.15)), (lx - 12, int(height * 0.15))],
                         fill=(235, 165, 65, 255), outline=(45, 30, 20, 255))
            draw.ellipse([(lx - 55, int(height * 0.18)), (lx + 55, int(height * 0.32))], fill=(255, 215, 120, 45))
        draw.rectangle([(0, int(height * 0.75)), (width, height)], fill=(124, 78, 48, 255), outline=(66, 40, 24, 255), width=3)

    return bg

def draw_2d_animated_character(
    canvas_rgba,
    cx,
    bottom_y,
    scale_h,
    preset_name="Young Man (Casual Olive Jacket)",
    mouth_state=0,
    blink=False,
    emotion="neutral",
    gesture_phase=0.0,
    facing="front",
):
    """
    Draws an expressive 2D cel-shaded animated character with:
    - Real animated mouth shapes (0=closed smile, 1=half open, 2=wide open 'O'/'A')
    - Blinking eyes & expressive eyebrows
    - Animated hand/arm gesture during speech
    """
    cfg = CHARACTER_PRESETS.get(preset_name, next(iter(CHARACTER_PRESETS.values())))
    draw = ImageDraw.Draw(canvas_rgba, "RGBA")
    outline = (26, 22, 24, 255)
    skin = cfg["skin"] + (255,)
    hair = cfg["hair"] + (255,)
    shirt = cfg["shirt"] + (255,)
    pants = cfg["pants"] + (255,)

    h = int(scale_h)
    head_r = max(24, int(h * 0.135))
    neck_w = int(head_r * 0.52)
    neck_h = int(head_r * 0.45)
    torso_w = int(head_r * 2.15)
    torso_h = int(h * 0.36)

    head_cy = bottom_y - h + head_r + int(h * 0.05)
    neck_top = head_cy + int(head_r * 0.82)
    torso_top = neck_top + neck_h - 4
    torso_bot = torso_top + torso_h

    # 1. Back hair (for female characters)
    if cfg["gender"] == "female":
        draw.rounded_rectangle(
            [(cx - int(head_r * 1.18), head_cy - int(head_r * 0.6)),
             (cx + int(head_r * 1.18), torso_top + int(torso_h * 0.45))],
            radius=int(head_r * 0.65),
            fill=hair,
            outline=outline,
            width=3,
        )

    # 2. Legs / Pants
    leg_w = int(torso_w * 0.42)
    draw.rounded_rectangle([(cx - torso_w // 2 + 4, torso_bot - 8), (cx - 3, bottom_y)], radius=10, fill=pants, outline=outline, width=3)
    draw.rounded_rectangle([(cx + 3, torso_bot - 8), (cx + torso_w // 2 - 4, bottom_y)], radius=10, fill=pants, outline=outline, width=3)

    # 3. Torso / Jacket / Top
    draw.rounded_rectangle(
        [(cx - torso_w // 2, torso_top), (cx + torso_w // 2, torso_bot)],
        radius=int(head_r * 0.45),
        fill=shirt,
        outline=outline,
        width=3,
    )
    # Inner white tee V-neck accent
    draw.polygon(
        [(cx - int(neck_w * 0.65), torso_top), (cx + int(neck_w * 0.65), torso_top), (cx, torso_top + int(torso_h * 0.36))],
        fill=(245, 245, 248, 255),
        outline=outline,
    )

    # 4. Animated Arms & Expressive Hand Gesture
    arm_w = int(head_r * 0.46)
    gest_lift = int(np.sin(gesture_phase) * head_r * 0.38) if mouth_state > 0 else 0
    # Left arm (resting or subtle sway)
    draw.rounded_rectangle(
        [(cx - torso_w // 2 - arm_w + 6, torso_top + 8), (cx - torso_w // 2 + 8, torso_bot - 8)],
        radius=12,
        fill=shirt,
        outline=outline,
        width=3,
    )
    # Right arm (gestures upward when speaking)
    r_hand_y = torso_bot - 10 - max(0, gest_lift)
    draw.rounded_rectangle(
        [(cx + torso_w // 2 - 8, torso_top + 8), (cx + torso_w // 2 + arm_w - 6, r_hand_y)],
        radius=12,
        fill=shirt,
        outline=outline,
        width=3,
    )
    draw.ellipse(
