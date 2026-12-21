import time
import urllib.parse
from io import BytesIO
import cv2
import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFilter


def extract_natural_character_cutout(pil_img):
    """Isolates uploaded character photo cleanly in <150ms without external APIs."""
    rgba = pil_img.convert("RGBA")
    alpha_arr = np.asarray(rgba)[:, :, 3]
    if np.min(alpha_arr) < 200 and np.mean(alpha_arr < 240) > 0.08:
        bbox = rgba.getbbox()
        return rgba.crop(bbox) if bbox else rgba

    rgb = np.asarray(rgba.convert("RGB"))
    h, w = rgb.shape[:2]
    scale = min(1.0, 512.0 / max(h, w))
    sw, sh = max(32, int(w * scale)), max(32, int(h * scale))
    small = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)

    mask = np.zeros((sh, sw), np.uint8)
    rect = (max(2, int(sw * 0.05)), max(2, int(sh * 0.02)), max(10, int(sw * 0.90)), max(10, int(sh * 0.96)))
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)

    try:
        cv2.grabCut(small, mask, rect, bgd, fgd, 5, cv2.GC_INIT_WITH_RECT)
        fg_mask = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        fg_mask = cv2.GaussianBlur(fg_mask, (5, 5), 0)
        full_mask = cv2.resize(fg_mask, (w, h), interpolation=cv2.INTER_LINEAR)
        if np.mean(full_mask > 128) < 0.08:
            return rgba
        out = Image.fromarray(np.dstack([rgb, full_mask]), "RGBA")
        bbox = out.getbbox()
        return out.crop(bbox) if bbox else out
    except Exception:
        return rgba


def _render_procedural_cinema_plate(prompt_text, width, height, seed=42):
    """100% deterministic local cinematic scene painter when online image servers are busy."""
    p = (prompt_text or "").lower()
    if any(k in p for k in ("rain", "monsoon", "night", "dark", "storm")):
        top_c = np.array([22, 34, 52], dtype=np.float32)
        bot_c = np.array([10, 15, 24], dtype=np.float32)
        bokeh_c = (110, 185, 235)
        is_rain = True
    elif any(k in p for k in ("workshop", "garage", "golden", "warm", "tea", "lamp", "light")):
        top_c = np.array([165, 98, 46], dtype=np.float32)
        bot_c = np.array([34, 24, 28], dtype=np.float32)
        bokeh_c = (255, 205, 115)
        is_rain = False
    else:
        top_c = np.array([68, 92, 118], dtype=np.float32)
        bot_c = np.array([24, 30, 42], dtype=np.float32)
        bokeh_c = (220, 210, 185)
        is_rain = False

    y_grad = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
    grad = top_c * (1.0 - y_grad) + bot_c * y_grad
    bg = Image.fromarray(np.broadcast_to(grad, (height, width, 3)).astype(np.uint8).copy(), "RGB")

    draw = ImageDraw.Draw(bg, "RGBA")
    rng = np.random.default_rng(seed)

    # Architectural window / interior depth panes
    for i in range(3):
        wx0 = int(width * (0.12 + i * 0.28))
        wx1 = wx0 + int(width * 0.20)
        wy0 = int(height * 0.14)
        wy1 = int(height * 0.62)
        draw.rectangle([(wx0, wy0), (wx1, wy1)], fill=(bokeh_c[0], bokeh_c[1], bokeh_c[2], 24), outline=(255, 255, 255, 28), width=2)

    # Warm cinematic bokeh lights
    for _ in range(14):
        cx = int(rng.integers(0, width))
        cy = int(rng.integers(0, int(height * 0.72)))
        rad = int(rng.integers(int(width * 0.04), int(width * 0.16)))
        alpha = int(rng.integers(18, 45))
        draw.ellipse([(cx - rad, cy - rad), (cx + rad, cy + rad)], fill=(bokeh_c[0], bokeh_c[1], bokeh_c[2], alpha))

    # Monsoon rain streaks if story scene mentions rain/monsoon
    if is_rain:
        for _ in range(90):
            rx = int(rng.integers(0, width))
            ry = int(rng.integers(0, int(height * 0.75)))
            rlen = int(rng.integers(18, 42))
            draw.line([(rx, ry), (rx - 6, ry + rlen)], fill=(195, 220, 245, 55), width=1)

    # Foreground floor / table surface plane
    horizon_y = int(height * 0.75)
    draw.rectangle([(0, horizon_y), (width, height)], fill=(14, 16, 22, 130))
    return bg.filter(ImageFilter.GaussianBlur(radius=2.5))


def generate_free_scene_plate(prompt_text, width, height, seed=42):
    """Generates a free scene background online, with instant local cinema fallback so rendering never fails."""
    clean_prompt = f"{prompt_text}. Cinematic film background, natural lighting, shallow depth of field, no text, no watermarks."
    encoded = urllib.parse.quote(clean_prompt[:900])
    url = f"https://pollinations.ai{encoded}?width={width}&height={height}&seed={seed}&nologo=true"
    try:
        resp = requests.get(url, timeout=25)
        if resp.status_code == 200 and len(resp.content) > 5000:
            img = Image.open(BytesIO(resp.content)).convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
            if float(np.std(np.asarray(img))) > 10.0:
                return img, "Pollinations Cinema"
    except Exception:
        pass

    try:
        headers = {"apikey": "0000000000", "Client-Agent": "AICinemaStudio:1.0:cloud"}
        hw, hh = (512, 576) if height > width else (576, 512)
        payload = {"prompt": clean_prompt[:900], "params": {"width": hw, "height": hh, "steps": 16, "n": 1}, "nsfw": False, "r2": True}
        sub = requests.post("https://aihorde.net", json=payload, headers=headers, timeout=15)
        if sub.status_code == 202:
            job_id = sub.json()["id"]
            for _ in range(12):
                time.sleep(2.5)
                chk = requests.get(f"https://aihorde.net{job_id}", headers=headers, timeout=15).json()
                if chk.get("done"):
                    res = requests.get(f"https://aihorde.net{job_id}", headers=headers, timeout=15).json()
                    gens = res.get("generations", [])
                    if gens and gens[0].get("img"):
                        raw = requests.get(gens[0]["img"], timeout=20).content
                        img = Image.open(BytesIO(raw)).convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
                        return img, "AI Horde Free GPU"
                    break
    except Exception:
        pass

    return _render_procedural_cinema_plate(prompt_text, width, height, seed=seed), "Local Cinema Stage"


def compose_character_into_scene(char_cutout_rgba, bg_pil, width, height, shot_type="Medium Shot"):
    """Places the natural character cutout into the scene with cinematic depth blur & contact shadow."""
    bg = bg_pil.convert("RGBA").resize((width, height), Image.Resampling.LANCZOS)
    if char_cutout_rgba is None:
        return bg.convert("RGB")

    bg = bg.filter(ImageFilter.GaussianBlur(radius=1.8))

    scale_map = {
        "Wide Establishing": 0.58,
        "Medium Shot": 0.76,
        "Over-the-Shoulder": 0.82,
        "Close-Up": 0.95,
    }
    target_h = int(height * scale_map.get(shot_type, 0.76))
    cw, ch = char_cutout_rgba.size
    ratio = target_h / max(1, ch)
    new_w, new_h = max(1, int(cw * ratio)), max(1, int(ch * ratio))
    char_resized = char_cutout_rgba.resize((new_w, new_h), Image.Resampling.LANCZOS)

    alpha = char_resized.split()[3]
    shadow = Image.new("RGBA", (new_w, new_h), (0, 0, 0, 120))
    shadow.putalpha(alpha.point(lambda p: int(p * 0.45)))
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=10))

    x_pos = (width - new_w) // 2
    y_pos = height - new_h + (int(new_h * 0.12) if "Close" in shot_type else 0)

    bg.paste(shadow, (x_pos + 8, y_pos + 10), shadow)
    bg.paste(char_resized, (x_pos, y_pos), char_resized)
    return bg.convert("RGB")
