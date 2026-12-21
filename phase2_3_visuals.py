import urllib.parse
from io import BytesIO
import cv2
import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFilter

def extract_natural_character_cutout(pil_img):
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
    p = (prompt_text or "").lower()
    if any(k in p for k in ("rain", "monsoon", "night", "dark", "storm", "street")):
        top_c = np.array([22, 34, 52], dtype=np.float32)
        bot_c = np.array([10, 15, 24], dtype=np.float32)
        bokeh_c = (110, 185, 235)
        is_rain = True
    elif any(k in p for k in ("sunrise", "dawn", "morning", "golden", "hopeful", "terrace")):
        top_c = np.array([235, 145, 72], dtype=np.float32)
        bot_c = np.array([58, 42, 68], dtype=np.float32)
        bokeh_c = (255, 225, 155)
        is_rain = False
    elif any(k in p for k in ("workshop", "cafe", "office", "warm", "lamp", "studio", "desk")):
        top_c = np.array([155, 94, 48], dtype=np.float32)
        bot_c = np.array([32, 24, 30], dtype=np.float32)
        bokeh_c = (255, 205, 115)
        is_rain = False
    else:
        top_c = np.array([64, 88, 116], dtype=np.float32)
        bot_c = np.array([22, 28, 40], dtype=np.float32)
        bokeh_c = (220, 210, 185)
        is_rain = False

    y_grad = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
    grad = top_c * (1.0 - y_grad) + bot_c * y_grad
    bg = Image.fromarray(np.broadcast_to(grad, (height, width, 3)).astype(np.uint8).copy(), "RGB")

    draw = ImageDraw.Draw(bg, "RGBA")
    rng = np.random.default_rng(seed)

    for i in range(3):
        wx0 = int(width * (0.12 + i * 0.28))
        wx1 = wx0 + int(width * 0.20)
        wy0 = int(height * 0.14)
        wy1 = int(height * 0.62)
        draw.rectangle([(wx0, wy0), (wx1, wy1)], fill=(bokeh_c[0], bokeh_c[1], bokeh_c[2], 24), outline=(255, 255, 255, 28), width=2)

    for _ in range(14):
        cx = int(rng.integers(0, width))
        cy = int(rng.integers(0, int(height * 0.72)))
        rad = int(rng.integers(int(width * 0.04), int(width * 0.16)))
        alpha = int(rng.integers(18, 45))
        draw.ellipse([(cx - rad, cy - rad), (cx + rad, cy + rad)], fill=(bokeh_c[0], bokeh_c[1], bokeh_c[2], alpha))

    if is_rain:
        for _ in range(90):
            rx = int(rng.integers(0, width))
            ry = int(rng.integers(0, int(height * 0.75)))
            rlen = int(rng.integers(18, 42))
            draw.line([(rx, ry), (rx - 6, ry + rlen)], fill=(195, 220, 245, 55), width=1)

    horizon_y = int(height * 0.75)
    draw.rectangle([(0, horizon_y), (width, height)], fill=(14, 16, 22, 130))
    return bg.filter(ImageFilter.GaussianBlur(radius=2.0))

def generate_scene_image(visual_prompt, char_cutout_rgba, co_star_cutout_rgba, width, height, shot_type="Medium Shot", seed=42):
    """Creates a complete scene image (background + character framing) inside the portal."""
    clean_prompt = f"{visual_prompt}. Scenic background only, no people, cinematic lighting, shallow depth of field, no text."
    encoded = urllib.parse.quote(clean_prompt[:850])
    url = f"https://pollinations.ai{encoded}?width={width}&height={height}&seed={seed}&nologo=true"

    bg_pil = None
    try:
        resp = requests.get(url, timeout=22)
        if resp.status_code == 200 and len(resp.content) > 5000:
            cand = Image.open(BytesIO(resp.content)).convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
            if float(np.std(np.asarray(cand))) > 10.0:
                bg_pil = cand
    except Exception:
        pass

    if bg_pil is None:
        bg_pil = _render_procedural_cinema_plate(visual_prompt, width, height, seed=seed)

    bg = bg_pil.convert("RGBA").filter(ImageFilter.GaussianBlur(radius=1.2))
    if char_cutout_rgba is None:
        return bg.convert("RGB")

    def _prep_char(cutout, crop_ratio, target_h_ratio, max_w_ratio=0.72):
        cw, ch = cutout.size
        part = cutout.crop((0, 0, cw, max(32, int(ch * crop_ratio)))) if crop_ratio < 1.0 else cutout
        pw, ph = part.size
        th = int(height * target_h_ratio)
        ratio = th / max(1, ph)
        nw, nh = max(1, int(pw * ratio)), max(1, int(ph * ratio))
        # Clamp width so character head/shoulders never overflow frame edges
        max_w = int(width * max_w_ratio)
        if nw > max_w:
            scale_down = max_w / float(nw)
            nw, nh = max_w, max(1, int(nh * scale_down))
        resized = part.resize((nw, nh), Image.Resampling.LANCZOS)
        alpha = resized.split()[3]
        shadow = Image.new("RGBA", (nw, nh), (0, 0, 0, 115))
        shadow.putalpha(alpha.point(lambda p: int(p * 0.40)))
        shadow = shadow.filter(ImageFilter.GaussianBlur(radius=8))
        return resized, shadow

    if shot_type == "Two-Shot" and co_star_cutout_rgba is not None:
        lead_img, lead_sh = _prep_char(char_cutout_rgba, 0.72, 0.68, max_w_ratio=0.46)
        co_img, co_sh = _prep_char(co_star_cutout_rgba, 0.72, 0.66, max_w_ratio=0.46)

        lx = max(8, int(width * 0.27) - lead_img.width // 2)
        ly = height - lead_img.height
        rx = min(width - co_img.width - 8, int(width * 0.73) - co_img.width // 2)
        ry = height - co_img.height

        bg.paste(co_sh, (rx + 6, ry + 8), co_sh)
        bg.paste(co_img, (rx, ry), co_img)
        bg.paste(lead_sh, (lx + 6, ly + 8), lead_sh)
        bg.paste(lead_img, (lx, ly), lead_img)
        return bg.convert("RGB")

    if "Close" in shot_type:
        # Clean chest-and-head portrait with generous headroom (never zoomed into eyes)
        char_resized, shadow = _prep_char(char_cutout_rgba, 0.56, 0.70, max_w_ratio=0.68)
    elif "Medium" in shot_type:
        char_resized, shadow = _prep_char(char_cutout_rgba, 0.72, 0.74, max_w_ratio=0.68)
    else:
        char_resized, shadow = _prep_char(char_cutout_rgba, 1.0, 0.66, max_w_ratio=0.65)

    x_pos = (width - char_resized.width) // 2
    y_pos = height - char_resized.height
    bg.paste(shadow, (x_pos + 6, y_pos + 8), shadow)
    bg.paste(char_resized, (x_pos, y_pos), char_resized)
    return bg.convert("RGB")
