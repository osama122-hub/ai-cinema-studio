import time
import urllib.parse
from io import BytesIO
import cv2
import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFilter

def extract_character_cutout(pil_img):
    """Isolates uploaded character photo cleanly with feathered alpha edges."""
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

def _fetch_real_scene_background(prompt_text, width, height, seed=42):
    """Generates a detailed, realistic/illustrated background scene for each shot."""
    clean_p = f"{prompt_text}. Detailed cinematic film scenery, empty background with NO people and NO faces, rich lighting, depth of field, high detail, no text."
    encoded = urllib.parse.quote(clean_p[:850])

    # 1. Pollinations Flux Image Generator (Free, Keyless)
    for model_name in ("flux", "turbo"):
        url = f"https://pollinations.ai{encoded}?width={width}&height={height}&seed={seed}&model={model_name}&nologo=true"
        try:
            resp = requests.get(url, timeout=35)
            if resp.status_code == 200 and len(resp.content) > 8000:
                img = Image.open(BytesIO(resp.content)).convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
                if float(np.std(np.asarray(img))) > 14.0:
                    return img
        except Exception:
            pass

    # 2. AI Horde Free Community GPU Fallback
    try:
        headers = {"apikey": "0000000000", "Client-Agent": "AICinemaStudio:2.0:cloud"}
        hw, hh = (512, 640) if height > width else (640, 512)
        payload = {"prompt": clean_p[:850], "params": {"width": hw, "height": hh, "steps": 16, "n": 1}, "nsfw": False, "r2": True}
        sub = requests.post("https://aihorde.net", json=payload, headers=headers, timeout=15)
        if sub.status_code == 202:
            job_id = sub.json()["id"]
            for _ in range(14):
                time.sleep(2.5)
                chk = requests.get(f"https://aihorde.net{job_id}", headers=headers, timeout=15).json()
                if chk.get("done"):
                    res = requests.get(f"https://aihorde.net{job_id}", headers=headers, timeout=15).json()
                    gens = res.get("generations", [])
                    if gens and gens[0].get("img"):
                        raw = requests.get(gens[0]["img"], timeout=20).content
                        return Image.open(BytesIO(raw)).convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
                    break
    except Exception:
        pass

    return None

def _paint_fallback_25d(prompt_text, width, height, seed=42):
    p = (prompt_text or "").lower()
    rng = np.random.default_rng(seed)
    if any(k in p for k in ("rain", "monsoon", "night", "dark", "storm", "street")):
        sky_top, sky_bot = np.array([16, 26, 46], dtype=np.float32), np.array([32, 52, 78], dtype=np.float32)
        win_c = (255, 198, 92, 180)
    elif any(k in p for k in ("sunrise", "dawn", "morning", "golden", "hopeful")):
        sky_top, sky_bot = np.array([72, 96, 148], dtype=np.float32), np.array([248, 164, 88], dtype=np.float32)
        win_c = (255, 232, 150, 160)
    else:
        sky_top, sky_bot = np.array([58, 44, 42], dtype=np.float32), np.array([138, 88, 50], dtype=np.float32)
        win_c = (255, 210, 130, 150)

    y_grad = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
    bg = Image.fromarray(np.broadcast_to(sky_top * (1.0 - y_grad) + sky_bot * y_grad, (height, width, 3)).astype(np.uint8).copy(), "RGB")
    draw = ImageDraw.Draw(bg, "RGBA")
    x = 0
    while x < width:
        bw = int(rng.integers(int(width * 0.12), int(width * 0.24)))
        bh = int(rng.integers(int(height * 0.20), int(height * 0.45)))
        y0 = int(height * 0.78) - bh
        draw.rectangle([(x, y0), (x + bw, int(height * 0.78))], fill=(14, 20, 32, 255))
        for wy in range(y0 + 14, int(height * 0.74), 22):
            for wx in range(x + 10, x + bw - 14, 18):
                if rng.random() > 0.42:
                    draw.rectangle([(wx, wy), (wx + 8, wy + 12)], fill=win_c)
        x += bw + 6
    draw.rectangle([(0, int(height * 0.76)), (width, height)], fill=(12, 15, 22, 185))
    return bg.filter(ImageFilter.GaussianBlur(radius=1.4))

def build_scene_layers(
    visual_prompt,
    char_cutout_rgba,
    co_star_cutout_rgba,
    width,
    height,
    shot_type="Medium Shot",
    custom_bg_pil=None,
    seed=42,
):
    if custom_bg_pil is not None:
        bg_pil = custom_bg_pil.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
    else:
        bg_pil = _fetch_real_scene_background(visual_prompt, width, height, seed=seed)
        if bg_pil is None:
            bg_pil = _paint_fallback_25d(visual_prompt, width, height, seed=seed)

    # Slight lens depth blur so foreground real characters stand out naturally
    bg_pil = bg_pil.filter(ImageFilter.GaussianBlur(radius=1.0))
    fg_canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    if char_cutout_rgba is None:
        return bg_pil, fg_canvas

    def _prep_char(cutout, crop_ratio, target_h_ratio, max_w_ratio=0.66):
        cw, ch = cutout.size
        part = cutout.crop((0, 0, cw, max(32, int(ch * crop_ratio)))) if crop_ratio < 1.0 else cutout
        pw, ph = part.size
        th = int(height * target_h_ratio)
        ratio = th / max(1, ph)
        nw, nh = max(1, int(pw * ratio)), max(1, int(ph * ratio))
        max_w = int(width * max_w_ratio)
        if nw > max_w:
            s = max_w / float(nw)
            nw, nh = max_w, max(1, int(nh * s))
        resized = part.resize((nw, nh), Image.Resampling.LANCZOS)
        alpha = resized.split()[3]
        shadow = Image.new("RGBA", (nw, nh), (0, 0, 0, 125))
        shadow.putalpha(alpha.point(lambda p: int(p * 0.45)))
        shadow = shadow.filter(ImageFilter.GaussianBlur(radius=9))
        return resized, shadow

    if shot_type == "Two-Shot" and co_star_cutout_rgba is not None:
        lead_img, lead_sh = _prep_char(char_cutout_rgba, 0.72, 0.68, max_w_ratio=0.45)
        co_img, co_sh = _prep_char(co_star_cutout_rgba, 0.72, 0.66, max_w_ratio=0.45)

        lx = max(8, int(width * 0.27) - lead_img.width // 2)
        ly = height - lead_img.height
        rx = min(width - co_img.width - 8, int(width * 0.73) - co_img.width // 2)
        ry = height - co_img.height

        fg_canvas.paste(co_sh, (rx + 6, ry + 8), co_sh)
        fg_canvas.paste(co_img, (rx, ry), co_img)
        fg_canvas.paste(lead_sh, (lx + 6, ly + 8), lead_sh)
        fg_canvas.paste(lead_img, (lx, ly), lead_img)
        return bg_pil, fg_canvas

    if "Close" in shot_type:
        char_resized, shadow = _prep_char(char_cutout_rgba, 0.56, 0.70, max_w_ratio=0.66)
    elif "Medium" in shot_type:
        char_resized, shadow = _prep_char(char_cutout_rgba, 0.72, 0.74, max_w_ratio=0.66)
    else:
        char_resized, shadow = _prep_char(char_cutout_rgba, 1.0, 0.66, max_w_ratio=0.64)

    x_pos = (width - char_resized.width) // 2
    y_pos = height - char_resized.height
    fg_canvas.paste(shadow, (x_pos + 6, y_pos + 8), shadow)
    fg_canvas.paste(char_resized, (x_pos, y_pos), char_resized)
    return bg_pil, fg_canvas

def compose_preview_frame(bg_rgb_pil, fg_rgba_pil):
    out = bg_rgb_pil.convert("RGBA")
    out.alpha_composite(fg_rgba_pil)
    return out.convert("RGB")
