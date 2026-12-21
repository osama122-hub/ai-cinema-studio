import base64
import time
import urllib.parse
from io import BytesIO
import cv2
import numpy as np
import requests
from PIL import Image, ImageFilter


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


def generate_free_scene_plate(prompt_text, width, height, seed=42):
    """Generates a free, keyless cinematic scene background matching the script."""
    clean_prompt = f"{prompt_text}. Cinematic film background, natural lighting, shallow depth of field, no text, no watermarks."
    encoded = urllib.parse.quote(clean_prompt[:900])
    url = f"https://pollinations.ai{encoded}?width={width}&height={height}&seed={seed}&nologo=true"
    try:
        resp = requests.get(url, timeout=45)
        if resp.status_code == 200 and len(resp.content) > 5000:
            return Image.open(BytesIO(resp.content)).convert("RGB").resize((width, height), Image.Resampling.LANCZOS), "Pollinations Free Cinema"
    except Exception:
        pass

    # Fallback: AI Horde Anonymous Free GPU
    headers = {"apikey": "0000000000", "Client-Agent": "AICinemaStudio:1.0:cloud"}
    hw, hh = (512, 576) if height > width else (576, 512)
    payload = {"prompt": clean_prompt[:900], "params": {"width": hw, "height": hh, "steps": 18, "n": 1}, "nsfw": False, "r2": True}
    sub = requests.post("https://aihorde.net", json=payload, headers=headers, timeout=25)
    if sub.status_code == 202:
        job_id = sub.json()["id"]
        for _ in range(30):
            time.sleep(3)
            chk = requests.get(f"https://aihorde.net{job_id}", headers=headers, timeout=20).json()
            if chk.get("done"):
                res = requests.get(f"https://aihorde.net{job_id}", headers=headers, timeout=25).json()
                gens = res.get("generations", [])
                if gens and gens[0].get("img"):
                    raw = requests.get(gens[0]["img"], timeout=30).content
                    return Image.open(BytesIO(raw)).convert("RGB").resize((width, height), Image.Resampling.LANCZOS), "AI Horde Free GPU"
                break
    raise RuntimeError("Could not fetch free scene background.")


def compose_character_into_scene(char_cutout_rgba, bg_pil, width, height, shot_type="Medium Shot"):
    """Places the natural character cutout into the scene with cinematic depth blur & contact shadow."""
    bg = bg_pil.convert("RGBA").resize((width, height), Image.Resampling.LANCZOS)
    if char_cutout_rgba is None:
        return bg.convert("RGB")

    # Apply subtle lens depth-of-field blur to background so foreground character pops naturally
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
