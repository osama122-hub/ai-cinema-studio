import cv2
import numpy as np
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

def _paint_25d_environment(prompt_text, width, height, seed=42):
    """Paints a multi-depth 2.5D illustrated/cinematic environment with buildings, windows & lighting."""
    p = (prompt_text or "").lower()
    rng = np.random.default_rng(seed)

    if any(k in p for k in ("rain", "monsoon", "night", "dark", "storm", "street")):
        sky_top = np.array([14, 24, 42], dtype=np.float32)
        sky_bot = np.array([28, 44, 68], dtype=np.float32)
        bldg_far = (18, 28, 46, 255)
        bldg_near = (12, 18, 30, 255)
        win_color = (255, 198, 92, 175)
        ambient_tint = (190, 215, 245)
        mode = "night_rain"
    elif any(k in p for k in ("sunrise", "dawn", "morning", "golden", "terrace", "hopeful")):
        sky_top = np.array([72, 96, 148], dtype=np.float32)
        sky_bot = np.array([248, 164, 88], dtype=np.float32)
        bldg_far = (86, 68, 94, 255)
        bldg_near = (46, 36, 56, 255)
        win_color = (255, 232, 150, 160)
        ambient_tint = (255, 225, 185)
        mode = "golden"
    else:
        sky_top = np.array([56, 44, 42], dtype=np.float32)
        sky_bot = np.array([128, 82, 48], dtype=np.float32)
        bldg_far = (42, 32, 30, 255)
        bldg_near = (28, 22, 22, 255)
        win_color = (255, 210, 130, 140)
        ambient_tint = (255, 235, 210)
        mode = "indoor"

    y_grad = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
    grad = sky_top * (1.0 - y_grad) + sky_bot * y_grad
    bg = Image.fromarray(np.broadcast_to(grad, (height, width, 3)).astype(np.uint8).copy(), "RGB")
    draw = ImageDraw.Draw(bg, "RGBA")

    if mode in ("night_rain", "golden"):
        x = 0
        while x < width:
            bw = int(rng.integers(int(width * 0.08), int(width * 0.18)))
            bh = int(rng.integers(int(height * 0.25), int(height * 0.52)))
            y0 = int(height * 0.76) - bh
            draw.rectangle([(x, y0), (x + bw, int(height * 0.76))], fill=bldg_far)
            x += bw - 4

        x = 0
        while x < width:
            bw = int(rng.integers(int(width * 0.12), int(width * 0.24)))
            bh = int(rng.integers(int(height * 0.18), int(height * 0.42)))
            y0 = int(height * 0.78) - bh
            draw.rectangle([(x, y0), (x + bw, int(height * 0.78))], fill=bldg_near)
            for wy in range(y0 + 14, int(height * 0.74), 22):
                for wx in range(x + 10, x + bw - 14, 18):
                    if rng.random() > 0.42:
                        draw.rectangle([(wx, wy), (wx + 8, wy + 12)], fill=win_color)
            x += bw + 6
    else:
        for i in range(3):
            wx0 = int(width * (0.10 + i * 0.30))
            wx1 = wx0 + int(width * 0.22)
            wy0 = int(height * 0.14)
            wy1 = int(height * 0.62)
            draw.rectangle([(wx0, wy0), (wx1, wy1)], fill=(255, 222, 165, 36), outline=(255, 240, 210, 65), width=3)
            draw.line([((wx0 + wx1) // 2, wy0), ((wx0 + wx1) // 2, wy1)], fill=(40, 30, 28, 120), width=3)
            draw.line([(wx0, (wy0 + wy1) // 2), (wx1, (wy0 + wy1) // 2)], fill=(40, 30, 28, 120), width=3)

        lx, ly = width // 2, int(height * 0.12)
        for r, a in ((180, 18), (110, 28), (55, 45)):
            draw.ellipse([(lx - r, ly - r), (lx + r, ly + r)], fill=(255, 215, 130, a))

    for _ in range(12):
        cx = int(rng.integers(0, width))
        cy = int(rng.integers(0, int(height * 0.70)))
        rad = int(rng.integers(int(width * 0.03), int(width * 0.12)))
        draw.ellipse([(cx - rad, cy - rad), (cx + rad, cy + rad)], fill=(win_color[0], win_color[1], win_color[2], 24))

    if mode == "night_rain":
        for _ in range(110):
            rx = int(rng.integers(0, width))
            ry = int(rng.integers(0, int(height * 0.78)))
            rlen = int(rng.integers(20, 44))
            draw.line([(rx, ry), (rx - 7, ry + rlen)], fill=(195, 225, 255, 65), width=1)

    horizon_y = int(height * 0.76)
    draw.rectangle([(0, horizon_y), (width, height)], fill=(12, 15, 22, 175))
    return bg.filter(ImageFilter.GaussianBlur(radius=1.6)), ambient_tint

def _tint_character_to_scene(char_rgba, ambient_tint):
    arr = np.asarray(char_rgba).astype(np.float32)
    tint = np.array(ambient_tint, dtype=np.float32) / 255.0
    arr[:, :, :3] = arr[:, :, :3] * (0.88 + 0.12 * tint)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA")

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
        ambient_tint = (245, 240, 235)
    else:
        bg_pil, ambient_tint = _paint_25d_environment(visual_prompt, width, height, seed=seed)

    fg_canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    if char_cutout_rgba is None:
        return bg_pil, fg_canvas

    def _prep_char(cutout, crop_ratio, target_h_ratio, max_w_ratio=0.68):
        tinted = _tint_character_to_scene(cutout, ambient_tint)
        cw, ch = tinted.size
        part = tinted.crop((0, 0, cw, max(32, int(ch * crop_ratio)))) if crop_ratio < 1.0 else tinted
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
        shadow = Image.new("RGBA", (nw, nh), (0, 0, 0, 120))
        shadow.putalpha(alpha.point(lambda p: int(p * 0.42)))
        shadow = shadow.filter(ImageFilter.GaussianBlur(radius=8))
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
