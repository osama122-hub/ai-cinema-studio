import base64
from io import BytesIO
import numpy as np
import requests
from PIL import Image


def verify_image(image, width, height):
    image = image.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
    if float(np.std(np.asarray(image))) < 8.0:
        raise ValueError("Image is visually blank.")
    return image


def cloudflare_image(prompt, account, token):
    base = "https://api.cloudflare.com"
    endpoint = f"{base}/client/v4/accounts/{account}/ai/run/@cf/black-forest-labs/flux-1-schnell"
    resp = requests.post(
        endpoint,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
     json={
         "prompt": prompt[:1500],
         "steps": 4,
     },

        timeout=90,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"Cloudflare {resp.status_code}: {resp.text[:250]}")
    if "image/" in resp.headers.get("content-type", "").lower():
        return Image.open(BytesIO(resp.content)).convert("RGB")
    encoded = resp.json().get("result", {}).get("image")
    if not encoded:
        raise ValueError(f"Cloudflare returned no image: {resp.text[:250]}")
    return Image.open(BytesIO(base64.b64decode(encoded))).convert("RGB")


def huggingface_image(prompt, width, height, token):
    from huggingface_hub import InferenceClient
    client = InferenceClient(provider="auto", api_key=token)
    img = client.text_to_image(
        prompt=prompt[:1000],
        model="black-forest-labs/FLUX.1-schnell",
        width=width,
        height=height,
    )
    return img.convert("RGB")


def _local_cinematic_plate(prompt, width, height, seed):
    rng = np.random.default_rng(seed)
    low_p = prompt.lower()
    if any(w in low_p for w in ("night", "storm", "rain", "dark")):
        c_top, c_bot = np.array([14.0, 24.0, 46.0]), np.array([72.0, 52.0, 62.0])
    else:
        c_top, c_bot = np.array([58.0, 86.0, 128.0]), np.array([218.0, 148.0, 86.0])
    grad = np.linspace(0, 1, height)[:, None, None]
    arr = np.broadcast_to(c_top * (1 - grad) + c_bot * grad, (height, width, 3)).copy()
    yy, xx = np.mgrid[0:height, 0:width]
    gx, gy = int(width * rng.uniform(0.25, 0.75)), int(height * rng.uniform(0.2, 0.5))
    glow = np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2 * (max(width, height) * 0.25) ** 2))
    arr[:, :, 0] += glow * 65
    arr[:, :, 1] += glow * 45
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")


def generate_verified_image(prompt_text, width, height, seed, hf_key="", cf_account="", cf_token=""):
    prompt = f"{prompt_text}. Cinematic framing, detailed lighting, no text, no subtitles, no watermarks."
    errors = []

    if cf_account.strip() and cf_token.strip():
        try:
            img = cloudflare_image(prompt, cf_account.strip(), cf_token.strip())
            return verify_image(img, width, height), "Cloudflare FLUX"
        except Exception as exc:
            errors.append(str(exc))

    if hf_key.strip():
        try:
            img = huggingface_image(prompt, width, height, hf_key.strip())
            return verify_image(img, width, height), "Hugging Face FLUX"
        except Exception as exc:
            errors.append(f"HF: {exc}")

    # Emergency local fallback so a movie never crashes mid-render
    raise RuntimeError("Visual API failed: " + " | ".join(errors))

def animate_shot_to_video(pil_img, motion_prompt, hf_key, out_mp4_path):
    """Converts a consistent character still into a real moving AI video clip via Hugging Face Inference."""
    if not hf_key or not hf_key.strip():
        return None
    try:
        from huggingface_hub import InferenceClient
        buf = BytesIO()
        pil_img.save(buf, format="PNG")
        client = InferenceClient(provider="auto", api_key=hf_key.strip())
        video_bytes = client.image_to_video(
            image=buf.getvalue(),
            prompt=f"{motion_prompt}, natural character movement, expressive facial animation, smooth motion, high quality",
            model="Wan-AI/Wan2.1-I2V-14B-480P",
        )
        if video_bytes and len(video_bytes) > 10000:
            with open(out_mp4_path, "wb") as f:
                f.write(video_bytes)
            return out_mp4_path
    except Exception:
        pass
    return None


