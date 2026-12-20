import base64
import time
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
    base = "https://cloudflare.com"
    endpoint = f"{base}/client/v4/accounts/{account}/ai/run/@cf/black-forest-labs/flux-1-schnell"
    resp = requests.post(
        endpoint,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
        json={"prompt": prompt[:1500], "steps": 4},
        timeout=90,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"Cloudflare {resp.status_code}: {resp.text[:160]}")
    if "image/" in resp.headers.get("content-type", "").lower():
        return Image.open(BytesIO(resp.content)).convert("RGB")
    encoded = resp.json().get("result", {}).get("image")
    if not encoded:
        raise ValueError("Cloudflare returned no image.")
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

def aihorde_free_image(prompt, width, height):
    """100% Free, unlimited volunteer GPU cluster backup (zero billing or account needed)."""
    base = "https://aihorde.net"
    headers = {"apikey": "0000000000", "Client-Agent": "AICinemaStudio:1.0:local"}
    # AI Horde free tier works best at 512x768 (portrait) or 768x512 (landscape)
    hw = 512 if width < height else 768
    hh = 768 if width < height else 512
    payload = {
        "prompt": prompt[:900],
        "params": {"width": hw, "height": hh, "steps": 20, "n": 1},
        "nsfw": False,
        "censor_nsfw": True,
        "r2": True,
    }
    sub = requests.post(f"{base}/api/v2/generate/async", json=payload, headers=headers, timeout=30)
    if sub.status_code != 202:
        raise RuntimeError(f"AI Horde {sub.status_code}: {sub.text[:140]}")
    job_id = sub.json()["id"]

    for _ in range(35):
        time.sleep(3)
        chk = requests.get(f"{base}/api/v2/generate/check/{job_id}", headers=headers, timeout=20).json()
        if chk.get("done"):
            res = requests.get(f"{base}/api/v2/generate/status/{job_id}", headers=headers, timeout=30).json()
            gens = res.get("generations", [])
            if gens and gens[0].get("img"):
                img_url = gens[0]["img"]
                if img_url.startswith("http"):
                    raw = requests.get(img_url, timeout=30).content
                else:
                    raw = base64.b64decode(img_url)
                return Image.open(BytesIO(raw)).convert("RGB")
            break
    raise TimeoutError("AI Horde queue timed out.")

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

    try:
        img = aihorde_free_image(prompt, width, height)
        return verify_image(img, width, height), "AI Horde Free GPU"
    except Exception as exc:
        errors.append(f"AI Horde: {exc}")

    raise RuntimeError("Visual API failed: " + " | ".join(errors))

def animate_shot_to_video(pil_img, motion_prompt, hf_key, out_mp4_path, colab_url=""):
    """Sends a character frame to your Free Colab T4 GPU (SVD-XT) to render a real moving video clip."""
    if colab_url and colab_url.strip():
        try:
            buf = BytesIO()
            pil_img.save(buf, format="PNG")
            endpoint = colab_url.strip().rstrip("/") + "/animate"
            resp = requests.post(
                endpoint,
                files={"image": ("frame.png", buf.getvalue(), "image/png")},
                data={"prompt": motion_prompt},
                headers={"Bypass-Tunnel-Reminder": "true"},
                timeout=180,
            )
            if resp.status_code == 200 and len(resp.content) > 10000:
                with open(out_mp4_path, "wb") as f:
                    f.write(resp.content)
                return out_mp4_path
        except Exception:
            pass
    return None

