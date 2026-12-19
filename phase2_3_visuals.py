import base64
import time
from io import BytesIO
from urllib.parse import quote
import numpy as np
import requests
from PIL import Image


def verify_image(image, width, height):
    image = image.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
    pixels = np.asarray(image)
    if float(np.std(pixels)) < 8.0:
        raise ValueError("Image is visually blank.")
    return image


def cloudflare_image(prompt, seed, account, token):
    base = "https://api.cloudflare.com"
    endpoint = f"{base}/client/v4/accounts/{account}/ai/run/@cf/black-forest-labs/flux-1-schnell"
    resp = requests.post(
        endpoint,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
        json={
            "prompt": prompt[:1800],
            "steps": 6,
            "seed": int(seed),
        },
        timeout=90,
    )
    resp.raise_for_status()
    if "image/" in resp.headers.get("content-type", "").lower():
        return Image.open(BytesIO(resp.content)).convert("RGB")
    encoded = resp.json().get("result", {}).get("image")
    if not encoded:
        raise ValueError(f"Cloudflare returned no image: {resp.text[:200]}")
    return Image.open(BytesIO(base64.b64decode(encoded))).convert("RGB")


def huggingface_image(prompt, width, height, token):
    from huggingface_hub import InferenceClient
    client = InferenceClient(provider="hf-inference", api_key=token)
    img = client.text_to_image(
        prompt=prompt[:1000],
        model="black-forest-labs/FLUX.1-schnell",
        width=width,
        height=height,
    )
    return img.convert("RGB")


def pollinations_image(prompt, width, height, seed, model):
    base = "https://pollinations.ai"
    url = f"{base}/prompt/{quote(prompt[:700])}"
    resp = requests.get(
        url,
        params={"width": width, "height": height, "seed": seed, "model": model, "nologo": "true"},
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=90,
    )
    resp.raise_for_status()
    if len(resp.content) < 5000:
        raise ValueError("Small response from Pollinations.")
    return Image.open(BytesIO(resp.content)).convert("RGB")


def generate_verified_image(prompt_text, width, height, seed, hf_key="", cf_account="", cf_token=""):
    prompt = f"{prompt_text}. Cinematic framing, detailed lighting, no text, no subtitles, no watermarks."
    errors = []

    if cf_account.strip() and cf_token.strip():
        try:
            img = cloudflare_image(prompt, seed, cf_account.strip(), cf_token.strip())
            return verify_image(img, width, height), "Cloudflare FLUX"
        except Exception as exc:
            errors.append(f"Cloudflare: {exc}")

    if hf_key.strip():
        try:
            img = huggingface_image(prompt, width, height, hf_key.strip())
            return verify_image(img, width, height), "Hugging Face FLUX"
        except Exception as exc:
            errors.append(f"Hugging Face: {exc}")

    for model in ("flux", "turbo"):
        try:
            time.sleep(2)
            img = pollinations_image(prompt, width, height, seed, model)
            return verify_image(img, width, height), f"Pollinations ({model})"
        except Exception as exc:
            errors.append(f"Pollinations {model}: {exc}")

    raise RuntimeError("All AI visual engines failed: " + " | ".join(errors))
