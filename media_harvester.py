import re
import requests

def _clean_keywords(raw_text):
    words = re.findall(r"[a-zA-Z]{3,}", str(raw_text or "").lower())
    stop = {"with", "from", "that", "this", "into", "over", "under", "camera", "shot", "close", "wide", "cinematic", "lighting", "style", "animated", "character"}
    filtered = [w for w in words if w not in stop]
    return " ".join(filtered[:4]) or "cinematic nature rain"

def harvest_pixabay_video(search_query, pixabay_key, width, height, out_mp4_path, used_ids=None):
    """Harvests a real, natural HD video clip from Pixabay matching scene keywords & orientation."""
    if not pixabay_key or not pixabay_key.strip():
        return None
    if used_ids is None:
        used_ids = set()

    orientation = "vertical" if height > width else "horizontal"
    clean_q = _clean_keywords(search_query)
    base = "https://pixabay.com"
    endpoint = f"{base}/api/videos/"

    for query_attempt in (clean_q, " ".join(clean_q.split()[:2]), "cinematic sky"):
        if not query_attempt.strip():
            continue
        try:
            resp = requests.get(
                endpoint,
                params={
                    "key": pixabay_key.strip(),
                    "q": query_attempt,
                    "video_type": "film",
                    "orientation": orientation,
                    "per_page": 10,
                    "safesearch": "true",
                },
                timeout=25,
            )
            if resp.status_code != 200:
                continue
            hits = resp.json().get("hits", [])
            for hit in hits:
                vid_id = hit.get("id")
                if vid_id in used_ids:
                    continue
                videos = hit.get("videos", {})
                # Prefer medium/small HD stream for fast download & low RAM usage
                stream = videos.get("medium") or videos.get("small") or videos.get("large")
                if stream and stream.get("url"):
                    mp4_resp = requests.get(stream["url"], timeout=45)
                    if mp4_resp.status_code == 200 and len(mp4_resp.content) > 20000:
                        with open(out_mp4_path, "wb") as f:
                            f.write(mp4_resp.content)
                        used_ids.add(vid_id)
                        return out_mp4_path
        except Exception:
            continue
    return None
