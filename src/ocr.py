import base64
import hashlib
import json
import re
import time
from datetime import datetime

import requests

from common import clean_label
from config import (GEMINI_API_KEY, GEMINI_MODEL, GEMINI_URL, MAX_RETRIES, OCR_DIR, OCR_PROVIDER, QWEN_API_KEY,
                    QWEN_MODEL, QWEN_URL, REQUEST_TIMEOUT)
from seals import drop_seals

PROMPT_VERSION = "v2"
BOX_FORMATS = {"qwen": ("bbox_2d", "[x1, y1, x2, y2]"), "gemini": ("box_2d", "[ymin, xmin, ymax, xmax]")}
X_FIRST_KEYS = {"qwen": ("bbox_2d", "bbox"), "gemini": ()}
BOX_KEYS = ("bbox_2d", "bbox", "box_2d", "bounding_box", "box")
MIME_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp",
              ".gif": "image/gif"}

DETECT_PROMPT = """You are an expert in Han-Nom and Chinese calligraphy document analysis.

Task: detect every complete line of Chinese / Han-Nom text in the image and read its characters.

Rules:
- Vertical writing: each item is ONE complete vertical column. Columns are read from RIGHT to LEFT, characters from TOP to BOTTOM.
- Horizontal writing: each item is ONE complete horizontal line. Lines are read from TOP to BOTTOM, characters from LEFT to RIGHT.
- Titles, signatures, dates and seals are separate items.
- The bounding box must tightly enclose all visible characters of that column or line, centred on the text, from the first to the last visible character.
- Do NOT include decorative patterns, illustrations, clouds, dragons or background ornaments.
- Do NOT split a column or line into isolated characters, and do NOT merge adjacent columns or lines.
- Do NOT assume equal spacing or equal width: determine each box independently from the actual position of its text.
- Boxes must not overlap unless the text itself overlaps.
- Keep the characters exactly as written (traditional or simplified). No punctuation, no translation, do not guess characters you cannot see.
- Coordinates are relative to the ORIGINAL image and normalized to 0-1000.

Return only JSON in exactly this format:
{{"lines": [{{"text": "...", "{key}": {order}}}]}}
If there is no text, return {{"lines": []}}."""


CHOOSE_PROMPT = """Look only at the text inside this region of the image: {key} = {box} (format {order}, coordinates normalized to 0-1000).
Which transcription matches the characters actually written in that region?
A: {ocr}
B: {caption}
Ignore the difference between traditional and simplified forms. Return only JSON: {{"answer": "A"}}, {{"answer": "B"}} or {{"answer": "none"}}."""


class OcrError(Exception):
    pass


def default_api():
    if OCR_PROVIDER == "gemini":
        return {"provider": "gemini", "model": GEMINI_MODEL, "key": GEMINI_API_KEY, "url": GEMINI_URL}
    return {"provider": "qwen", "model": QWEN_MODEL, "key": QWEN_API_KEY, "url": QWEN_URL}


def model_name(api=None):
    return (api or default_api())["model"]


def cache_dir(api):
    return OCR_DIR / re.sub(r"[^\w.-]+", "_", f"{api['provider']}-{api['model']}-{PROMPT_VERSION}")


def send_request(send):
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = send()
        except requests.RequestException as error:
            if attempt == MAX_RETRIES:
                raise OcrError(f"lỗi kết nối: {error}")
            time.sleep(5 * attempt)
            continue
        if response.status_code in (429, 500, 502, 503, 504) and attempt < MAX_RETRIES:
            time.sleep(10 * attempt)
            continue
        if response.status_code != 200:
            raise OcrError(f"HTTP {response.status_code}: {response.text[:300]}")
        return response.json()


def ask_qwen(api, system, text, image_bytes, mime_type):
    image_url = f"data:{mime_type};base64," + base64.b64encode(image_bytes).decode()
    messages = [{"role": "system", "content": system}] if system else []
    messages.append({"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": image_url}},
        {"type": "text", "text": text},
    ]})
    body = {"model": api["model"], "messages": messages, "temperature": 0.1}
    headers = {"Authorization": f"Bearer {api['key']}"}
    raw = send_request(lambda: requests.post(api["url"], headers=headers, json=body, timeout=REQUEST_TIMEOUT))
    content = raw["choices"][0]["message"]["content"]
    if isinstance(content, list):
        content = "".join(part.get("text", "") for part in content)
    return raw, content or ""


def ask_gemini(api, system, text, image_bytes, mime_type, json_mode):
    body = {"contents": [{"role": "user", "parts": [
        {"inline_data": {"mime_type": mime_type, "data": base64.b64encode(image_bytes).decode()}},
        {"text": text},
    ]}]}
    if system:
        body["systemInstruction"] = {"parts": [{"text": system}]}
    if json_mode:
        body["generationConfig"] = {"responseMimeType": "application/json"}
    url = api["url"].format(model=api["model"])
    headers = {"x-goog-api-key": api["key"]}
    raw = send_request(lambda: requests.post(url, headers=headers, json=body, timeout=REQUEST_TIMEOUT))
    parts = raw["candidates"][0]["content"]["parts"]
    return raw, "".join(part.get("text", "") for part in parts if not part.get("thought"))


def ask(api, system, text, image_path, json_mode=False):
    if not api.get("key"):
        raise OcrError("chưa nhập API key")
    image_bytes = image_path.read_bytes()
    mime_type = MIME_TYPES.get(image_path.suffix.lower(), "image/jpeg")
    if api["provider"] == "gemini":
        return ask_gemini(api, system, text, image_bytes, mime_type, json_mode)
    return ask_qwen(api, system, text, image_bytes, mime_type)


def cached(path, api, call):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))["text"]
    raw, text = call()
    path.parent.mkdir(parents=True, exist_ok=True)
    saved = {"provider": api["provider"], "model": api["model"], "prompt_version": PROMPT_VERSION,
             "time": datetime.now().isoformat(timespec="seconds"), "text": text, "raw": raw}
    path.write_text(json.dumps(saved, ensure_ascii=False, indent=1), encoding="utf-8")
    return text


def make_box(ymin, xmin, ymax, xmax):
    ymin, xmin, ymax, xmax = [max(0, min(1000, round(float(v)))) for v in (ymin, xmin, ymax, xmax)]
    return [min(ymin, ymax), min(xmin, xmax), max(ymin, ymax), max(xmin, xmax)]


def extract_entries(text):
    text = re.sub(r"<think(?:ing)?>.*?</think(?:ing)?>", "", text or "", flags=re.S | re.I)
    starts = [i for i in (text.find("{"), text.find("[")) if i != -1]
    end = max(text.rfind("}"), text.rfind("]"))
    if not starts or end <= min(starts):
        return []
    try:
        data = json.loads(text[min(starts):end + 1])
    except ValueError:
        return []
    if isinstance(data, dict):
        lists = [data[key] for key in ("lines", "results", "items", "data") if isinstance(data.get(key), list)]
        data = lists[0] if lists else ([data] if "text" in data else [])
    return [entry for entry in data if isinstance(entry, dict)]


def parse_lines(text, provider):
    items = []
    for entry in extract_entries(text):
        key = next((k for k in BOX_KEYS if isinstance(entry.get(k), list) and len(entry[k]) == 4), None)
        if not key:
            continue
        a, b, c, d = entry[key]
        box = make_box(b, a, d, c) if key in X_FIRST_KEYS.get(provider, ()) else make_box(a, b, c, d)
        items.append({"text": clean_label(str(entry.get("text", ""))), "box": box})
    return [item for item in items if item["text"]]


def reading_order(items, width, height):
    if len(items) < 2:
        return items
    tall = sum(1 for it in items if (it["box"][2] - it["box"][0]) * height > (it["box"][3] - it["box"][1]) * width)
    vertical = tall * 2 >= len(items)
    low, high = (1, 3) if vertical else (0, 2)
    along = 0 if vertical else 1
    groups = []
    for item in sorted(items, key=lambda it: it["box"][low] + it["box"][high]):
        center = (item["box"][low] + item["box"][high]) / 2
        if groups and abs(center - groups[-1]["center"]) <= groups[-1]["half"]:
            groups[-1]["items"].append(item)
        else:
            groups.append({"center": center, "half": (item["box"][high] - item["box"][low]) / 2, "items": [item]})
    if vertical:
        groups.reverse()
    ordered = []
    for group in groups:
        ordered.extend(sorted(group["items"], key=lambda it: it["box"][along]))
    return ordered


def detect_lines(image_path, width, height, api=None):
    api = api or default_api()
    key, order = BOX_FORMATS["gemini" if api["provider"] == "gemini" else "qwen"]
    prompt = DETECT_PROMPT.format(key=key, order=order)
    path = cache_dir(api) / f"{image_path.stem}.json"
    text = cached(path, api, lambda: ask(api, None, prompt, image_path, json_mode=True))
    items = parse_lines(text, api["provider"])
    try:
        items = drop_seals(image_path, items)
    except Exception:
        pass
    return reading_order(items, width, height)


def choose_text(image_path, box, ocr_text, caption_text, api=None):
    api = api or default_api()
    provider = "gemini" if api["provider"] == "gemini" else "qwen"
    key, order = BOX_FORMATS[provider]
    shown = box if provider == "gemini" else [box[1], box[0], box[3], box[2]]
    prompt = CHOOSE_PROMPT.format(key=key, order=order, box=shown, ocr=ocr_text, caption=caption_text)
    digest = hashlib.sha1(prompt.encode("utf-8")).hexdigest()[:10]
    path = cache_dir(api) / f"{image_path.stem}.choose-{digest}.json"
    try:
        text = cached(path, api, lambda: ask(api, None, prompt, image_path, json_mode=True))
    except Exception:
        return None
    found = re.search(r'"answer"\s*:\s*"\s*([AB])\s*"', text or "", re.I)
    return found.group(1).upper() if found else None
