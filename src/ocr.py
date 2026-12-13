import base64
import hashlib
import io
import json
import re
import time
from collections import Counter
from datetime import datetime

import requests
from PIL import Image

from boxes import refine_boxes
from common import clean_label
from config import (BAND_REDETECT, BOX_REFINE, GEMINI_API_KEY, GEMINI_MODEL, GEMINI_URL, MAX_IMAGE_SIDE, MAX_RETRIES,
                    OCR_DIR, OCR_PROVIDER, QWEN_API_KEY, QWEN_HIGH_RES, QWEN_MODEL, QWEN_THINKING, QWEN_THINKING_BUDGET,
                    QWEN_URL, REQUEST_TIMEOUT, REREAD_BOXES)
from seals import drop_seals

PROMPT_VERSION = "v7"
BOX_FORMATS = {"qwen": ("bbox_2d", "[x1, y1, x2, y2]"), "gemini": ("box_2d", "[ymin, xmin, ymax, xmax]")}
X_FIRST_KEYS = {"qwen": ("bbox_2d", "bbox"), "gemini": ()}
BOX_KEYS = ("bbox_2d", "bbox", "box_2d", "bounding_box", "box")
TEXT_KEYS = ("text_content", "text", "label", "content")
MIME_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp",
              ".gif": "image/gif"}

DETECT_PROMPT = (
    "Spotting all the Chinese / Han-Nom text in the image with line-level, and output in JSON format.\n"
    "Rules:\n"
    "- Calligraphy is normally written in vertical columns: columns are read from right to left, characters "
    "from top to bottom. Use horizontal lines only when the text is clearly written horizontally.\n"
    "- One item = exactly one whole column (or one whole line). Never put two columns or two lines in one box, "
    "never cut one column into pieces.\n"
    "- Signature, date and title columns are separate items. Do not output seals/stamps, pictures or decorations.\n"
    "- Each box tightly encloses every stroke from the first to the last character of that column, without blank "
    "space and without strokes of the neighbouring columns.\n"
    "- text_content holds only the characters actually visible inside that box, in reading order, exactly as "
    "written (traditional or simplified). Do not write a known poem from memory, do not repeat the same text in "
    "several items, skip characters you cannot read, no punctuation.\n"
    "- {key} is {order}, normalized to 0-1000.\n"
    'Return only a JSON array: [{{"{key}": {order}, "text_content": "..."}}]. If there is no text, return [].'
)

READ_PROMPT = (
    "This picture is cut from a larger image and shows {what} of Chinese/Han-Nom text. "
    "Transcribe exactly the characters visible in this picture, {order}, as written (traditional or simplified). "
    "Do not add characters that are not visible here (do not complete a known poem), skip unreadable ones, "
    'ignore seals, no punctuation. JSON only: {{"text_content": "..."}}'
)

CHOOSE_PROMPT = (
    'Region {key}={box} ({order}, 0-1000). Which matches the text? A: {ocr} | B: {caption}. '
    'Ignore trad/simp. JSON only: {{"answer":"A"}}, {{"answer":"B"}} or {{"answer":"none"}}.'
)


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


def encode_image(image_path):
    """Thu gọn ảnh quá lớn về cạnh dài tối đa MAX_IMAGE_SIDE để tiết kiệm token mà không lệch tọa độ 0-1000."""
    if MAX_IMAGE_SIDE <= 0:
        return image_path.read_bytes(), MIME_TYPES.get(image_path.suffix.lower(), "image/jpeg")
    with Image.open(image_path) as img:
        w, h = img.size
        if max(w, h) <= MAX_IMAGE_SIDE:
            return image_path.read_bytes(), MIME_TYPES.get(image_path.suffix.lower(), "image/jpeg")
        img = img.convert("RGB")
        img.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=88)
        return buf.getvalue(), "image/jpeg"


def send_request(send, stream=False):
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = send()
        except requests.RequestException as error:
            if attempt == MAX_RETRIES:
                raise OcrError(f"lỗi kết nối: {error}")
            time.sleep(5 * attempt)
            continue
        if response.status_code in (429, 500, 502, 503, 504) and attempt < MAX_RETRIES:
            response.close()
            time.sleep(10 * attempt)
            continue
        if response.status_code != 200:
            msg = response.text[:300]
            response.close()
            raise OcrError(f"HTTP {response.status_code}: {msg}")
        return response if stream else response.json()


def _extract_piece(value):
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(part.get("text", "") for part in value if isinstance(part, dict))
    return ""


def _read_qwen_stream(response):
    content_type = response.headers.get("Content-Type", "").lower()
    if "text/event-stream" not in content_type:
        raw = response.json()
        return raw, _extract_piece(raw["choices"][0]["message"].get("content", ""))

    answer_parts, reasoning_parts, usage = [], [], None
    try:
        for raw_line in response.iter_lines(decode_unicode=True):
            if not raw_line:
                continue
            line = raw_line.strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if not payload or payload == "[DONE]":
                break
            try:
                chunk = json.loads(payload)
            except ValueError:
                continue
            if chunk.get("usage"):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or choices[0].get("message") or {}
            if delta.get("reasoning_content"):
                reasoning_parts.append(_extract_piece(delta["reasoning_content"]))
            if delta.get("content"):
                answer_parts.append(_extract_piece(delta["content"]))
    finally:
        response.close()

    content = "".join(answer_parts)
    return {"reasoning_content": "".join(reasoning_parts), "content": content, "usage": usage}, content


def ask_qwen(api, system, text, image_bytes, mime_type, thinking=None):
    image_url = f"data:{mime_type};base64," + base64.b64encode(image_bytes).decode()
    img_obj = {"url": image_url}
    is_ocr_model = bool(re.search(r"-ocr\b", api["model"], re.I))
    if QWEN_HIGH_RES and not is_ocr_model:
        img_obj["detail"] = "high"

    messages = [{"role": "system", "content": system}] if system else []
    messages.append({"role": "user", "content": [
        {"type": "image_url", "image_url": img_obj},
        {"type": "text", "text": text},
    ]})

    supports_thinking = (not is_ocr_model) and bool(re.search(r"qwen3\.[5-8]|qwen3-vl|qwen4", api["model"], re.I))
    use_thinking = (QWEN_THINKING if thinking is None else thinking) and supports_thinking

    body = {"model": api["model"], "messages": messages}
    if QWEN_HIGH_RES and not is_ocr_model:
        body["vl_high_resolution_images"] = True
    if supports_thinking:
        body["enable_thinking"] = use_thinking
        if use_thinking:
            body["stream"] = True
            body["thinking_budget"] = QWEN_THINKING_BUDGET
        else:
            body["temperature"] = 0.1
    else:
        body["temperature"] = 0.1

    headers = {"Authorization": f"Bearer {api['key']}"}
    if body.get("stream"):
        resp = send_request(
            lambda: requests.post(api["url"], headers=headers, json=body, timeout=REQUEST_TIMEOUT, stream=True),
            stream=True,
        )
        return _read_qwen_stream(resp)

    raw = send_request(lambda: requests.post(api["url"], headers=headers, json=body, timeout=REQUEST_TIMEOUT))
    return raw, _extract_piece(raw["choices"][0]["message"].get("content", ""))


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


def ask_bytes(api, system, text, image_bytes, mime_type="image/jpeg", json_mode=False, thinking=None):
    if not api.get("key"):
        raise OcrError("chưa nhập API key")
    if api["provider"] == "gemini":
        return ask_gemini(api, system, text, image_bytes, mime_type, json_mode)
    return ask_qwen(api, system, text, image_bytes, mime_type, thinking=thinking)


def ask(api, system, text, image_path, json_mode=False, thinking=None):
    image_bytes, mime_type = encode_image(image_path)
    return ask_bytes(api, system, text, image_bytes, mime_type, json_mode, thinking=thinking)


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
    fenced = re.search(r"```(?:json)?\s*([\[{].*[\]}])\s*```", text, flags=re.S | re.I)
    if fenced:
        text = fenced.group(1)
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
        data = lists[0] if lists else ([data] if any(k in data for k in TEXT_KEYS) else [])
    return [entry for entry in data if isinstance(entry, dict)]


def parse_lines(text, provider):
    items = []
    for entry in extract_entries(text):
        key = next((k for k in BOX_KEYS if isinstance(entry.get(k), list) and len(entry[k]) == 4), None)
        if not key:
            continue
        a, b, c, d = entry[key]
        box = make_box(b, a, d, c) if key in X_FIRST_KEYS.get(provider, ()) else make_box(a, b, c, d)
        raw_text = next((entry[k] for k in TEXT_KEYS if entry.get(k) is not None), "")
        items.append({"text": clean_label(str(raw_text)), "box": box})
    return [item for item in items if item["text"]]


def _area(box):
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def _inter(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def _iou(a, b):
    inter = _inter(a, b)
    if inter == 0:
        return 0.0
    return inter / max(1, _area(a) + _area(b) - inter)


def merge_split_vertical_chars(items, width, height):
    """Nếu model tách 1 cột dọc thành nhiều box 1 chữ xếp chồng lên nhau, gộp lại thành 1 cột."""
    singles = [i for i, it in enumerate(items) if len(it["text"]) == 1]
    if len(singles) < 2:
        return items

    px_boxes = {
        i: (items[i]["box"][0] * height / 1000.0, items[i]["box"][1] * width / 1000.0,
            items[i]["box"][2] * height / 1000.0, items[i]["box"][3] * width / 1000.0)
        for i in singles
    }

    def row_info(idx):
        y0, x0, y1, x1 = px_boxes[idx]
        h0 = max(1.0, y1 - y0)
        peers = [idx]
        min_gap = float("inf")
        for j in singles:
            if j == idx:
                continue
            oy0, ox0, oy1, ox1 = px_boxes[j]
            if min(y1, oy1) - max(y0, oy0) >= 0.45 * min(h0, max(1.0, oy1 - oy0)):
                peers.append(j)
                min_gap = min(min_gap, max(0.0, ox0 - x1, x0 - ox1))
        return len(peers), min_gap

    used = set()
    ordered_singles = sorted(singles, key=lambda i: (items[i]["box"][0], -items[i]["box"][1]))
    chains = []

    for i in ordered_singles:
        if i in used:
            continue
        chain = [i]
        used.add(i)
        while True:
            cur = chain[-1]
            y0, x0, y1, x1 = px_boxes[cur]
            w0, h0 = max(1.0, x1 - x0), max(1.0, y1 - y0)
            row_cnt, h_gap_cur = row_info(cur)
            best_next, best_gap = None, float("inf")
            for j in ordered_singles:
                if j in used:
                    continue
                ny0, nx0, ny1, nx1 = px_boxes[j]
                nw, nh = max(1.0, nx1 - nx0), max(1.0, ny1 - ny0)
                if min(x1, nx1) - max(x0, nx0) < 0.45 * min(w0, nw):
                    continue
                if not (0.35 <= w0 / nw <= 2.80):
                    continue
                v_gap = ny0 - y1
                ref_h = max(h0, nh)
                if not (-0.15 * ref_h <= v_gap <= 0.75 * ref_h):
                    continue
                if row_cnt >= 3 and h_gap_cur < v_gap * 0.80:
                    continue
                if v_gap < best_gap:
                    best_gap, best_next = v_gap, j
            if best_next is None:
                break
            chain.append(best_next)
            used.add(best_next)
        chains.append(chain)

    merged_map, skip = {}, set()
    for chain in chains:
        if len(chain) == 1:
            continue
        boxes = [items[idx]["box"] for idx in chain]
        merged_map[chain[0]] = {
            "text": "".join(items[idx]["text"] for idx in chain),
            "box": [min(b[0] for b in boxes), min(b[1] for b in boxes),
                    max(b[2] for b in boxes), max(b[3] for b in boxes)],
        }
        skip.update(chain[1:])

    return [merged_map.get(idx, item) for idx, item in enumerate(items) if idx not in skip]


def trim_containing_boxes(items):
    """Nếu box lớn vô tình nuốt trọn >=80% diện tích 1 box nhỏ ở sát mép, cắt phần mép đó ra."""
    for i, big in enumerate(items):
        a = big["box"]
        area_a = _area(a)
        if area_a <= 0:
            continue
        for j, small in enumerate(items):
            if i == j:
                continue
            b = small["box"]
            area_b = _area(b)
            if area_b <= 0 or area_a < area_b * 2 or _inter(a, b) / area_b < 0.80:
                continue
            candidates = [
                make_box(a[0], min(a[3] - 1, b[3] + 4), a[2], a[3]),
                make_box(a[0], a[1], a[2], max(a[1] + 1, b[1] - 4)),
                make_box(min(a[2] - 1, b[2] + 4), a[1], a[2], a[3]),
                make_box(a[0], a[1], max(a[0] + 1, b[0] - 4), a[3]),
            ]
            valid = [c for c in candidates if _area(c) >= area_a * 0.50 and _inter(c, b) == 0]
            if valid:
                a = max(valid, key=_area)
                big["box"] = a
                area_a = _area(a)
    return items


def reading_order(items, width, height):
    if len(items) < 2:
        return items
    tall = wide = 0.0
    for it in items:
        h, w = (it["box"][2] - it["box"][0]) * height, (it["box"][3] - it["box"][1]) * width
        if h > w:
            tall += h * w
        else:
            wide += h * w
    vertical = tall >= wide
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


def mark_repeats(items):
    """Model hay chép nguyên bài thơ vào nhiều box: chữ dài trùng nhau ở >= 2 box thì đánh dấu để đọc lại."""
    counts = Counter(item["text"] for item in items if len(item["text"]) >= 4)
    for item in items:
        if counts[item["text"]] >= 2:
            item["check"] = True


def overflows(item, width, height):
    """Số chữ nhiều hơn hẳn số chữ box chứa được (chữ coi như vuông) -> chữ của box đáng ngờ."""
    ymin, xmin, ymax, xmax = item["box"]
    h, w = (ymax - ymin) * height / 1000, (xmax - xmin) * width / 1000
    capacity = max(h, w) / max(1.0, min(h, w))
    n = len(item["text"])
    return n >= 3 and n > 2 * capacity + 1


def crop_bytes(image_path, box, width, height):
    ymin, xmin, ymax, xmax = box
    y0, x0, y1, x1 = ymin * height / 1000, xmin * width / 1000, ymax * height / 1000, xmax * width / 1000
    pad = max(4.0, min(x1 - x0, y1 - y0) * 0.15)
    with Image.open(image_path) as img:
        img = img.convert("RGB").crop((max(0, int(x0 - pad)), max(0, int(y0 - pad)),
                                       min(width, int(x1 + pad)), min(height, int(y1 + pad))))
    short, long = min(img.size), max(img.size)
    scale = min(96 / max(short, 1), 2000 / max(long, 1)) if short < 96 else 1.0
    if MAX_IMAGE_SIDE > 0 and long * scale > MAX_IMAGE_SIDE:
        scale = MAX_IMAGE_SIDE / long
    if scale != 1.0:
        img = img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))),
                         Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def read_box(image_path, box, width, height, api):
    """Cắt đúng vùng box rồi hỏi model đọc chữ (chỉ lấy chữ, không lấy toạ độ)."""
    vertical = (box[2] - box[0]) * height >= (box[3] - box[1]) * width
    what = "one vertical column" if vertical else "one horizontal line"
    order = "from top to bottom (if there are several columns, read them from right to left)" if vertical \
        else "from left to right"
    prompt = READ_PROMPT.format(what=what, order=order)
    tag = hashlib.sha1(f"{box}:{prompt}".encode("utf-8")).hexdigest()[:10]
    path = cache_dir(api) / f"{image_path.stem}.read-{tag}.json"
    try:
        data = crop_bytes(image_path, box, width, height)
        text = cached(path, api, lambda: ask_bytes(api, None, prompt, data, "image/jpeg", json_mode=True,
                                                    thinking=False))
    except Exception:
        return None
    for entry in extract_entries(text):
        value = next((entry[k] for k in TEXT_KEYS if entry.get(k) is not None), None)
        if value is not None:
            return clean_label(str(value))
    return None


def reread_lines(image_path, items, width, height, api):
    result = []
    for item in items:
        if REREAD_BOXES >= 2 or item.get("check") or overflows(item, width, height):
            text = read_box(image_path, item["box"], width, height, api)
            if text:
                item = {**item, "text": text}
        result.append(item)
    return result


def refine_lines(image_path, items, width, height, api):
    try:
        items = drop_seals(image_path, items)
    except Exception:
        pass
    mark_repeats(items)
    items = merge_split_vertical_chars(items, width, height)
    items = trim_containing_boxes(items)
    if BOX_REFINE:
        try:
            items = refine_boxes(image_path, items)
        except Exception:
            pass
    if REREAD_BOXES:
        items = reread_lines(image_path, items, width, height, api)
    items = [{"text": item["text"], "box": item["box"]} for item in items if item["text"]]
    return reading_order(items, width, height)


def line_bands(items):
    """Gom box thành các dải ngang: box chồng nhau theo chiều dọc >= 50% chiều cao box thấp hơn thì cùng dải."""
    bands = []
    for item in sorted(items, key=lambda it: it["box"][0]):
        y0, y1 = item["box"][0], item["box"][2]
        for band in bands:
            if min(y1, band[1]) - max(y0, band[0]) >= 0.5 * min(y1 - y0, band[1] - band[0]):
                band[0], band[1] = min(band[0], y0), max(band[1], y1)
                band[2].append(item)
                break
        else:
            bands.append([y0, y1, [item]])
    return bands


def is_dense(items):
    """Ảnh dày đặc (trang sách, bảng): nhiều box xếp thành từ 3 dải ngang trở lên."""
    return len(items) >= 12 and sum(1 for band in line_bands(items) if len(band[2]) >= 2) >= 3


def redetect_bands(image_path, items, width, height, api, prompt):
    """Ảnh dày đặc thì model hay chia lưới đều và bỏ sót cột ở rìa: cắt từng dải ngang (hết bề ngang ảnh)
    hỏi lại model, đổi toạ độ về ảnh gốc. Dải quá thấp hoặc hỏi lỗi thì giữ box cũ."""
    result = []
    for y0, y1, members in line_bands(items):
        top, bottom = y0 * height / 1000, y1 * height / 1000
        if bottom - top < 32:
            result.extend(members)
            continue
        pad = max(8.0, (bottom - top) * 0.06)
        cy0, cy1 = max(0, int(top - pad)), min(height, int(bottom + pad) + 1)
        with Image.open(image_path) as img:
            crop = img.convert("RGB").crop((0, cy0, width, cy1))
        if MAX_IMAGE_SIDE > 0 and max(crop.size) > MAX_IMAGE_SIDE:
            crop.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        crop.save(buf, format="JPEG", quality=90)
        data = buf.getvalue()
        tag = hashlib.sha1(f"{cy0}:{cy1}:{prompt}".encode("utf-8")).hexdigest()[:10]
        path = cache_dir(api) / f"{image_path.stem}.band-{tag}.json"
        try:
            text = cached(path, api, lambda: ask_bytes(api, None, prompt, data, "image/jpeg", json_mode=True))
        except Exception:
            result.extend(members)
            continue
        found = []
        for sub in parse_lines(text, api["provider"]):
            sy0, sx0, sy1, sx1 = sub["box"]
            box = make_box((cy0 + sy0 * (cy1 - cy0) / 1000) * 1000 / height, sx0,
                           (cy0 + sy1 * (cy1 - cy0) / 1000) * 1000 / height, sx1)
            if y0 - 5 <= (box[0] + box[2]) / 2 <= y1 + 5:
                found.append({"text": sub["text"], "box": box})
        result.extend(found or members)
    return result


def detect_lines(image_path, width, height, api=None):
    api = api or default_api()
    key, order = BOX_FORMATS["gemini" if api["provider"] == "gemini" else "qwen"]
    prompt = DETECT_PROMPT.format(key=key, order=order)
    path = cache_dir(api) / f"{image_path.stem}.json"
    text = cached(path, api, lambda: ask(api, None, prompt, image_path, json_mode=True))
    items = parse_lines(text, api["provider"])
    if BAND_REDETECT and is_dense(items):
        items = redetect_bands(image_path, items, width, height, api, prompt)
    return refine_lines(image_path, items, width, height, api)


def choose_text(image_path, box, ocr_text, caption_text, api=None):
    api = api or default_api()
    provider = "gemini" if api["provider"] == "gemini" else "qwen"
    key, order = BOX_FORMATS[provider]
    shown = box if provider == "gemini" else [box[1], box[0], box[3], box[2]]
    prompt = CHOOSE_PROMPT.format(key=key, order=order, box=shown, ocr=ocr_text, caption=caption_text)
    digest = hashlib.sha1(prompt.encode("utf-8")).hexdigest()[:10]
    path = cache_dir(api) / f"{image_path.stem}.choose-{digest}.json"
    try:
        text = cached(path, api, lambda: ask(api, None, prompt, image_path, json_mode=True, thinking=False))
    except Exception:
        return None
    found = re.search(r'"answer"\s*:\s*"\s*([AB])\s*"', text or "", re.I)
    return found.group(1).upper() if found else None
