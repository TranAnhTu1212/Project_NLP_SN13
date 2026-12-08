import re
from html import unescape

import requests
from curl_cffi import requests as page_requests

from common import find_image, image_stem
from config import IMAGE_DIR
from post_url import make_url

EXTENSIONS = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp", "image/gif": ".gif"}
SMALL_SIZES = ("s60x60", "s100x100", "s200x200", "p32x32")
IMAGE_URL = re.compile(r'https://scontent[^"\'\\ ]+\.(?:jpg|jpeg|png|webp)[^"\'\\ ]*', re.I)


def og_value(page, prop):
    for pattern in (rf'property="{prop}" content="([^"]*)"', rf"property='{prop}' content='([^']*)'"):
        match = re.search(pattern, page, re.I)
        if match:
            return unescape(match.group(1).replace("&amp;", "&"))
    return None


def is_avatar(url):
    return "t39.30808-1/" in url or "t1.6435-1/" in url


def page_images(page):
    main_image = og_value(page, "og:image")
    if not main_image or is_avatar(main_image):
        return []
    images, seen = [main_image], {main_image.split("?")[0]}
    for url in IMAGE_URL.findall(page):
        url = unescape(url.replace("&amp;", "&"))
        key = url.split("?")[0]
        if key in seen or is_avatar(url) or any(size in url for size in SMALL_SIZES):
            continue
        if "t39.30808" in url or "t31.0" in url or "stp=dst" in url:
            seen.add(key)
            images.append(url)
    return images


def save_image(url, stem):
    response = requests.get(url, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
    content_type = response.headers.get("Content-Type", "").split(";")[0]
    if response.status_code != 200 or not content_type.startswith("image/"):
        return None
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    path = IMAGE_DIR / (stem + EXTENSIONS.get(content_type, ".jpg"))
    path.write_bytes(response.content)
    return path


def read_post(url):
    response = page_requests.get(url, impersonate="chrome", timeout=35,
                                 headers={"Accept-Language": "vi-VN,vi;q=0.9,en;q=0.8"})
    if response.status_code != 200:
        raise RuntimeError(f"mở bài viết lỗi HTTP {response.status_code}")
    if "login" in str(response.url).lower() or "checkpoint" in response.text.lower()[:3000]:
        raise RuntimeError("Facebook yêu cầu đăng nhập / checkpoint")
    return response.text, str(response.url)


def post_number(url):
    for pattern in (r"/permalink/(\d+)", r"/posts/(\d+)", r"story_fbid=(\d+)", r"fbid=(\d+)",
                    r"/posts/(pfbid\w+)", r"/share/[pvr]/(\w+)"):
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    return ""


def post_from_link(url):
    page, final_url = read_post(url)
    return {
        "post_id": post_number(url) or post_number(final_url),
        "url": url,
        "label": (og_value(page, "og:description") or "").strip(),
        "images": page_images(page),
    }


def record_url(record):
    return record.get("url") or make_url(record.get("post_id", "")) or ""


def fetch_images(record, first_only=False):
    urls = record.get("images") or []
    if first_only:
        urls = urls[:1]
    results, missing = [], []
    for k, old_url in enumerate(urls, 1):
        path, note = find_image(old_url), "đã có"
        if not path:
            try:
                path, note = save_image(old_url, image_stem(old_url)), "link ảnh gốc"
            except requests.RequestException:
                path = None
        results.append({"k": k, "path": path, "note": note if path else ""})
        if not path:
            missing.append(k)
    if not missing:
        return results
    try:
        found = page_images(read_post(record_url(record))[0])
    except Exception as error:
        for item in results:
            if not item["path"]:
                item["note"] = f"không lấy được ảnh: {str(error)[:150]}"
        return results
    by_stem = {image_stem(url): url for url in found}
    for item in results:
        if item["path"]:
            continue
        old_url = urls[item["k"] - 1]
        new_url, note = by_stem.get(image_stem(old_url)), "trang bài viết"
        if not new_url and item["k"] - 1 < len(found):
            new_url, note = found[item["k"] - 1], "trang bài viết (theo thứ tự)"
        try:
            path = save_image(new_url, image_stem(old_url)) if new_url else None
        except requests.RequestException:
            path = None
        item.update(path=path, note=note if path else "không thấy ảnh trên trang bài viết")
    return results
