import unicodedata
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlparse

from opencc import OpenCC

from config import IMAGE_DIR

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".gif"}
HAN_RANGES = [
    (0x3007, 0x3007),
    (0x3400, 0x4DBF),
    (0x4E00, 0x9FFF),
    (0xF900, 0xFAFF),
    (0x20000, 0x2A6DF),
    (0x2A700, 0x2EE5F),
    (0x2F800, 0x2FA1F),
    (0x30000, 0x323AF),
]

converter = OpenCC("t2s")


def image_stem(url):
    return Path(urlparse(url).path).stem


def find_image(url):
    for path in IMAGE_DIR.glob(f"{image_stem(url)}.*"):
        if path.suffix.lower() in IMAGE_EXTENSIONS:
            return path
    return None


def is_han(ch):
    code = ord(ch)
    return any(low <= code <= high for low, high in HAN_RANGES)


def clean_label(text):
    text = unicodedata.normalize("NFC", text or "")
    return "".join(ch for ch in text if is_han(ch))


@lru_cache(maxsize=None)
def normalize_char(ch):
    ch = unicodedata.normalize("NFKC", ch)
    simplified = converter.convert(ch)
    return simplified if len(simplified) == 1 else ch


def normalize(text):
    return "".join(normalize_char(ch) for ch in text)
