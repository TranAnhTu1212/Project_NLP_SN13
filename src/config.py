import os
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

DATA_DIR = Path(os.getenv("DATA_DIR", ROOT_DIR / "data"))
IMAGE_DIR = DATA_DIR / "images"
OCR_DIR = DATA_DIR / "ocr"
RUNS_DIR = DATA_DIR / "runs"

GROUP_ID = "549457308456387"
VERIFY_THRESHOLD = 90

OCR_PROVIDER = os.getenv("OCR_PROVIDER", "qwen")
REFINE_WITH_MODEL = os.getenv("REFINE_WITH_MODEL", "0") == "1"
CAPTION_THRESHOLD = float(os.getenv("CAPTION_THRESHOLD", "0.85"))
MIX_THRESHOLD = float(os.getenv("MIX_THRESHOLD", "0.5"))
QWEN_API_KEY = os.getenv("DASHSCOPE_API_KEY", "")
QWEN_MODEL = os.getenv("QWEN_MODEL", "qwen3.7-plus")
QWEN_URL = os.getenv("QWEN_URL", "https://dashscope-intl.aliyuncs.com/compatible-mode/v1/chat/completions")
QWEN_HIGH_RES = os.getenv("QWEN_HIGH_RES", "1") == "1"
QWEN_THINKING = os.getenv("QWEN_THINKING", "0") == "1"
QWEN_THINKING_BUDGET = int(os.getenv("QWEN_THINKING_BUDGET", "2048"))
MAX_IMAGE_SIDE = int(os.getenv("MAX_IMAGE_SIDE", "1280"))
BOX_REFINE = os.getenv("BOX_REFINE", "1") == "1"
REREAD_BOXES = int(os.getenv("REREAD_BOXES", "1"))
BAND_REDETECT = os.getenv("BAND_REDETECT", "1") == "1"
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-4-carbon")
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
REQUEST_TIMEOUT = int(os.getenv("API_REQUEST_TIMEOUT", "120"))
MAX_RETRIES = 3

APP_PASSWORD = os.getenv("APP_PASSWORD", "")
MAX_POSTS = int(os.getenv("MAX_POSTS", "10"))
POST_DELAY = int(os.getenv("POST_DELAY", "5"))
