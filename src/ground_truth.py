from PIL import Image
from rapidfuzz import fuzz
from rapidfuzz.distance import Indel

from common import clean_label, normalize
from config import REFINE_WITH_MODEL, VERIFY_THRESHOLD
from ocr import detect_lines, refine_helper
from refine import refine_lines


def label_order(label, items):
    target = normalize(label)

    def anchor(index):
        found = fuzz.partial_ratio_alignment(normalize(items[index]["text"]), target)
        if found is None or found.score < 50:
            return (1, 0, index)
        return (0, found.dest_start, index)

    return sorted(range(len(items)), key=anchor)


def percentage(label, items):
    if not label:
        return 0.0
    ocr_text = "".join(items[i]["text"] for i in label_order(label, items))
    opcodes = Indel.opcodes(normalize(label), normalize(ocr_text))
    matched = sum(op.src_end - op.src_start for op in opcodes if op.tag == "equal")
    return round(matched / len(label) * 100, 2)


def process_image(record, image_path, refine_with_model=REFINE_WITH_MODEL, api=None):
    caption = record.get("label", "")
    label = clean_label(caption)
    with Image.open(image_path) as image:
        width, height = image.size
    items = detect_lines(image_path, width, height, api)
    score = percentage(label, items)
    helper = refine_helper(image_path, api) if refine_with_model else None
    lines = refine_lines([{"text": it["text"], "bounding_box": it["box"]} for it in items], caption, helper)
    result = {
        "image": f"/images/{image_path.name}",
        "post_id": record.get("post_id", ""),
        "url": record.get("url", ""),
        "verify": score > VERIFY_THRESHOLD,
        "percentage": score,
        "label": label,
        "ground_truth": [{"text": line["text"], "bounding_box": line["bounding_box"]} for line in lines if line["text"]],
    }
    return result, {"ocr": items, "lines": lines}
