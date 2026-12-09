import json
import re
import unicodedata

from PIL import Image
from rapidfuzz import fuzz
from rapidfuzz.distance import Indel

from common import clean_label, normalize
from config import CAPTION_THRESHOLD, MIX_THRESHOLD, REFINE_WITH_MODEL, VERIFY_THRESHOLD
from ocr import choose_text, detect_lines

SENTENCE_BREAK = re.compile(r"[\r\n。．.，,、；;！!？?：:「」『』《》〈〉()（）\[\]【】\s]+")


def sentences(caption):
    spans, start = [], 0
    for piece in SENTENCE_BREAK.split(unicodedata.normalize("NFC", caption or "")):
        text = clean_label(piece)
        if text:
            spans.append((start, start + len(text)))
            start += len(text)
    return spans


def matched(a, b):
    return sum(op.src_end - op.src_start for op in Indel.opcodes(a, b) if op.tag == "equal")


class Candidate:
    def __init__(self, start, end, core, hits, size, whole_sentence):
        self.start, self.end, self.core, self.hits = start, end, core, hits
        self.similarity = hits / max(size, end - start, 1)
        self.whole_sentence = whole_sentence
        self.level = None

    def weight(self):
        return self.hits + self.similarity

    def placed(self):
        return self.end - self.start if self.level == "full" else self.hits

    def rank(self):
        return self.level == "full", self.hits, self.whole_sentence, self.similarity


def best_window(text, target):
    found = fuzz.partial_ratio_alignment(text, target)
    if found is None:
        return None
    best = None
    for left in range(-2, 3):
        for right in range(-2, 3):
            start, end = max(0, found.dest_start + left), min(len(target), found.dest_end + right)
            if end - start < 1:
                continue
            hits = matched(text, target[start:end])
            score = (hits, -abs((end - start) - len(text)))
            if best is None or score > best[0]:
                best = (score, start, end, hits)
    return best[1:] if best else None


def core_candidate(text, target):
    window = best_window(text, target)
    if not window:
        return None
    start, end, _ = window
    ops = [op for op in Indel.opcodes(text, target[start:end]) if op.tag == "equal"]
    if not ops:
        return None
    left, right = ops[0].src_start, ops[-1].src_end
    span_start, span_end = start + ops[0].dest_start, start + ops[-1].dest_end
    if left == 1 or len(text) - right == 1 or right - left < max(3, 0.5 * len(text)):
        return None
    hits = matched(text[left:right], target[span_start:span_end])
    return Candidate(span_start, span_end, (left, right), hits, right - left, False)


def candidates(text, target, spans):
    found = []
    size = len(text)
    if size == 1:
        for match in re.finditer(re.escape(text), target):
            found.append(Candidate(match.start(), match.end(), (0, 1), 1, 1, False))
        return found
    for i in range(len(spans)):
        for j in range(i, min(i + 3, len(spans))):
            start, end = spans[i][0], spans[j][1]
            if 0.5 * size <= end - start <= 2 * size:
                found.append(Candidate(start, end, (0, size), matched(text, target[start:end]), size, True))
    window = best_window(text, target)
    if window:
        start, end, hits = window
        found.append(Candidate(start, end, (0, size), hits, size, False))
    whole = max((c.similarity for c in found), default=0)
    if whole < CAPTION_THRESHOLD:
        core = core_candidate(text, target)
        if core:
            found.append(core)
    return found


def classify(candidate):
    left, right = candidate.core
    if candidate.similarity >= CAPTION_THRESHOLD and candidate.hits >= min(2, right - left):
        candidate.level = "full"
    elif candidate.similarity >= MIX_THRESHOLD and candidate.hits >= 2:
        candidate.level = "mix"
    return candidate.level


def assign(options):
    memo = {}

    def best(i, last):
        if i == len(options):
            return 0, ()
        key = (i, last)
        if key not in memo:
            score, chosen = best(i + 1, last)
            result = (score, ((i, None),) + chosen)
            for c in options[i]:
                if c.start >= last:
                    score, chosen = best(i + 1, c.end)
                    if score + c.weight() > result[0]:
                        result = (score + c.weight(), ((i, c),) + chosen)
            memo[key] = result
        return memo[key]

    picked = {i: c for i, c in best(0, 0)[1] if c is not None}
    taken = [(c.start, c.end) for c in picked.values()]
    free = lambda c: all(c.end <= s or c.start >= e for s, e in taken)
    for i in sorted(range(len(options)), key=lambda i: -max((c.weight() for c in options[i]), default=0)):
        if i in picked:
            continue
        rest = [c for c in options[i] if free(c)]
        if rest:
            c = max(rest, key=Candidate.rank)
            picked[i] = c
            taken.append((c.start, c.end))
    return picked


def fill_gaps(picked, spans, target, others):
    owner = {}
    for i, c in picked.items():
        owner.update({pos: i for pos in range(c.start, c.end)})

    def reach(pos, stop, step):
        moved = 0
        while pos != stop and (pos - 1 if step < 0 else pos) not in owner and moved < 3:
            pos += step
            moved += 1
        return pos if pos == stop or (pos - 1 if step < 0 else pos) in owner else None

    for i, c in sorted(picked.items(), key=lambda pair: pair[1].start):
        if c.level != "full":
            continue
        first = next((a for a, b in spans if a <= c.start < b), c.start)
        last = next((b for a, b in spans if a < c.end <= b), c.end)
        start, end = reach(c.start, first, -1), reach(c.end, last, 1)
        start = c.start if start is None else start
        end = c.end if end is None else end
        gap = target[start:c.start] + target[c.end:end]
        if not gap or len(gap) > 2 or any(2 * matched(gap, text) >= len(gap) for text in others):
            continue
        owner.update({pos: i for pos in range(start, end)})
        c.start, c.end = start, end


def mixed_text(ocr, label_part):
    pieces = []
    for op in Indel.opcodes(normalize(ocr), normalize(label_part)):
        if op.tag == "equal":
            pieces.append(label_part[op.dest_start:op.dest_end])
        elif op.tag == "delete":
            pieces.append(ocr[op.src_start:op.src_end])
    return "".join(pieces)


def align_caption(items, caption, ask=None):
    label = clean_label(caption)
    target = normalize(label)
    spans = sentences(caption) or ([(0, len(label))] if label else [])
    texts = [normalize(item["text"]) for item in items]
    pool = [candidates(text, target, spans) if target and text else [] for text in texts]
    options = [sorted((c for c in found if classify(c)), key=Candidate.rank, reverse=True) for found in pool]
    picked = assign(options)
    asked = set()
    if ask:
        for i, c in picked.items():
            if c.level != "mix":
                continue
            left, right = c.core
            if ask(items[i]["box"], items[i]["text"][left:right], label[c.start:c.end]) == "B":
                c.level = "full"
                asked.add(i)
    fill_gaps(picked, spans, target, [texts[i] for i in range(len(items)) if i not in picked])
    lines, used = [], 0
    for i, item in enumerate(items):
        ocr = item["text"]
        c = picked.get(i)
        best = max(pool[i], key=lambda x: x.similarity, default=None)
        if c is None:
            text, source = ocr, "model"
        else:
            left, right = c.core
            part = label[c.start:c.end]
            if c.level == "full":
                text = ocr[:left] + part + ocr[right:]
                source = "caption (model chọn)" if i in asked else \
                    "caption" if (left, right) == (0, len(ocr)) else "caption + model"
            else:
                text = ocr[:left] + mixed_text(ocr[left:right], part) + ocr[right:]
                source = "một phần caption"
            used += c.placed()
        similarity = c.similarity if c else (best.similarity if best else 0)
        lines.append({"text": text, "bounding_box": item["box"], "ocr": ocr, "source": source,
                      "similarity": round(similarity * 100)})
    score = round(used / len(label) * 100, 2) if label else 0.0
    return lines, score


def process_image(record, image_path, refine_with_model=REFINE_WITH_MODEL, api=None):
    caption = record.get("label", "")
    label = clean_label(caption)
    with Image.open(image_path) as image:
        width, height = image.size
    items = detect_lines(image_path, width, height, api)
    ask = None
    if refine_with_model:
        def ask(box, ocr, caption_text):
            return choose_text(image_path, box, ocr, caption_text, api)
    lines, score = align_caption(items, caption, ask)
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


def box_text(result):
    return "".join(gt["text"] for gt in result["ground_truth"])


def gt_string(result):
    return result.get("ground_truth_text") or box_text(result)


def output_pairs(result):
    return [("image", result["image"]), ("post_id", result.get("post_id", "")), ("url", result.get("url", "")),
            ("ground_truth", gt_string(result)),
            ("verify", result["verify"]), ("percentage", result["percentage"]),
            ("label", result.get("label", "")), ("ground_truth", result["ground_truth"])]


def to_json(result, indent=None):
    pairs = output_pairs(result)
    if indent is None:
        return "{" + ", ".join(f'"{key}": {json.dumps(value, ensure_ascii=False)}' for key, value in pairs) + "}"
    pad = " " * indent
    body = ",\n".join(f'{pad}"{key}": ' + json.dumps(value, ensure_ascii=False, indent=indent).replace("\n", "\n" + pad)
                      for key, value in pairs)
    return "{\n" + body + "\n}"


def from_pairs(pairs):
    row, text = {}, None
    for key, value in pairs:
        if key == "ground_truth" and isinstance(value, str):
            text = value
        else:
            row[key] = value
    if text is not None and isinstance(row.get("ground_truth"), list) and text != box_text(row):
        row["ground_truth_text"] = text
    return row
