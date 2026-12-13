import json
import re
import unicodedata
from collections import Counter

from PIL import Image

from common import clean_label, normalize, normalize_char
from config import REFINE_WITH_MODEL, VERIFY_THRESHOLD
from ocr import choose_text, detect_lines

SENTENCE_BREAK = re.compile(r"[\r\n。．.，,、；;！!？?：:「」『』《》〈〉()（）\[\]【】\s]+")

# Trọng số dóng cục bộ (Smith-Waterman): khớp +2, đọc sai 1 chữ -1, thiếu/thừa 1 chữ -1.5
MATCH_SCORE = 2.0
MISMATCH_PENALTY = -1.0
GAP_PENALTY = -1.5


def sentences(caption):
    """Tách caption thành các khoảng (start, end) trên chuỗi label đã lọc chữ Hán-Nôm."""
    spans, start = [], 0
    for piece in SENTENCE_BREAK.split(unicodedata.normalize("NFC", caption or "")):
        text = clean_label(piece)
        if text:
            spans.append((start, start + len(text)))
            start += len(text)
    return spans


def sentence_bounds(spans, start, end):
    """Trả về ranh giới câu caption chứa đoạn [start, end)."""
    first = next((a for a, b in spans if a <= start < b), start)
    last = next((b for a, b in spans if a < end <= b), end)
    return first, last


def lcs_len(a, b):
    """Độ dài dãy con chung dài nhất giữa hai chuỗi ngắn."""
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for ca in a:
        curr = [0]
        for j, cb in enumerate(b, 1):
            curr.append(prev[j - 1] + 1 if ca == cb else max(prev[j], curr[-1]))
        prev = curr
    return prev[-1]


class Match:
    def __init__(self, o_start, o_end, c_start, c_end, hits, level="full"):
        self.o_start, self.o_end = o_start, o_end
        self.c_start, self.c_end = c_start, c_end
        self.hits = hits
        self.level = level  # "full" (thay bằng caption) hoặc "check" (chờ model xác nhận)

    @property
    def similarity(self):
        return self.hits / max(self.o_end - self.o_start, self.c_end - self.c_start, 1)

    @property
    def weight(self):
        return self.hits + self.similarity


def local_align(ocr, target, blocked):
    """Dóng cục bộ Smith-Waterman giữa 1 box OCR và caption (bỏ qua vị trí đã bị chiếm)."""
    m, n = len(ocr), len(target)
    if not m or not n:
        return None
    H = [[0.0] * (n + 1) for _ in range(m + 1)]
    P = [[0] * (n + 1) for _ in range(m + 1)]  # 1: chéo, 2: lên (OCR thừa), 3: trái (OCR thiếu)
    best_score, best_pos = 0.0, (0, 0)

    for i in range(1, m + 1):
        oi = ocr[i - 1]
        Hi, Hi1, Pi = H[i], H[i - 1], P[i]
        for j in range(1, n + 1):
            if blocked[j - 1]:
                continue
            diag = Hi1[j - 1] + (MATCH_SCORE if oi == target[j - 1] else MISMATCH_PENALTY)
            up = Hi1[j] + GAP_PENALTY
            left = Hi[j - 1] + GAP_PENALTY
            val, move = 0.0, 0
            if diag > val:
                val, move = diag, 1
            if up > val:
                val, move = up, 2
            if left > val:
                val, move = left, 3
            Hi[j], Pi[j] = val, move
            if val > best_score:
                best_score, best_pos = val, (i, j)

    if best_score <= 0:
        return None
    i, j = best_pos
    o_end, c_end = i, j
    hits = 0
    while i > 0 and j > 0 and H[i][j] > 0:
        move = P[i][j]
        if move == 1:
            if ocr[i - 1] == target[j - 1]:
                hits += 1
            i -= 1
            j -= 1
        elif move == 2:
            i -= 1
        else:
            j -= 1
    return i, o_end, j, c_end, hits


def snap_single_edge_typo(o_start, o_end, c_start, c_end, ocr_len, spans):
    """Nếu đầu hoặc cuối box còn đúng 1 chữ OCR đọc sai nằm trong cùng câu caption, kéo khớp chữ đó vào."""
    first, last = sentence_bounds(spans, c_start, c_end)
    if o_start == 1 and c_start > first:
        o_start -= 1
        c_start -= 1
    if ocr_len - o_end == 1 and c_end < last:
        o_end += 1
        c_end += 1
    return o_start, o_end, c_start, c_end


def classify_match(o_start, o_end, c_start, c_end, hits, ocr_len):
    """Đánh giá độ tin cậy của đoạn khớp:
    - Cứu được các trường hợp OCR đọc sai/thiếu/thừa 1-2 chữ trong câu dài (>= 4 chữ).
    - Tránh gán nhầm 1-2 chữ lẻ (vd: '年書') vào lạc khoản dài.
    """
    span_len = max(o_end - o_start, c_end - c_start, 1)
    sim = hits / span_len
    whole_box = (o_start == 0 and o_end == ocr_len)

    # Khớp đủ dài (>= 3 chữ) và độ giống cao (>= 70%): sửa lỗi 1-2 chữ (vd: 3/4, 4/5, 5/6, 5/7)
    if hits >= 3 and sim >= 0.70:
        return "full"
    # Khớp 2 chữ: chỉ tin chắc khi khớp trọn vẹn cả box 2 chữ (vd: '利誘'), không lấy 2 chữ lẻ trong lạc khoản
    if hits == 2 and whole_box and sim >= 0.85:
        return "full"
    # Vùng trung bình (vd: 2/3, 2/4 cả box hoặc >= 3 chữ đạt >= 50%): để model kiểm chứng nếu bật
    if sim >= 0.50 and (hits >= 3 or (hits == 2 and whole_box)):
        return "check"
    return None


def find_candidates(ocr, target, spans, total_boxes, max_k=3):
    """Tìm tối đa max_k đoạn caption không chồng lấn khớp tốt nhất với 1 box."""
    if not ocr or not target:
        return []
    # Ảnh chỉ có đúng 1 box 1 chữ (vd: tranh chữ '福') và khớp trọn 1 câu 1 chữ trong caption
    if len(ocr) == 1:
        if total_boxes == 1:
            return [Match(0, 1, s, e, 1, "full") for s, e in spans if e - s == 1 and target[s:e] == ocr]
        return []

    found, blocked = [], [False] * len(target)
    for _ in range(max_k):
        res = local_align(ocr, target, blocked)
        if not res:
            break
        o_s, o_e, c_s, c_e, hits = res
        for pos in range(c_s, c_e):
            blocked[pos] = True
        o_s2, o_e2, c_s2, c_e2 = snap_single_edge_typo(o_s, o_e, c_s, c_e, len(ocr), spans)
        level = classify_match(o_s2, o_e2, c_s2, c_e2, hits, len(ocr))
        if level:
            found.append(Match(o_s2, o_e2, c_s2, c_e2, hits, level))
        else:
            level = classify_match(o_s, o_e, c_s, c_e, hits, len(ocr))
            if level:
                found.append(Match(o_s, o_e, c_s, c_e, hits, level))
    return found


def assign_non_overlapping(options):
    """Chọn tổ hợp ghép box -> caption không trùng lặp, ưu tiên thuận thứ tự đọc."""
    memo = {}

    def best(i, last):
        if i == len(options):
            return 0.0, ()
        key = (i, last)
        if key not in memo:
            score, chosen = best(i + 1, last)
            res = (score, ((i, None),) + chosen)
            for m in options[i]:
                if m.c_start >= last:
                    s2, c2 = best(i + 1, m.c_end)
                    if s2 + m.weight > res[0]:
                        res = (s2 + m.weight, ((i, m),) + c2)
            memo[key] = res
        return memo[key]

    picked = {i: m for i, m in best(0, 0)[1] if m is not None}
    taken = [(m.c_start, m.c_end) for m in picked.values()]
    is_free = lambda m: all(m.c_end <= s or m.c_start >= e for s, e in taken)
    for i in sorted(range(len(options)), key=lambda idx: -max((m.weight for m in options[idx]), default=0.0)):
        if i in picked:
            continue
        free_opts = [m for m in options[i] if is_free(m)]
        if free_opts:
            chosen = max(free_opts, key=lambda m: (m.level == "full", m.weight))
            picked[i] = chosen
            taken.append((chosen.c_start, chosen.c_end))
    return picked


def rescue_neighbors(picked, spans, target, items):
    """Box chưa khớp nằm sát một box đã khớp chắc chắn (model đọc sai phần lớn, vd 盛迫 cạnh 利誘 -> 威迫):
    phần còn lại của cùng câu caption chưa ai dùng, dài ĐÚNG bằng số chữ model đọc và trùng ít nhất 1 chữ (>= 40%)
    thì lấy phần đó. Không thêm, không bớt chữ so với model."""
    owner = {pos for m in picked.values() for pos in range(m.c_start, m.c_end)}
    for i, item in enumerate(items):
        if i in picked or not item["text"]:
            continue
        ocr = normalize(item["text"])
        span = None
        nxt, prv = picked.get(i + 1), picked.get(i - 1)
        if nxt and nxt.level == "full":
            first, _ = sentence_bounds(spans, nxt.c_start, nxt.c_end)
            span = (first, nxt.c_start)
        if (not span or span[1] - span[0] != len(ocr)) and prv and prv.level == "full":
            _, last = sentence_bounds(spans, prv.c_start, prv.c_end)
            span = (prv.c_end, last)
        if not span or span[1] - span[0] != len(ocr) or any(pos in owner for pos in range(*span)):
            continue
        hits = lcs_len(ocr, target[span[0]:span[1]])
        if hits >= 1 and hits / len(ocr) >= 0.4:
            picked[i] = Match(0, len(ocr), span[0], span[1], hits, "full")
            owner.update(range(*span))


def caption_percentage(ground_truth, label):
    """Tỉ lệ chữ của ground_truth có trong caption (label sạch), mỗi chữ caption chỉ tính một lần;
    không phân biệt phồn thể / giản thể."""
    gt = normalize(clean_label(ground_truth))
    if not gt:
        return 0.0
    found = sum((Counter(gt) & Counter(normalize(clean_label(label)))).values())
    return round(found / len(gt) * 100, 2)


def align_caption(items, caption, ask=None):
    label = clean_label(caption)
    target = normalize(label)
    spans = sentences(caption) or ([(0, len(label))] if label else [])

    # Bước 1: Dóng cục bộ từng box với caption và chọn tổ hợp không chồng lấn
    options = [find_candidates(normalize(it["text"]), target, spans, len(items)) for it in items]
    picked = assign_non_overlapping(options)

    # Bước 2: Xác minh các box ở ngưỡng trung bình ("check") nếu bật refine_with_model, không thì bỏ
    for i, m in list(picked.items()):
        if m.level != "check":
            continue
        if ask and ask(items[i]["box"], items[i]["text"][m.o_start:m.o_end], label[m.c_start:m.c_end]) == "B":
            m.level = "full"
        else:
            del picked[i]

    # Bước 3: Cứu box hàng xóm bị model đọc sai (chỉ thay đúng số chữ model đã đọc)
    rescue_neighbors(picked, spans, target, items)

    # Bước 4: Phần chữ chưa khớp cả đoạn: chữ nào trùng một chữ caption chưa dùng thì lấy theo mặt chữ caption
    owner = {pos for m in picked.values() for pos in range(m.c_start, m.c_end)}
    free = {}
    for pos, ch in enumerate(target):
        if pos not in owner:
            free.setdefault(ch, []).append(pos)
    cursor = [0]

    def take(text):
        out, mask, used = [], [], []
        for ch in text:
            spots = free.get(normalize_char(ch))
            if not spots:
                out.append(ch)
                mask.append("0")
                continue
            pos = next((p for p in spots if p >= cursor[0]), spots[0])
            spots.remove(pos)
            cursor[0] = pos + 1
            out.append(label[pos])
            mask.append("1")
            used.append(pos)
        return "".join(out), "".join(mask), used

    # Tạo ground_truth từng dòng; nguồn chữ theo kết quả: toàn bộ chữ từ caption / một phần / không chữ nào
    lines = []
    for i, item in enumerate(items):
        ocr = item["text"]
        m = picked.get(i)
        if m is None:
            text, mask, used = take(ocr)
        else:
            head, head_mask, head_used = take(ocr[:m.o_start])
            cursor[0] = m.c_end
            tail, tail_mask, tail_used = take(ocr[m.o_end:])
            text = head + label[m.c_start:m.c_end] + tail
            mask = head_mask + "1" * (m.c_end - m.c_start) + tail_mask
            used = head_used + list(range(m.c_start, m.c_end)) + tail_used
        if text and "0" not in mask:
            source = "caption"
        else:
            source = "caption + model" if "1" in mask else "model"
        lines.append({"text": text, "bounding_box": item["box"], "ocr": ocr, "source": source, "caption_mask": mask,
                      "caption_pos": used})

    score = caption_percentage("".join(line["text"] for line in lines), label)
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
