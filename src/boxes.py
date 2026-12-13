import numpy as np
from PIL import Image

from seals import color_masks, to_pixels


def otsu(values):
    hist = np.bincount(values.ravel(), minlength=256).astype(np.float64)
    prob = hist / max(hist.sum(), 1.0)
    omega = np.cumsum(prob)
    mu = np.cumsum(prob * np.arange(256))
    between = (mu[-1] * omega - mu) ** 2 / np.maximum(omega * (1 - omega), 1e-12)
    return int(np.argmax(between))


def smooth(values, k):
    """Trung bình trượt cửa sổ 2k+1, hai đầu lặp giá trị biên (không kéo thấp giá trị ở mép)."""
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0 or k < 1:
        return values
    return np.convolve(np.pad(values, k, mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), mode="valid")


def runs(flags):
    padded = np.concatenate(([False], np.asarray(flags, dtype=bool), [False])).astype(np.int8)
    diff = np.diff(padded)
    return list(zip(np.nonzero(diff == 1)[0], np.nonzero(diff == -1)[0]))


def blobs(line, gap):
    """Các cụm nét liên tiếp ngay sau box, dừng ở khoảng trống dài hơn gap."""
    found, start, blank = [], None, 0
    for i, has in enumerate(line):
        if has:
            if start is None:
                start = i
            blank = 0
        else:
            if start is not None:
                found.append((start, i))
                start = None
            blank += 1
            if blank > gap:
                return found
    if start is not None:
        found.append((start, len(line)))
    return found


class Ink:
    """Ảnh xám + vùng có màu (dấu mộc), dùng để tìm nét mực trong và quanh từng box."""

    def __init__(self, image_path):
        with Image.open(image_path) as image:
            rgb = image.convert("RGB")
        self.width, self.height = rgb.size
        self.rgb = np.asarray(rgb, dtype=np.float64)
        self.gray = np.asarray(rgb.convert("L"), dtype=np.uint8)
        chroma = self.rgb.max(axis=2) - self.rgb.min(axis=2)
        self.colored = color_masks(rgb)[0] | (chroma > 40)

    def pixels(self, box):
        y0, x0, y1, x1 = to_pixels(box, self.width, self.height)
        return max(0, y0), max(0, x0), min(self.height, y1), min(self.width, x1)

    def to_box(self, y0, x0, y1, x1):
        return [round(y0 * 1000 / self.height), round(x0 * 1000 / self.width),
                round(y1 * 1000 / self.height), round(x1 * 1000 / self.width)]

    def rule(self, y0, x0, y1, x1):
        """Ngưỡng tách mực/nền lấy trên box nới rộng 10%; None nếu vùng không đủ tương phản."""
        dy, dx = (y1 - y0) // 10 + 2, (x1 - x0) // 10 + 2
        area = (slice(max(0, y0 - dy), y1 + dy), slice(max(0, x0 - dx), x1 + dx))
        region = self.gray[area]
        if region.size < 100:
            return None
        threshold = otsu(region)
        low = region <= threshold
        dark_text = low.mean() < 0.5
        ink = low if dark_text else ~low
        if not ink.any() or ink.all() or ink.mean() > 0.45:
            return None
        if abs(float(region[ink].mean()) - float(region[~ink].mean())) < 40:
            return None
        colored_text = float(self.colored[area][ink].mean()) >= 0.3
        return threshold, dark_text, colored_text

    def mask(self, rule, y0, x0, y1, x1):
        threshold, dark_text, colored_text = rule
        region = self.gray[y0:y1, x0:x1]
        mask = region <= threshold if dark_text else region > threshold
        if not colored_text:
            mask &= ~self.colored[y0:y1, x0:x1]
        return mask

    def paper(self, rule, y0, x0, y1, x1):
        """Độ sáng (trung vị) của nền, tức phần không phải mực, trong vùng."""
        threshold, dark_text, _ = rule
        region = self.gray[y0:y1, x0:x1]
        background = region > threshold if dark_text else region <= threshold
        return float(np.median(region[background])) if background.any() else None

    def tone(self, rule, y0, x0, y1, x1):
        """Độ ngả đỏ và độ đậm màu (trung vị) của nét mực trong vùng, tính cả nét có màu."""
        threshold, dark_text, _ = rule
        region = self.gray[y0:y1, x0:x1]
        mask = region <= threshold if dark_text else region > threshold
        if not mask.any():
            return None
        pixels = self.rgb[y0:y1, x0:x1][mask]
        redness = pixels[:, 0] - np.maximum(pixels[:, 1], pixels[:, 2])
        chroma = pixels.max(axis=1) - pixels.min(axis=1)
        return float(np.median(redness)), float(np.median(chroma))


def is_vertical(ink, box, hint):
    y0, x0, y1, x1 = ink.pixels(box)
    ratio = (y1 - y0) / max(1, x1 - x0)
    if ratio >= 1.3:
        return True
    if ratio <= 1 / 1.3:
        return False
    return hint


def split_lines(ink, item, vertical):
    """Box gộp nhiều cột (hoặc nhiều dòng): tách theo khe trống chạy suốt box giữa các cột/dòng."""
    y0, x0, y1, x1 = ink.pixels(item["box"])
    n = len(item["text"])
    along, across = (y1 - y0, x1 - x0) if vertical else (x1 - x0, y1 - y0)
    if n < 4 or along < 8 or across < 1.5 * along / n:
        return [item]
    rule = ink.rule(y0, x0, y1, x1)
    if rule is None:
        return [item]
    mask = ink.mask(rule, y0, x0, y1, x1)
    profile = mask.sum(axis=0 if vertical else 1).astype(np.float64)
    k = max(1, round(across * 0.015))
    profile = smooth(profile, k)
    total = profile.sum()
    if total <= 0:
        return [item]
    lanes = []
    for a, b in runs(profile > 0.04 * profile.max()):
        lane = mask[:, a:b] if vertical else mask[a:b, :]
        filled = np.nonzero(lane.any(axis=1 if vertical else 0))[0]
        if profile[a:b].sum() >= 0.12 * total and filled.size and filled[-1] - filled[0] >= 0.3 * along:
            lanes.append((a, b))
    if len(lanes) < 2 or n < 2 * len(lanes):
        return [item]
    cuts = [0] + [(lanes[i][1] + lanes[i + 1][0]) // 2 for i in range(len(lanes) - 1)] + [across]
    parts = []
    for a, b in zip(cuts, cuts[1:]):
        part = mask[:, a:b] if vertical else mask[a:b, :]
        filled = np.nonzero(part.any(axis=1 if vertical else 0))[0]
        length = filled[-1] - filled[0] + 1 if filled.size else 1
        box = ink.to_box(y0, x0 + a, y1, x0 + b) if vertical else ink.to_box(y0 + a, x0, y0 + b, x1)
        parts.append((box, length))
    if vertical:
        parts.reverse()
    weights = np.array([length for _, length in parts], dtype=np.float64)
    shares = weights / weights.sum() * n
    counts = np.maximum(1, np.floor(shares).astype(int))
    for i in np.argsort(-(shares - np.floor(shares))):
        if counts.sum() >= n:
            break
        counts[i] += 1
    while counts.sum() > n:
        counts[int(np.argmax(counts))] -= 1
    result, start = [], 0
    for (box, _), count in zip(parts, counts):
        result.append({"text": item["text"][start:start + count], "box": box, "check": True, "part": True})
        start += count
    return result


def join_pieces(ink, items, directions):
    """Model đôi khi tách một cột thành nhiều đoạn trên/dưới (vd tiêu đề 《飲酒》柳宗元 | 唐代): hai box dọc cùng làn,
    bề ngang gần bằng nhau, cách nhau không quá 1,2 bề ngang, cùng màu nền, không có box hay đường kẻ (ô bảng) chen giữa
    thì ghép lại."""
    items, directions = list(items), list(directions)
    joined = True
    while joined:
        joined = False
        pixels = [ink.pixels(item["box"]) for item in items]
        for i, j in ((i, j) for i in range(len(items)) for j in range(len(items)) if i != j):
            if not (directions[i] and directions[j]) or not items[i]["text"] or not items[j]["text"]:
                continue
            a, b = pixels[i], pixels[j]
            wa, wb = a[3] - a[1], b[3] - b[1]
            gap = b[0] - a[2]
            if min(wa, wb) < 0.6 * max(wa, wb) or min(a[3], b[3]) - max(a[1], b[1]) < 0.6 * min(wa, wb):
                continue
            if not -0.2 * max(wa, wb) <= gap <= 1.2 * max(wa, wb):
                continue
            lane = (min(a[2], b[0]), max(a[1], b[1]), max(a[2], b[0]), min(a[3], b[3]))
            if any(k not in (i, j) and inside(lane, p) > 0.2 for k, p in enumerate(pixels)):
                continue
            rule_a, rule_b = ink.rule(*a), ink.rule(*b)
            if rule_a is None or rule_b is None or rule_a[1] != rule_b[1]:
                continue
            paper_a, paper_b = ink.paper(rule_a, *a), ink.paper(rule_b, *b)
            if paper_a is None or paper_b is None or abs(paper_a - paper_b) >= 35:
                continue
            band = ink.gray[max(0, lane[0] - 3):lane[2] + 3, lane[1]:lane[3]].astype(np.float64)
            line = band < paper_a - 30 if rule_a[1] else band > paper_a + 30
            if line.size and (line.mean(axis=1) >= 0.85).any():
                continue
            first, second = items[i], items[j]
            box = [min(first["box"][0], second["box"][0]), min(first["box"][1], second["box"][1]),
                   max(first["box"][2], second["box"][2]), max(first["box"][3], second["box"][3])]
            origins = [x.get("origin") or x["box"] for x in (first, second)]
            origin = [min(o[0] for o in origins), min(o[1] for o in origins),
                      max(o[2] for o in origins), max(o[3] for o in origins)]
            items[i] = {**first, "text": first["text"] + second["text"], "box": box, "origin": origin,
                        "check": bool(first.get("check") or second.get("check"))}
            del items[j], directions[j]
            joined = True
            break
    return items, directions


def fit_box(ink, item, vertical, others):
    """Theo chiều đọc: cắt khoảng trống thừa và cụm khác màu mực (dấu mộc, hình vẽ) ở hai đầu box; nối thêm chữ bị
    cắt ngay sát mép box (box chứa ít chữ hơn text thì cho nối xa hơn); dừng ở dấu mộc, viền khung, chỗ đổi màu nền,
    box khác."""
    y0, x0, y1, x1 = ink.pixels(item["box"])
    rule = ink.rule(y0, x0, y1, x1)
    if rule is None:
        return item
    a0, a1, c0, c1 = (y0, y1, x0, x1) if vertical else (x0, x1, y0, y1)
    limit = ink.height if vertical else ink.width
    across = c1 - c0
    if across < 4 or a1 - a0 < 4:
        return item

    def lines(start, end):
        start, end = max(0, start), min(limit, end)
        if end <= start:
            return np.zeros(0, dtype=bool)
        mask = ink.mask(rule, start, c0, end, c1) if vertical else ink.mask(rule, c0, start, c1, end)
        return mask.sum(axis=1 if vertical else 0) >= max(1, round(0.01 * across))

    base = ink.tone(rule, y0, x0, y1, x1)
    base_paper = ink.paper(rule, y0, x0, y1, x1)

    def same_ink(s, e):
        area = (s, c0, e, c1) if vertical else (c0, s, c1, e)
        added, added_paper = ink.tone(rule, *area), ink.paper(rule, *area)
        if None in (base, added, base_paper, added_paper) or abs(added_paper - base_paper) >= 35:
            return False
        redder, deeper = added[0] - base[0], added[1] - base[1]
        return redder < 8 and deeper < 25 and max(abs(redder), abs(deeper)) < 40

    def text_like(s, e):
        if not same_ink(s, e):
            return False
        mask = ink.mask(rule, s, c0, e, c1) if vertical else ink.mask(rule, c0, s, c1, e)
        if mask.mean() > 0.6:
            return False
        filled = np.nonzero(mask.sum(axis=0 if vertical else 1) >= max(1, 0.1 * (e - s)))[0]
        if filled.size:
            blob = mask[:, filled[0]:filled[-1] + 1] if vertical else mask[filled[0]:filled[-1] + 1, :]
            if 0.6 <= (e - s) / (filled[-1] - filled[0] + 1) <= 1.7 and blob.mean() >= 0.55:
                return False
        return True

    inner = lines(a0, a1)
    filled = np.nonzero(inner)[0]
    if filled.size == 0:
        return item
    first, last = filled[0], filled[-1] + 1
    if rule[1] and base is not None:
        parts = []
        for a, b in blobs(inner, a1 - a0):
            if parts and a - parts[-1][1] < 0.15 * across:
                parts[-1] = (parts[-1][0], b)
            else:
                parts.append((a, b))
        parts = [(a, b) for a, b in parts if b - a >= 0.1 * across]
        for side in (-1, 0):
            if len(parts) < 2:
                break
            a, b = parts[side]
            near = parts[side - 1] if side == -1 else parts[1]
            spaced = (a - near[1]) if side == -1 else (near[0] - b)
            tone = ink.tone(rule, a0 + a, c0, a0 + b, c1) if vertical else ink.tone(rule, c0, a0 + a, c1, a0 + b)
            if tone is not None and tone[0] - base[0] >= 20 and b - a <= 1.2 * across and spaced >= 0.15 * across:
                parts.pop(side)
                if side == -1:
                    last = parts[-1][1]
                else:
                    first = parts[0][0]
    pad = max(2, round(0.06 * across))
    start, end = a0, a1
    if first - pad >= 0.2 * across:
        start = a0 + first - pad
    if (a1 - a0) - last - pad >= 0.2 * across:
        end = a0 + last + pad

    n = len(item["text"])
    trusted = not item.get("check") and n <= 2 * (a1 - a0) / across + 1
    need_more = trusted and n >= 2 and end - start < 0.8 * n * across
    forward, backward = limit, 0
    for oy0, ox0, oy1, ox1 in others:
        o_a0, o_a1, o_c0, o_c1 = (oy0, oy1, ox0, ox1) if vertical else (ox0, ox1, oy0, oy1)
        if min(c1, o_c1) - max(c0, o_c0) < 0.3 * across:
            continue
        if o_a0 >= a0 + (a1 - a0) // 2:
            forward = min(forward, o_a0)
        elif o_a1 <= a0 + (a1 - a0) // 2:
            backward = max(backward, o_a1)
    gap = round((0.6 if need_more else 0.35) * across)
    reach = n * across if need_more else round(1.6 * across)

    def reach_out(origin, line, step):
        last = 0
        for a, b in blobs(line, gap):
            if b == len(line) or b > reach or b - a > 1.6 * across:
                break
            if b - a < 0.15 * across:
                continue
            s, e = (origin + a, origin + b) if step > 0 else (origin - b, origin - a)
            if not text_like(s, e):
                break
            last = b
        return last

    grow = reach_out(end, lines(end, min(forward, end + reach + gap + 1)), 1)
    if grow:
        end = min(forward, end + grow + pad)
    back = reach_out(start, lines(max(backward, start - reach - gap - 1), start)[::-1], -1)
    if back:
        start = max(backward, start - back - pad)

    if (start, end) == (a0, a1):
        return item
    box = ink.to_box(start, c0, end, c1) if vertical else ink.to_box(c0, start, c1, end)
    return {**item, "box": box}


def widen(raw, a, b, tip, stop):
    left, right = a, b
    while left > 0 and a - left < stop and raw[left - 1] >= tip:
        left -= 1
    while right < len(raw) and right - b < stop and raw[right] >= tip:
        right += 1
    return left, right


def align_lines(ink, items, directions):
    """Model hay chia các cột đều nhau nên box lệch khỏi cột thật. Ranh giới giữa hai cột (hoặc hai dòng) liền nhau
    được dời vào khe ít mực nhất; mép không có cột bên cạnh thì lấy theo làn mực của chính cột đó (cột dọc được dời
    tối đa nửa bề ngang, dòng ngang chỉ cắt phần trống)."""
    boxes = [list(ink.pixels(item["box"])) for item in items]
    result = [dict(item) for item in items]
    for vertical in (True, False):
        def span(i):
            y0, x0, y1, x1 = boxes[i]
            return (y0, y1, x0, x1) if vertical else (x0, x1, y0, y1)

        def profile(rule, a0, a1, c0, c1):
            if c1 <= c0 or a1 <= a0:
                return np.zeros(0)
            mask = ink.mask(rule, a0, c0, a1, c1) if vertical else ink.mask(rule, c0, a0, c1, a1)
            return mask.sum(axis=0 if vertical else 1).astype(np.float64)

        limit = ink.width if vertical else ink.height
        lines = [i for i, v in enumerate(directions) if v == vertical
                 and span(i)[1] - span(i)[0] >= 1.2 * max(1, span(i)[3] - span(i)[2])]
        rules = {i: ink.rule(*boxes[i]) for i in lines}
        lines = sorted((i for i in lines if rules[i] is not None), key=lambda i: span(i)[2] + span(i)[3])
        edges, cuts = {}, set()
        for n, i in enumerate(lines):
            a0, a1, c0, c1 = span(i)
            for j in lines[n + 1:]:
                b0, b1, d0, d1 = span(j)
                width = ((c1 - c0) + (d1 - d0)) / 2
                if min(a1, b1) - max(a0, b0) < 0.5 * min(a1 - a0, b1 - b0):
                    continue
                if d0 - c1 > 0.6 * width or (i, 1) in edges or (j, 0) in edges:
                    break
                middle = (c1 + d0) / 2
                lo = round(max((c0 + c1) / 2 + 0.15 * (c1 - c0), middle - 0.45 * width))
                hi = round(min((d0 + d1) / 2 - 0.15 * (d1 - d0), middle + 0.45 * width))
                raw = profile(rules[i], max(a0, b0), min(a1, b1), lo, hi)
                if raw.size < 2:
                    break
                k = max(1, round(width * 0.04))
                level = smooth(raw, k)
                distance = (np.arange(raw.size) + lo - middle) / (0.45 * width)
                lowest = int(np.argmin(level + 0.3 * max(level.max(), 1.0) * distance ** 2))
                flat = level <= level[lowest] + 0.02 * max(level.max(), 1.0)
                left = right = lowest
                while left > 0 and flat[left - 1]:
                    left -= 1
                while right < len(flat) - 1 and flat[right + 1]:
                    right += 1
                cut = lo + (left + right) // 2
                edges[(i, 1)] = edges[(j, 0)] = cut
                cuts.update({(i, 1), (j, 0)})
                break
        for i in lines:
            a0, a1, c0, c1 = span(i)
            width = c1 - c0
            tip = max(1, round(0.01 * (a1 - a0)))
            center = (c0 + c1) // 2
            pad = max(2, round(0.03 * width))
            pads = {}
            for side in (0, 1):
                if (i, side) not in cuts:
                    continue
                edge = edges[(i, side)]
                raw = profile(rules[i], a0, a1, min(edge, center), max(edge, center))
                raw = raw[::-1] if side == 1 else raw
                moved = 0
                while moved < min(len(raw), 0.3 * width) and raw[moved] < tip:
                    moved += 1
                edges[(i, side)] = edge + moved if side == 0 else edge - moved
                pads[side] = min(pad, moved)
            if len(pads) < 2:
                grow = round(0.5 * width) if vertical else 0
                w0 = edges[(i, 0)] if 0 in pads else max(0, c0 - grow)
                w1 = edges[(i, 1)] if 1 in pads else min(limit, c1 + grow)
                raw = profile(rules[i], a0, a1, w0, w1)
                k = max(1, round(width * 0.08))
                level = smooth(raw, k)
                best, overlap = None, 0
                if raw.size and level.max() > 0:
                    for lo, hi in runs(level > 0.12 * level.max()):
                        shared = min(hi, c1 - w0) - max(lo, c0 - w0)
                        if shared > overlap:
                            best, overlap = (lo, hi), shared
                if best is not None:
                    lo, hi = widen(raw, best[0], best[1], tip, round(0.15 * width))
                    if 0.45 * width <= hi - lo <= 1.8 * width and overlap >= 0.4 * min(hi - lo, width):
                        if 0 not in pads:
                            edges[(i, 0)], pads[0] = w0 + lo, pad
                        if 1 not in pads:
                            edges[(i, 1)], pads[1] = w0 + hi, pad
                for side in (0, 1):
                    if side not in pads:
                        edges[(i, side)], pads[side] = (c1 if side == 1 else c0), 0
            n0, n1 = max(0, edges[(i, 0)] - pads[0]), min(limit, edges[(i, 1)] + pads[1])
            if not 0.4 * width <= n1 - n0 <= 1.8 * width:
                continue
            if abs(n0 - c0) < 0.06 * width and abs(n1 - c1) < 0.06 * width:
                continue
            box = ink.to_box(a0, n0, a1, n1) if vertical else ink.to_box(n0, a0, n1, a1)
            result[i] = {**result[i], "box": box}
    return result


def find_missing(ink, items, directions):
    """Cột chữ model bỏ sót: làn mực chưa có box nằm giữa hoặc sát các cột đã có (chỉ xét chữ dọc).
    Box mới chưa có chữ, được đánh dấu để cắt ra hỏi model đọc."""
    cols = [ink.pixels(item["box"]) for item, vertical in zip(items, directions) if vertical]
    if not cols:
        return []
    tallest = max(c[2] - c[0] for c in cols)
    main = sorted((c for c in cols if c[2] - c[0] >= 0.5 * tallest), key=lambda c: c[1])
    width = float(np.median([c[3] - c[1] for c in main]))
    top, bottom = min(c[0] for c in main), max(c[2] for c in main)
    if width < 6 or bottom - top < width:
        return []
    covered = np.zeros((ink.height, ink.width), dtype=bool)
    for item in items:
        y0, x0, y1, x1 = ink.pixels(item["box"])
        covered[max(0, y0 - 2):y1 + 2, max(0, x0 - 2):x1 + 2] = True
    rules = [ink.rule(*c) for c in main]
    peaks = [ink.mask(rule, *c).sum(axis=0).max() for c, rule in zip(main, rules) if rule is not None]
    if not peaks:
        return []
    ref = float(np.median(peaks))
    reach = round(1.2 * width)
    regions = [(max(0, main[0][1] - reach), main[0][1], 0)]
    for i in range(len(main) - 1):
        if main[i + 1][1] - main[i][3] >= 0.5 * width:
            regions.append((main[i][3], main[i + 1][1], i))
    regions.append((main[-1][3], min(ink.width, main[-1][3] + reach), len(main) - 1))
    found = []
    k = max(1, round(width * 0.04))
    for r0, r1, near in regions:
        rule = rules[near]
        if rule is None or r1 - r0 < 0.4 * width:
            continue
        base = ink.tone(rule, *main[near])
        mask = ink.mask(rule, top, r0, bottom, r1) & ~covered[top:bottom, r0:r1]
        raw = mask.sum(axis=0).astype(np.float64)
        profile = smooth(raw, k)
        for a, b in runs(profile > 0.15 * ref):
            a, b = widen(raw, a, b, max(1, round(0.01 * (bottom - top))), round(0.2 * width))
            if not 0.4 * width <= b - a <= 1.5 * width:
                continue
            rows = mask[:, a:b].any(axis=1)
            filled = np.nonzero(rows)[0]
            if filled.size == 0:
                continue
            first, last = filled[0], filled[-1] + 1
            if last - first < 0.3 * (bottom - top) or rows[first:last].mean() < 0.35:
                continue
            if not 0.03 <= mask[first:last, a:b].mean() <= 0.45:
                continue
            tone = ink.tone(rule, top + first, r0 + a, top + last, r0 + b)
            if base is None or tone is None or tone[0] - base[0] >= 8 or tone[1] - base[1] >= 25:
                continue
            pad = max(2, round(0.04 * width))
            py0, px0 = max(0, top + first - pad), max(0, r0 + a - pad)
            py1, px1 = min(ink.height, top + last + pad), min(ink.width, r0 + b + pad)
            covered[py0:py1, px0:px1] = True
            found.append({"text": "", "box": ink.to_box(py0, px0, py1, px1), "check": True})
    return found


def inside(a, b):
    """Tỉ lệ diện tích box a (pixel) nằm trong box b."""
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return inter / max(1, (a[2] - a[0]) * (a[3] - a[1]))


def box_iou(a, b):
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(1, union)


def fit_all(ink, items, directions):
    pixels = [ink.pixels(item["box"]) for item in items]
    return [fit_box(ink, item, vertical, [p for j, p in enumerate(pixels) if j != i])
            for i, (item, vertical) in enumerate(zip(items, directions))]


def refine_boxes(image_path, items):
    """Chỉnh box theo nét mực, không gọi API: tách box gộp nhiều cột/dòng, ghép các đoạn của cùng một cột,
    nối chữ bị cắt, kéo box về đúng cột, thêm cột bị bỏ sót, cắt khoảng trống.
    Box bị đổi nhiều so với box của model thì đánh dấu để đọc lại chữ."""
    if not items:
        return items
    ink = Ink(image_path)
    tall = sum(1 for item in items if is_vertical(ink, item["box"], False))
    hint = tall * 2 >= len(items)
    split, directions = [], []
    for item in items:
        vertical = is_vertical(ink, item["box"], hint)
        for part in split_lines(ink, {**item, "origin": item["box"]}, vertical):
            split.append(part)
            directions.append(vertical)

    if len(items) < 12:
        split, directions = join_pieces(ink, split, directions)
    split = fit_all(ink, split, directions)
    split = align_lines(ink, split, directions)
    missing = find_missing(ink, split, directions)
    split += missing
    directions += [True] * len(missing)
    fitted = fit_all(ink, split, directions)

    pixels = [ink.pixels(item["box"]) for item in fitted]
    kept = []
    for i, item in enumerate(fitted):
        if item.get("part") and any(inside(pixels[i], pixels[j]) >= 0.7
                                    for j in range(len(fitted)) if j != i and not fitted[j].get("part")):
            continue
        if item.get("origin") and box_iou(pixels[i], ink.pixels(item["origin"])) < 0.6:
            item = {**item, "check": True}
        kept.append(item)
    return kept
