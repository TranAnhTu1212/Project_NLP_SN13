import json
import re
import unicodedata
from functools import lru_cache
from statistics import median
from typing import Dict, List, Optional

from opencc import OpenCC

_T2S, _S2T = OpenCC("t2s"), OpenCC("s2t")
KEEP_CAPTION_SCRIPT = True


def is_han(ch: str) -> bool:
    c = ord(ch)
    return 13312 <= c <= 19903 or 19968 <= c <= 40959 or 63744 <= c <= 64255 or (131072 <= c <= 205743) or (194560 <= c <= 195103)


def keep_han(text: str) -> str:
    return ''.join((ch for ch in text or '' if is_han(ch)))


@lru_cache(maxsize=100000)
def norm_char(ch: str) -> str:
    ch = unicodedata.normalize('NFKC', ch)[:1] or ch
    if _T2S:
        ch = _T2S.convert(ch)[:1] or ch
    return ch


def same_char(a: str, b: str) -> bool:
    return a == b or norm_char(a) == norm_char(b)


def is_traditional(text: str) -> Optional[bool]:
    if not _T2S:
        return None
    h = keep_han(text)
    t = sum((_T2S.convert(c) != c for c in h))
    s = sum((_S2T.convert(c) != c for c in h))
    return None if t == s else t > s


def to_script(ch: str, traditional: Optional[bool]) -> str:
    if traditional is None or not _T2S:
        return ch
    return (_S2T if traditional else _T2S).convert(ch)[:1] or ch


SEP = '|'


def caption_han_and_breaks(caption: str):
    out = []
    for ch in caption or '':
        if is_han(ch):
            out.append(ch)
        elif out and out[-1] != SEP:
            out.append(SEP)
    while out and out[-1] == SEP:
        out.pop()
    cap = ''.join(out)
    breaks = {0, len(cap)}
    for (i, ch) in enumerate(cap):
        if ch == SEP:
            breaks.update((i, i + 1))
    return (cap, breaks)


def fit_align(ocr: str, cap: str, match=2, mismatch=-1, gap=-2):
    (n, m) = (len(ocr), len(cap))
    if not n or not m:
        return None
    (on, cn) = ([norm_char(c) for c in ocr], [norm_char(c) for c in cap])
    prev = [0] * (m + 1)
    T = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        cur = [i * gap] + [0] * m
        T[i][0] = 2
        for j in range(1, m + 1):
            sep = cap[j - 1] == SEP
            (best, t) = (prev[j - 1] + (-10 if sep else match if on[i - 1] == cn[j - 1] else mismatch), 1)
            if prev[j] + gap > best:
                (best, t) = (prev[j] + gap, 2)
            if cur[j - 1] + gap > best:
                (best, t) = (cur[j - 1] + gap, 3)
            (cur[j], T[i][j]) = (best, t)
        prev = cur
    end = max(range(m + 1), key=lambda j: prev[j])
    (pairs, i, j) = ([], n, end)
    while i > 0:
        t = T[i][j]
        if t == 1:
            pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif t == 2:
            pairs.append((i - 1, None))
            i -= 1
        else:
            pairs.append((None, j - 1))
            j -= 1
    pairs.reverse()
    matches = sum((a is not None and b is not None and (on[a] == cn[b]) for (a, b) in pairs))
    return {'pairs': pairs, 'start': j, 'end': end, 'matches': matches, 'identity': matches / n}


def min_matches(n: int) -> int:
    return n if n <= 2 else n - 1 if n <= 4 else max(3, round(n * 0.5))


def edge_ok(ocr: str, cap: str, aln):
    p = aln['pairs']
    f = bool(p) and p[0][0] is not None and (p[0][1] is not None) and same_char(ocr[p[0][0]], cap[p[0][1]])
    l = bool(p) and p[-1][0] is not None and (p[-1][1] is not None) and same_char(ocr[p[-1][0]], cap[p[-1][1]])
    return (f, l)


def count_changes(ocr: str, cap: str, aln) -> int:
    n = 0
    for (a, b) in aln['pairs']:
        if a is not None and b is not None:
            n += not same_char(ocr[a], cap[b])
        elif a is not None or cap[b] != SEP:
            n += 1
    return n


def merge_line(ocr_line: str, cap: str, aln, s: int, e: int, target: Optional[bool]):
    ocr = keep_han(ocr_line)
    diff = []
    for (a, b) in aln['pairs']:
        if a is not None and b is not None and (ocr[a] != cap[b]):
            kind = 'dị thể' if same_char(ocr[a], cap[b]) else 'sai chữ'
            diff.append({'pos': a + 1, 'ocr': ocr[a], 'caption': cap[b], 'action': f'theo caption ({kind})'})
        elif a is not None and b is None:
            diff.append({'pos': a + 1, 'ocr': ocr[a], 'caption': None, 'action': 'bỏ (caption không có)'})
        elif a is None and cap[b] != SEP:
            diff.append({'pos': None, 'ocr': None, 'caption': cap[b], 'action': 'bổ sung'})
    if s < aln['start']:
        diff.append({'pos': 0, 'ocr': None, 'caption': keep_han(cap[s:aln['start']]), 'action': 'bổ sung đầu dòng'})
    if e > aln['end']:
        diff.append({'pos': len(ocr) + 1, 'ocr': None, 'caption': keep_han(cap[aln['end']:e]), 'action': 'bổ sung cuối dòng'})
    return (''.join((to_script(c, target) for c in cap[s:e] if c != SEP)), diff)


def script_target(ocr_text: str, caption: str) -> Optional[bool]:
    if KEEP_CAPTION_SCRIPT:
        return None
    (o, c) = (is_traditional(ocr_text), is_traditional(caption))
    return o if o is not None and c is not None and (o != c) else None


def line_kinds(items) -> List[str]:
    sizes = []
    for it in items:
        b = it.get('bounding_box')
        try:
            if b and isinstance(b[0], (list, tuple)):
                (xs, ys) = ([p[0] for p in b], [p[1] for p in b])
                b = [min(xs), min(ys), max(xs), max(ys)]
            sizes.append(min(abs(b[2] - b[0]), abs(b[3] - b[1])) if b and len(b) == 4 else None)
        except Exception:
            sizes.append(None)
    valid = [s for s in sizes if s]
    if len(valid) < 3:
        return ['main'] * len(items)
    med = median(valid)
    return ['small' if s and s < 0.7 * med else 'main' for s in sizes]


def align_with_caption(items, caption, main_thr=0.5, small_thr=0.75, insert_thr=0.8, max_edge=2):
    (cap, breaks) = caption_han_and_breaks(caption or '')
    kinds = line_kinds(items)
    all_ocr = ''.join((it['text'] for it in items))
    (recs, alns) = ([], [])
    for (i, (it, kind)) in enumerate(zip(items, kinds)):
        h = keep_han(it['text'])
        aln = fit_align(h, cap) if h and cap else None
        recs.append({'id': i, 'kind': kind, 'ocr': it['text'], 'bbox': it.get('bounding_box'), 'caption_line': None, 'match': 0.0, 'suggested': it['text'], 'diff': [], 'locked': False, 'span': None, 'by_order': False, 'target': script_target(it['text'] if is_traditional(it['text']) is not None else all_ocr, caption or '')})
        alns.append(aln)

    def overlaps(s, e, skip=None):
        return any((r is not skip and r['span'] and (min(e, r['span'][1]) > max(s, r['span'][0])) for r in recs))
    for i in sorted(range(len(recs)), key=lambda k: -(alns[k]['matches'] if alns[k] else 0)):
        (r, aln) = (recs[i], alns[i])
        if not aln:
            continue
        ocr = keep_han(r['ocr'])
        n = len(ocr)
        thr = small_thr if r['kind'] == 'small' else main_thr
        if aln['identity'] < thr or aln['matches'] < min_matches(n):
            continue
        if count_changes(ocr, cap, aln) > max(1, n // 2):
            continue
        (s, e) = (aln['start'], aln['end'])
        if overlaps(s, e):
            continue
        (r['locked'], r['span'], r['match']) = (True, (s, e), round(aln['identity'], 2))
    fill_by_order(recs, cap, breaks)
    for (r, aln) in zip(recs, alns):
        if not r['locked'] or r['by_order'] or r['kind'] != 'main' or (aln['identity'] < insert_thr):
            continue
        (s, e) = r['span']
        (first_ok, last_ok) = edge_ok(keep_han(r['ocr']), cap, aln)
        nb = min((x for x in breaks if x >= e), default=e)
        if last_ok and 0 < nb - e <= max_edge and (not overlaps(e, nb, r)):
            e = nb
        pb = max((x for x in breaks if x <= s), default=s)
        if first_ok and 0 < s - pb <= max_edge and (not overlaps(pb, s, r)):
            s = pb
        r['span'] = (s, e)
    fill_by_order(recs, cap, breaks)
    for (r, aln) in zip(recs, alns):
        if r['locked'] and (not r['by_order']):
            (s, e) = r['span']
            (r['suggested'], r['diff']) = merge_line(r['ocr'], cap, aln, s, e, r['target'])
            r['caption_line'] = keep_han(cap[s:e])
    return recs


def _take(cap: str, p: int, n: int, step: int):
    idx = []
    q = p if step == 1 else p - 1
    while 0 <= q < len(cap) and len(idx) < n:
        if cap[q] != SEP:
            idx.append(q)
        q += step
    if len(idx) < n:
        return None
    idx.sort()
    return (idx[0], idx[-1] + 1)


def fill_by_order(recs, cap, breaks, min_anchors: int=2):
    mains = [r for r in recs if r['kind'] == 'main' and keep_han(r['ocr'])]
    anchors = [r for r in mains if r['locked']]
    if not anchors:
        return
    whole_clause_only = len(anchors) < min_anchors
    starts = [r['span'][0] for r in anchors]
    if any((b <= a for (a, b) in zip(starts, starts[1:]))):
        return

    def han_count(a, b):
        return sum((c != SEP for c in cap[a:b]))
    i = 0
    while i < len(mains):
        if mains[i]['locked']:
            i += 1
            continue
        j = i
        while j < len(mains) and (not mains[j]['locked']):
            j += 1
        run = mains[i:j]
        prev = mains[i - 1]['span'][1] if i > 0 else None
        nxt = mains[j]['span'][0] if j < len(mains) else None
        lens = [len(keep_han(r['ocr'])) for r in run]
        plan = []
        if prev is not None:
            (p, limit) = (prev, nxt if nxt is not None else len(cap))
            for n in lens:
                sp = _take(cap, p, n, 1)
                if not sp or sp[1] > limit:
                    break
                plan.append(sp)
                p = sp[1]
            if nxt is not None and (len(plan) != len(run) or han_count(p, nxt) != 0):
                plan = []
            elif nxt is None:
                ok = []
                for sp in plan:
                    if sp[1] not in breaks:
                        break
                    ok.append(sp)
                plan = ok
        elif nxt is not None:
            (p, back) = (nxt, [])
            for n in reversed(lens):
                sp = _take(cap, p, n, -1)
                if not sp or sp[0] not in breaks:
                    break
                back.append(sp)
                p = sp[0]
            plan = [None] * (len(run) - len(back)) + list(reversed(back))
        for (r, sp) in zip(run, plan):
            if not sp:
                continue
            if whole_clause_only and (not (sp[0] in breaks and sp[1] in breaks)):
                continue
            seg = keep_han(cap[sp[0]:sp[1]])
            ocr = keep_han(r['ocr'])
            new = ''.join((to_script(c, r['target']) for c in seg))
            (r['caption_line'], r['match'], r['span']) = (seg, 0.0, sp)
            (r['suggested'], r['locked'], r['by_order']) = (new, True, True)
            r['diff'] = [{'pos': k + 1, 'ocr': a, 'caption': b, 'action': f'theo thứ tự caption → {b}'} for (k, (a, b)) in enumerate(zip(ocr, new)) if a != b]
        i = j


SYSTEM_PROMPT_V3 = """You are an expert in Han-Nom (Classical Chinese and Vietnamese Chu Nom) and Chinese calligraphy
in all scripts (regular, running, cursive, clerical, seal). You know variant characters, traditional and
simplified forms, Nom characters, classical poetry and prose, and the conventions of colophons, signatures,
dates (era names, sexagenary cycle) and seals.

TASK
Proofread the OCR output of one calligraphy image to produce clean ground-truth data.
Each line has an id and a bounding box. Some lines are already FINALIZED from the caption
(finalized = true): treat them as correct text and use them only as context. Do NOT return them.
For every line with finalized = false, examine its region in the image character by character
and output the correct characters.

HOW TO USE THE CAPTION
The caption is a reference text that may contain extra material (introductions, commentary, sources),
miss some parts, or contain mistakes. Its reliability is given as caption_quality:
- high: the caption has been verified to match most of the image. Strongly prefer the caption.
  If a line plausibly corresponds to a caption segment (same position in the reading order, same or
  nearly the same number of characters, similar character shapes), output the caption segment,
  even when the OCR characters differ. Cursive and running scripts often make OCR misread whole lines.
- medium: prefer the caption where a line clearly corresponds to a caption segment; otherwise
  rely on the image.
- low or none: rely on the image and the OCR; use the caption only to resolve single ambiguous characters.
unused_caption_segments lists caption segments not yet assigned to any line, in reading order;
they are the most likely candidates for the remaining lines.
Lines of small text (titles, signatures, dates, seals) are usually not in the poem or body text of the
caption; read them from the image, but if the caption mentions the title, author or date, use those
exact characters when they match the image.

OUTPUT RULES
- Never merge, split, reorder or drop lines. Keep the same ids.
- "text" must contain ONLY Han/Nom characters: no punctuation, no brackets or quotation marks,
  no spaces, no Latin letters or digits, no explanation, no repeated characters.
- Return only the lines with finalized = false, strictly in this format:
<result>[{"id": <int>, "text": "<characters>"}, ...]</result>"""


def caption_quality(recs) -> str:
    mains = [r for r in recs if r['kind'] == 'main' and keep_han(r['ocr'])]
    if not mains or not any((r['caption_line'] for r in recs)):
        return 'none'
    total = sum((len(keep_han(r['ocr'])) for r in mains))
    covered = sum((len(keep_han(r['ocr'])) for r in mains if r['locked']))
    matched = [r['match'] for r in mains if r['locked'] and (not r['by_order'])]
    ratio = covered / max(total, 1)
    avg = sum(matched) / len(matched) if matched else 0.0
    if ratio >= 0.7 and avg >= 0.8:
        return 'high'
    if ratio >= 0.4 and avg >= 0.6:
        return 'medium'
    return 'low'


def unused_segments(recs, caption, limit: int=30) -> List[str]:
    (cap, _) = caption_han_and_breaks(caption or '')
    spans = [r['span'] for r in recs if r['span']]
    (out, pos) = ([], 0)
    for seg in cap.split(SEP):
        (st, en) = (pos, pos + len(seg))
        pos = en + 1
        if not seg:
            continue
        free = ''.join((cap[k] for k in range(st, en) if not any((a <= k < b for (a, b) in spans))))
        if free:
            out.append(free)
    return out[:limit]


def build_user_prompt(recs, caption) -> str:
    quality = caption_quality(recs)
    lines = []
    for r in recs:
        if r['locked']:
            lines.append({'id': r['id'], 'finalized': True, 'text': keep_han(r['suggested'])})
        else:
            lines.append({'id': r['id'], 'finalized': False, 'type': 'main text' if r['kind'] == 'main' else 'small text (title/signature/date/seal)', 'bbox': r['bbox'], 'ocr': keep_han(r['ocr']), 'num_chars': len(keep_han(r['ocr']))})
    cap = (caption or '').strip()
    parts = [f'caption_quality: {quality}']
    if cap:
        parts.append(f'CAPTION (reference only):\n"""{cap[:3000]}"""')
        parts.append('unused_caption_segments: ' + json.dumps(unused_segments(recs, caption), ensure_ascii=False))
    parts.append('LINES (in input order):\n' + '\n'.join((json.dumps(x, ensure_ascii=False) for x in lines)))
    parts.append('Proofread every line with finalized = false, following the caption_quality policy.\nKeep the number of characters unless the image clearly shows otherwise.\n\nAnswer:\n<result>[{"id": <int>, "text": "<characters>"}]</result>')
    return '\n\n'.join(parts)


def parse_result(raw: str) -> Dict[int, str]:
    text = re.sub('<think(?:ing)?>.*?</think(?:ing)?>', '', raw or '', flags=re.S | re.I)
    m = re.search('<result>(.*?)(?:</result>|$)', text, re.S | re.I)
    body = re.sub('```\\w*', '', m.group(1) if m else text)
    out = {}
    arr = re.search('\\[.*\\]', body, re.S)
    if arr:
        try:
            for o in json.loads(arr.group(0)):
                out[int(o['id'])] = str(o.get('text', ''))
            return out
        except Exception:
            pass
    for mm in re.finditer('"id"\\s*:\\s*(\\d+)\\s*,\\s*"text"\\s*:\\s*"([^"]*)"', body):
        out[int(mm.group(1))] = mm.group(2)
    return out


def has_loop(s: str) -> bool:
    return any((s.endswith(s[-L:] * 3) for L in range(1, len(s) // 3 + 1)))


def caption_hit(llm: str, segments: List[str]) -> Optional[str]:
    for seg in segments:
        aln = fit_align(llm, seg)
        if aln and aln['identity'] >= 0.8 and (abs(len(seg[aln['start']:aln['end']]) - len(llm)) <= 1):
            return seg[aln['start']:aln['end']]
    return None


def accept(llm_text: str, r, segments: List[str]) -> bool:
    (llm, ocr) = (keep_han(llm_text), keep_han(r['ocr']))
    if not llm or has_loop(llm) or abs(len(llm) - len(ocr)) > max(1, round(0.2 * len(ocr))):
        return False
    if caption_hit(llm, segments):
        return True
    return (fit_align(llm, ocr) or {'identity': 0})['identity'] >= 0.4


def clean_llm_text(s: str, ref: str) -> str:
    (a, b) = (keep_han(s), keep_han(ref))
    aln = fit_align(a, b)
    if not aln:
        return a
    fixed = list(a)
    for (i, j) in aln['pairs']:
        if i is not None and j is not None and (fixed[i] != b[j]) and same_char(fixed[i], b[j]):
            fixed[i] = b[j]
    return ''.join(fixed)


def refine_lines(items, caption, ask_model=None):
    items = [{"text": str(it.get("text", "")), "bounding_box": it.get("bounding_box")} for it in items]
    if not items:
        return []
    recs = align_with_caption(items, caption)
    todo = [r for r in recs if not r["locked"]]
    if todo and ask_model:
        try:
            llm = parse_result(ask_model(SYSTEM_PROMPT_V3, build_user_prompt(recs, caption)))
        except Exception as error:
            print(f"   hiệu đính bằng model lỗi ({str(error)[:120]}) -> giữ kết quả ghép caption")
            llm = {}
        segments = unused_segments(recs, caption) if caption else []
        for r in todo:
            text = llm.get(r["id"])
            if text is None or not accept(text, r, segments):
                continue
            hit = caption_hit(keep_han(text), segments)
            if hit:
                r["suggested"] = "".join(to_script(c, r["target"]) for c in hit)
            else:
                r["suggested"] = clean_llm_text(text, r["suggested"]) or r["suggested"]
    return [{"text": keep_han(r["suggested"]), "bounding_box": r["bbox"], "ocr": keep_han(r["ocr"]),
             "from_caption": r["locked"]} for r in recs]
