import ast
import hmac
import html
import json
import re
import time
import unicodedata
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw

import config
from common import clean_label, is_han
from fb_post import fetch_images, post_from_link, record_url
from ground_truth import align_caption, box_text, caption_percentage, from_pairs, gt_string, process_image, to_json
from ocr import default_api, model_name

RESULT_NAME = "result.jsonl"
DETAIL_NAME = "details.jsonl"
INPUT_NAME = "input.jsonl"

st.set_page_config(page_title="SN13 - YC1", page_icon="📜", layout="wide")


def require_password():
    if not config.APP_PASSWORD or st.session_state.get("authed"):
        return
    st.title("🔒 SN13 - YC1")
    entered = st.text_input("Mật khẩu", type="password")
    if st.button("Vào", type="primary") or entered:
        if hmac.compare_digest(entered, config.APP_PASSWORD):
            st.session_state["authed"] = True
            st.rerun()
        st.error("Sai mật khẩu")
    st.stop()


def parse_records(text):
    text = (text or "").strip()
    if not text:
        return [], []
    if text.startswith("["):
        try:
            rows = json.loads(text)
            lines = [json.dumps(row, ensure_ascii=False) for row in rows]
        except ValueError:
            lines = text.splitlines()
    else:
        lines = text.splitlines()
    records, errors = [], []
    for number, line in enumerate(lines, 1):
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except ValueError:
            errors.append(f"dòng {number}: không phải JSON hợp lệ")
            continue
        images = record.get("images", [])
        if isinstance(images, str):
            try:
                images = ast.literal_eval(images)
            except (ValueError, SyntaxError):
                images = [images]
        if not record.get("post_id") or not isinstance(images, list):
            errors.append(f"dòng {number}: thiếu post_id hoặc images")
            continue
        record["images"] = [str(url) for url in images]
        record["line"] = record.get("line", number)
        record["url"] = record_url(record)
        records.append(record)
    return records, errors


def parse_links(text):
    links, seen = [], set()
    for token in re.split(r"[\s,;]+", text or ""):
        token = token.strip().strip("\"'[]")
        if "facebook.com" not in token:
            continue
        token = re.sub(r"^(https?://)?(www\.|m\.|mbasic\.|web\.)?facebook\.com", "https://www.facebook.com", token)
        if token not in seen:
            seen.add(token)
            links.append(token)
    return links


def new_run_dir(name):
    safe = re.sub(r"[^\w\-. ]+", "_", name.strip()).strip(" .") or datetime.now().strftime("run_%Y%m%d_%H%M%S")
    path, n = config.RUNS_DIR / safe, 2
    while path.exists():
        path = config.RUNS_DIR / f"{safe}_{n}"
        n += 1
    path.mkdir(parents=True)
    return path


def list_runs():
    if not config.RUNS_DIR.exists():
        return []
    return sorted((p for p in config.RUNS_DIR.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime, reverse=True)


def read_jsonl(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line, object_pairs_hook=from_pairs) for line in f if line.strip()]


def write_results(path, results):
    with open(path, "w", encoding="utf-8") as f:
        for row in results:
            f.write(to_json(row) + "\n")


def append_jsonl(path, row):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def image_path(result):
    return config.IMAGE_DIR / Path(result["image"]).name


def draw_boxes(path, boxes, color):
    image = Image.open(path).convert("RGB")
    width, height = image.size
    pen = ImageDraw.Draw(image)
    for number, box in enumerate(boxes, 1):
        ymin, xmin, ymax, xmax = box
        rect = [xmin * width / 1000, ymin * height / 1000, xmax * width / 1000, ymax * height / 1000]
        pen.rectangle(rect, outline=color, width=max(2, width // 300))
        pen.text((rect[0] + 4, rect[1] + 4), str(number), fill=color)
    return image


GREEN = "#1f9d55"


def line_mask(line):
    """Chuỗi 1/0 đánh dấu chữ nào của dòng lấy từ caption (bản ghi cũ không có thì suy từ nguồn chữ)."""
    mask = line.get("caption_mask")
    if isinstance(mask, str) and len(mask) == len(line["text"]):
        return mask
    whole = line.get("source") == "caption" or line.get("from_caption") is True
    return ("1" if whole else "0") * len(line["text"])


def colored(text, mask):
    """Chữ lấy từ caption tô xanh, chữ còn lại giữ nguyên."""
    parts, start = [], 0
    while start < len(text):
        end = start
        while end < len(text) and mask[end] == mask[start]:
            end += 1
        piece = html.escape(text[start:end])
        parts.append(f'<span style="color:{GREEN};font-weight:600">{piece}</span>' if mask[start] == "1" else piece)
        start = end
    return "".join(parts)


def colored_caption(text, used):
    """Tô xanh các chữ của caption (hoặc label) đã được lấy vào ground_truth; used = vị trí trong label sạch."""
    parts, index = [], 0
    for ch in unicodedata.normalize("NFC", text or ""):
        piece = html.escape(ch)
        if is_han(ch):
            if index in used:
                piece = f'<span style="color:{GREEN};font-weight:600">{piece}</span>'
            index += 1
        parts.append(piece)
    return "".join(parts)


def text_box(content):
    return (f'<div style="padding:0.6em 0.9em;border-radius:6px;background:rgba(128,128,128,0.08);'
            f'white-space:pre-wrap;word-break:break-all">{content}</div>')


def colored_table(lines):
    cell = "padding:4px 8px;border-bottom:1px solid rgba(128,128,128,0.25);text-align:left;vertical-align:top"
    head = "".join(f'<th style="{cell}">{name}</th>'
                   for name in ("#", "ground_truth", "OCR", "nguồn chữ", "bounding_box"))
    rows = "".join(
        f'<tr><td style="{cell}">{i + 1}</td><td style="{cell}">{colored(line["text"], line_mask(line))}</td>'
        f'<td style="{cell}">{html.escape(line.get("ocr", ""))}</td>'
        f'<td style="{cell}">{html.escape(line.get("source") or "model")}</td>'
        f'<td style="{cell}">{html.escape(str(line["bounding_box"]))}</td></tr>'
        for i, line in enumerate(lines))
    return f'<table style="width:100%;border-collapse:collapse;font-size:0.9em"><tr>{head}</tr>{rows}</table>'


def show_result(result, detail):
    with st.container(border=True):
        verify = "✅ verify = true" if result["verify"] else "⚠️ verify = false"
        st.markdown(f"**Dòng {detail.get('line')} · ảnh {detail.get('k')}** — `{Path(result['image']).name}` — "
                    f"[mở bài viết]({result['url']})")
        left, right = st.columns([1, 1])
        with left:
            path = image_path(result)
            if path.exists():
                boxes = [gt["bounding_box"] for gt in result["ground_truth"]]
                st.image(draw_boxes(path, boxes, "magenta"), width="stretch")
        with right:
            c1, c2 = st.columns(2)
            c1.metric("percentage", f"{result['percentage']}%")
            c2.metric("verify", "true" if result["verify"] else "false")
            st.caption(verify + f" (ngưỡng > {config.VERIFY_THRESHOLD}%)")
            lines = [line for line in detail.get("lines", []) if line.get("text")]
            used = {pos for line in lines for pos in line.get("caption_pos", [])}
            caption = detail.get("caption", "")
            st.markdown("**Caption gốc**")
            if caption and clean_label(caption) == result["label"]:
                st.markdown(text_box(colored_caption(caption, used)), unsafe_allow_html=True)
            else:
                st.text(caption or "(trống)")
            st.markdown("**label** (caption chỉ giữ chữ Hán–Nôm)")
            st.markdown(text_box(colored_caption(result["label"], used) or "(trống)"), unsafe_allow_html=True)
            st.markdown("**ground_truth**")
            shown = gt_string(result)
            if lines and shown == "".join(line["text"] for line in lines):
                text = colored(shown, "".join(line_mask(line) for line in lines))
            else:
                text = html.escape(shown or "(trống)")
            st.markdown(text_box(text), unsafe_allow_html=True)
            if lines:
                st.markdown("**ground_truth từng dòng**")
                st.markdown(colored_table(lines), unsafe_allow_html=True)
            with st.expander("Bản ghi JSON (định dạng Yêu cầu 1)"):
                st.code(to_json(result, indent=2), language="json")


def error_text(error):
    if error.get("k"):
        where = f"Dòng {error.get('line')} ảnh {error['k']}"
    else:
        where = error.get("url") or f"Dòng {error.get('line')}"
    return f"{where}: {error['error']}"


def run_records(records, run_dir, from_links=False):
    api = default_api()
    refine_with_model = st.session_state["refine_with_model"]
    delay = st.session_state["post_delay"]
    progress, status = st.progress(0.0), st.empty()
    for index, record in enumerate(records, 1):
        if index > 1 and delay > 0:
            status.write(f"💤 Nghỉ {delay} giây trước link tiếp theo…")
            time.sleep(delay)
        status.write(f"⏳ [{index}/{len(records)}] {record['url']}")
        if from_links:
            try:
                record.update(post_from_link(record["url"]))
            except Exception as error:
                st.error(f"{record['url']}: {error}")
                append_jsonl(run_dir / DETAIL_NAME, {"line": record["line"], "url": record["url"], "error": str(error)})
                progress.progress(index / len(records))
                continue
        append_jsonl(run_dir / INPUT_NAME, record)
        if not record.get("images"):
            st.error(f"{record['url']}: không tìm thấy ảnh trong bài")
            append_jsonl(run_dir / DETAIL_NAME, {"line": record["line"], "url": record["url"], "error": "không có ảnh"})
            progress.progress(index / len(records))
            continue
        for item in fetch_images(record, first_only=True):
            detail = {"line": record["line"], "k": item["k"], "caption": record.get("label", ""),
                      "note": item["note"]}
            if not item["path"]:
                st.error(f"Dòng {record['line']} ảnh {item['k']}: {item['note']}")
                append_jsonl(run_dir / DETAIL_NAME, {**detail, "error": item["note"]})
                continue
            try:
                result, extra = process_image(record, item["path"], refine_with_model, api)
            except Exception as error:
                st.error(f"Dòng {record['line']} ảnh {item['k']}: {error}")
                append_jsonl(run_dir / DETAIL_NAME, {**detail, "error": str(error)})
                continue
            detail.update(image=result["image"], ocr=extra["ocr"], lines=extra["lines"])
            with open(run_dir / RESULT_NAME, "a", encoding="utf-8") as f:
                f.write(to_json(result) + "\n")
            append_jsonl(run_dir / DETAIL_NAME, detail)
            show_result(result, detail)
        progress.progress(index / len(records))
    st.session_state["last_run"] = st.session_state["view_run"] = run_dir.name
    st.rerun()


def start_run(records, run_name, from_links=False):
    if not default_api()["key"]:
        st.error("Chưa cấu hình API key (file .env hoặc Secrets trên Streamlit Cloud).")
        return
    kind = "link" if from_links else "bản ghi"
    st.session_state["run_note"] = ""
    if len(records) > config.MAX_POSTS:
        st.session_state["run_note"] = (f"Mỗi lần chạy tối đa {config.MAX_POSTS} {kind} — "
                                        f"đã chỉ chạy {config.MAX_POSTS} {kind} đầu (có {len(records)}).")
        st.warning(st.session_state["run_note"])
        records = records[:config.MAX_POSTS]
    run_dir = new_run_dir(run_name or datetime.now().strftime("run_%Y%m%d_%H%M%S"))
    st.info(f"📁 Lần chạy `{run_dir.name}` — {len(records)} {kind}")
    run_records(records, run_dir, from_links)


def show_last_run():
    name = st.session_state.get("last_run")
    if not name or not (config.RUNS_DIR / name).exists():
        return
    run_dir = config.RUNS_DIR / name
    results = read_jsonl(run_dir / RESULT_NAME)
    all_details = read_jsonl(run_dir / DETAIL_NAME)
    details = {d.get("image"): d for d in all_details if d.get("image")}
    errors = [d for d in all_details if d.get("error")]
    st.divider()
    if st.session_state.get("run_note"):
        st.warning(st.session_state["run_note"])
    passed = sum(r["verify"] for r in results)
    (st.success if results else st.warning)(
        f"🎉 Lần chạy `{name}`: {len(results)} ảnh, verify = true: {passed}, lỗi: {len(errors)}")
    for error in errors:
        st.error(error_text(error))
    for index, result in enumerate(results):
        show_result(result, details.get(result["image"], {}))


def input_links():
    st.caption(f"Mỗi dòng một link bài viết công khai, tối đa {config.MAX_POSTS} link mỗi lần chạy. "
               "Caption lấy từ phần mô tả xem trước của bài (bài dài có thể bị cắt bớt).")
    with st.form("link_form"):
        text = st.text_area("Link bài viết Facebook", height=150,
                            placeholder="https://www.facebook.com/groups/1792625541124212/posts/2800684760318280/")
        uploaded = st.file_uploader("…hoặc upload urls.txt", type=["txt"])
        run_name = st.text_input("Tên lần chạy (để trống = theo thời gian)")
        submitted = st.form_submit_button("▶️ Chạy Yêu cầu 1", type="primary")
    if submitted:
        if uploaded:
            text = (text or "") + "\n" + uploaded.getvalue().decode("utf-8", errors="ignore")
        links = parse_links(text)
        if not links:
            st.warning("Chưa có link Facebook hợp lệ.")
            return
        start_run([{"line": i, "url": link} for i, link in enumerate(links, 1)], run_name, from_links=True)


def input_jsonl():
    st.caption('Định dạng mỗi dòng (giống file diff.jsonl): '
               '`{"post_id": "...", "label": "<caption>", "images": ["<link ảnh>", ...]}` — '
               f"tối đa {config.MAX_POSTS} bản ghi mỗi lần chạy.")
    uploaded = st.file_uploader("Upload file .jsonl", type=["jsonl", "json", "txt"])
    pasted = st.text_area("…hoặc dán nội dung jsonl vào đây", height=120)
    text = uploaded.getvalue().decode("utf-8-sig", errors="ignore") if uploaded else pasted
    records, errors = parse_records(text)
    for error in errors[:10]:
        st.warning(error)
    if records:
        preview = pd.DataFrame([{
            "dòng": r["line"], "url": r["url"], "caption": r.get("label", "")[:60].replace("\n", " "),
            "ground_truth (số chữ)": len(clean_label(r.get("label", ""))), "số ảnh": len(r["images"]),
        } for r in records])
        st.dataframe(preview, hide_index=True, width="stretch",
                     column_config={"url": st.column_config.LinkColumn("url")})
    total = max(len(records), 1)
    with st.form("jsonl_form"):
        c1, c2, c3 = st.columns(3)
        first = c1.number_input("Từ bản ghi thứ", 1, total, 1)
        last = c2.number_input("Đến bản ghi thứ", 1, total, min(total, config.MAX_POSTS))
        run_name = c3.text_input("Tên lần chạy (để trống = theo thời gian)")
        submitted = st.form_submit_button("▶️ Chạy Yêu cầu 1", type="primary")
    if submitted:
        if not records:
            st.warning("Chưa có bản ghi hợp lệ — upload file hoặc dán nội dung jsonl.")
            return
        chosen = records[int(first) - 1:int(last)]
        if not chosen:
            st.warning("Khoảng bản ghi không hợp lệ.")
            return
        start_run(chosen, run_name)


def tab_run():
    mode = st.radio("Kiểu input", ["Link bài viết Facebook", "File .jsonl (định dạng diff.jsonl)"], horizontal=True)
    if mode.startswith("Link"):
        input_links()
    else:
        input_jsonl()
    show_last_run()


def save_edits(run_dir, results, index, label, text, edited, ocr_items):
    result = results[index]
    shown, joined = gt_string(result), box_text(result)
    label, text = clean_label(label), clean_label(text)
    realigned = label != result["label"] and bool(ocr_items)
    if realigned:
        lines, score = align_caption(ocr_items, label)
        result.update(label=label, percentage=score, verify=score > config.VERIFY_THRESHOLD,
                      ground_truth=[{"text": line["text"], "bounding_box": line["bounding_box"]}
                                    for line in lines if line["text"]])
        details = read_jsonl(run_dir / DETAIL_NAME)
        for detail in details:
            if detail.get("image") == result["image"]:
                detail["lines"] = lines
        with open(run_dir / DETAIL_NAME, "w", encoding="utf-8") as f:
            for row in details:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    else:
        result["label"] = label
        result["ground_truth"] = [
            {"text": clean_label(str(row["ground_truth"])), "bounding_box": json.loads(row["bounding_box"])}
            for row in edited.to_dict("records") if clean_label(str(row["ground_truth"]))
        ]
    if text != shown:
        result["ground_truth_text"] = text
    elif shown == joined:
        result.pop("ground_truth_text", None)
    if result.get("ground_truth_text") == box_text(result):
        result.pop("ground_truth_text")
    score = caption_percentage(gt_string(result), result["label"])
    result.update(percentage=score, verify=score > config.VERIFY_THRESHOLD)
    write_results(run_dir / RESULT_NAME, results)
    return result, realigned


def tab_view():
    runs = list_runs()
    if not runs:
        st.info("Chưa có lần chạy nào.")
        return
    names = [r.name for r in runs]
    default = names.index(st.session_state["view_run"]) if st.session_state.get("view_run") in names else 0
    run_dir = config.RUNS_DIR / st.selectbox("Chọn lần chạy", names, index=default)
    results = read_jsonl(run_dir / RESULT_NAME)
    details = {d.get("image"): d for d in read_jsonl(run_dir / DETAIL_NAME) if d.get("image")}
    errors = [d for d in read_jsonl(run_dir / DETAIL_NAME) if d.get("error")]
    st.caption(f"{len(results)} ảnh có kết quả, {len(errors)} ảnh lỗi")
    if not results:
        return
    summary = pd.DataFrame([{
        "image": Path(r["image"]).name, "percentage": r["percentage"], "verify": r["verify"],
        "label": r["label"][:60], "ground_truth": gt_string(r)[:60],
        "url": r["url"],
    } for r in results])
    st.dataframe(summary, hide_index=True, width="stretch",
                 column_config={"url": st.column_config.LinkColumn("url")})
    c1, c2 = st.columns(2)
    c1.download_button("⬇️ Tải result.jsonl", (run_dir / RESULT_NAME).read_bytes(), file_name=f"{run_dir.name}.jsonl")
    c2.download_button("⬇️ Tải bảng (CSV)", summary.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"{run_dir.name}.csv")
    for error in errors:
        st.error(error_text(error))
    for index, result in enumerate(results):
        detail = details.get(result["image"], {})
        with st.expander(f"{index + 1}. {Path(result['image']).name} — {result['percentage']}% — "
                         f"verify {str(result['verify']).lower()}", expanded=len(results) <= 2):
            show_result(result, detail)
            flash = st.session_state.get("flash")
            if flash and flash[0] == (run_dir.name, index):
                st.success(flash[1])
                st.session_state.pop("flash")
            st.markdown("**Sửa label, ground_truth và chữ từng box** (sửa rồi bấm lưu; chỉ giữ chữ Hán–Nôm)")
            keys = {name: f"{name}_{run_dir.name}_{index}" for name in ("label", "text", "edit", "save")}
            label = st.text_area("label", result["label"], key=keys["label"], height=80)
            text = st.text_area("ground_truth", gt_string(result), key=keys["text"], height=80,
                                help="Để nguyên thì chuỗi này tự nối lại từ chữ các box bên dưới.")
            table = pd.DataFrame([{"ground_truth": gt["text"], "bounding_box": json.dumps(gt["bounding_box"])}
                                  for gt in result["ground_truth"]])
            edited = st.data_editor(table, key=keys["edit"], hide_index=True, width="stretch",
                                    disabled=["bounding_box"])
            if st.button("💾 Lưu", key=keys["save"]):
                saved, realigned = save_edits(run_dir, results, index, label, text, edited, detail.get("ocr"))
                message = "Đã lưu vào result.jsonl"
                if realigned:
                    message += (f" — label đổi nên dóng lại caption vào box: percentage = {saved['percentage']}%, "
                                f"verify = {str(saved['verify']).lower()}; chữ từng box đã tạo lại, "
                                "muốn sửa chữ thì sửa tiếp rồi lưu")
                st.session_state["flash"] = ((run_dir.name, index), message)
                for name in ("label", "text", "edit"):
                    st.session_state.pop(keys[name], None)
                st.rerun()


require_password()
st.sidebar.header("⚙️ Cấu hình")
st.sidebar.write(f"API tìm box: **{config.OCR_PROVIDER}** (`{model_name()}`)")
if not default_api()["key"]:
    st.sidebar.error("Chưa cấu hình API key (file .env hoặc Secrets)")
st.session_state["refine_with_model"] = st.sidebar.checkbox(
    "Hỏi model với box khớp gần đúng caption (50–70%, tốn thêm lượt gọi API)", value=config.REFINE_WITH_MODEL)
st.session_state["post_delay"] = st.sidebar.number_input(
    "Nghỉ giữa các bài (giây)", min_value=0, max_value=60, value=config.POST_DELAY, step=1,
    help="Thời gian chờ giữa hai link / bản ghi liên tiếp, để tránh bị Facebook chặn.")

st.title("📜 SN13 - YC1")
run_tab, view_tab = st.tabs(["🚀 Chạy", "🏷️ Xem / sửa kết quả"])
with run_tab:
    tab_run()
with view_tab:
    tab_view()
