import ast
import hmac
import json
import re
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw

import config
from common import clean_label
from fb_post import fetch_images, post_from_link, record_url
from ground_truth import process_image
from ocr import default_api, model_name

RESULT_NAME = "result.jsonl"
DETAIL_NAME = "details.jsonl"
INPUT_NAME = "input.jsonl"

st.set_page_config(page_title="SN13 - Yêu cầu 1", page_icon="📜", layout="wide")


def require_password():
    if not config.APP_PASSWORD or st.session_state.get("authed"):
        return
    st.title("🔒 SN13 - Yêu cầu 1")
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
        return [json.loads(line) for line in f if line.strip()]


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


def show_result(result, detail, key):
    with st.container(border=True):
        verify = "✅ verify = true" if result["verify"] else "⚠️ verify = false"
        st.markdown(f"**Dòng {detail.get('line')} · ảnh {detail.get('k')}** — `{Path(result['image']).name}` — "
                    f"[mở bài viết]({result['url']})")
        left, right = st.columns([1, 1])
        with left:
            path = image_path(result)
            if path.exists():
                show_ocr = st.toggle("Hiện box OCR gốc (đỏ) thay cho ground_truth (tím)", key=f"ocr_{key}")
                boxes = [item["box"] for item in detail.get("ocr", [])] if show_ocr else \
                    [gt["bounding_box"] for gt in result["ground_truth"]]
                st.image(draw_boxes(path, boxes, "red" if show_ocr else "magenta"), width="stretch")
        with right:
            c1, c2 = st.columns(2)
            c1.metric("percentage", f"{result['percentage']}%")
            c2.metric("verify", "true" if result["verify"] else "false")
            st.caption(verify + f" (ngưỡng > {config.VERIFY_THRESHOLD}%)")
            st.markdown("**Caption gốc**")
            st.text(detail.get("caption", "") or "(trống)")
            st.markdown("**Label sạch**")
            st.code(result["label"] or "(trống)", language=None)
            lines = detail.get("lines", [])
            if lines:
                table = pd.DataFrame([{
                    "#": i + 1, "ground_truth": line["text"], "OCR": line.get("ocr", ""),
                    "nguồn chữ": "caption" if line.get("from_caption") else "model",
                    "bounding_box": str(line["bounding_box"]),
                } for i, line in enumerate(lines)])
                st.markdown("**ground_truth từng dòng**")
                st.dataframe(table, hide_index=True, width="stretch")
            with st.expander("Bản ghi JSON (định dạng Yêu cầu 1)"):
                st.json(result)


def run_records(records, run_dir, from_links=False):
    api = default_api()
    refine_with_model, first_only = st.session_state["refine_with_model"], st.session_state["first_only"]
    progress, status = st.progress(0.0), st.empty()
    shown = []
    for index, record in enumerate(records, 1):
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
        for item in fetch_images(record, first_only):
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
            append_jsonl(run_dir / RESULT_NAME, result)
            append_jsonl(run_dir / DETAIL_NAME, detail)
            show_result(result, detail, f"live_{len(shown)}")
            shown.append(result)
        progress.progress(index / len(records))
    passed = sum(r["verify"] for r in shown)
    status.success(f"🎉 Xong: {len(shown)} ảnh, verify = true: {passed} → `{run_dir.name}`")
    st.session_state["view_run"] = run_dir.name


def start_run(records, run_name, from_links=False):
    if not default_api()["key"]:
        st.error("Chưa cấu hình API key (file .env hoặc Secrets trên Streamlit Cloud).")
        return
    run_dir = new_run_dir(run_name or datetime.now().strftime("run_%Y%m%d_%H%M%S"))
    st.info(f"📁 Lần chạy `{run_dir.name}` — {len(records)} {'link' if from_links else 'bản ghi'}")
    run_records(records, run_dir, from_links)


def input_links():
    st.caption("Mỗi dòng một link bài viết công khai. Caption lấy từ phần mô tả xem trước của bài "
               "(bài dài có thể bị cắt bớt).")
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
    st.caption('Mỗi dòng: {"post_id": "...", "label": "<caption>", "images": ["<link ảnh>", ...]} '
               "— giống file diff.jsonl được giao. Link ảnh cũ hết hạn thì app tự lấy ảnh qua url bài viết.")
    uploaded = st.file_uploader("Upload file .jsonl", type=["jsonl", "json", "txt"])
    pasted = st.text_area("…hoặc dán nội dung jsonl vào đây", height=120)
    text = uploaded.getvalue().decode("utf-8-sig", errors="ignore") if uploaded else pasted
    records, errors = parse_records(text)
    for error in errors[:10]:
        st.warning(error)
    if not records:
        st.info("Chưa có bản ghi hợp lệ.")
        return
    preview = pd.DataFrame([{
        "dòng": r["line"], "url": r["url"], "caption": r.get("label", "")[:60].replace("\n", " "),
        "label sạch (số chữ)": len(clean_label(r.get("label", ""))), "số ảnh": len(r["images"]),
    } for r in records])
    st.dataframe(preview, hide_index=True, width="stretch",
                 column_config={"url": st.column_config.LinkColumn("url")})
    with st.form("jsonl_form"):
        c1, c2, c3 = st.columns(3)
        first = c1.number_input("Từ bản ghi thứ", 1, len(records), 1)
        last = c2.number_input("Đến bản ghi thứ", 1, len(records), min(len(records), 5))
        run_name = c3.text_input("Tên lần chạy (để trống = theo thời gian)")
        submitted = st.form_submit_button("▶️ Chạy Yêu cầu 1", type="primary")
    if submitted:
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


def save_edits(run_dir, results, index, edited):
    results[index]["ground_truth"] = [
        {"text": clean_label(str(row["ground_truth"])), "bounding_box": json.loads(row["bounding_box"])}
        for row in edited.to_dict("records") if clean_label(str(row["ground_truth"]))
    ]
    with open(run_dir / RESULT_NAME, "w", encoding="utf-8") as f:
        for row in results:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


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
        "label": r["label"][:60], "ground_truth": " | ".join(gt["text"] for gt in r["ground_truth"]),
        "url": r["url"],
    } for r in results])
    st.dataframe(summary, hide_index=True, width="stretch",
                 column_config={"url": st.column_config.LinkColumn("url")})
    c1, c2 = st.columns(2)
    c1.download_button("⬇️ Tải result.jsonl", (run_dir / RESULT_NAME).read_bytes(), file_name=f"{run_dir.name}.jsonl")
    c2.download_button("⬇️ Tải bảng (CSV)", summary.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"{run_dir.name}.csv")
    for error in errors:
        st.error(f"Dòng {error.get('line')} ảnh {error.get('k')}: {error['error']}")
    for index, result in enumerate(results):
        detail = details.get(result["image"], {})
        with st.expander(f"{index + 1}. {Path(result['image']).name} — {result['percentage']}% — "
                         f"verify {str(result['verify']).lower()}", expanded=len(results) <= 2):
            show_result(result, detail, f"view_{index}")
            st.markdown("**Sửa ground_truth** (sửa chữ trong cột ground_truth rồi bấm lưu)")
            table = pd.DataFrame([{"ground_truth": gt["text"], "bounding_box": json.dumps(gt["bounding_box"])}
                                  for gt in result["ground_truth"]])
            edited = st.data_editor(table, key=f"edit_{index}", hide_index=True, width="stretch",
                                    disabled=["bounding_box"])
            if st.button("💾 Lưu", key=f"save_{index}"):
                save_edits(run_dir, results, index, edited)
                st.success("Đã lưu vào result.jsonl")


require_password()
st.sidebar.header("⚙️ Cấu hình")
st.sidebar.write(f"API tìm box: **{config.OCR_PROVIDER}** (`{model_name()}`)")
if not default_api()["key"]:
    st.sidebar.error("Chưa cấu hình API key (file .env hoặc Secrets)")
st.session_state["refine_with_model"] = st.sidebar.checkbox(
    "Hiệu đính bằng model (gọi lần 2 cho dòng không khớp caption)", value=config.REFINE_WITH_MODEL)
st.session_state["first_only"] = st.sidebar.checkbox("Chỉ xử lý ảnh đầu tiên của mỗi bài", value=False)
st.sidebar.caption(f"Kết quả lưu ở `{config.RUNS_DIR}`")

st.title("📜 SN13 — Yêu cầu 1: xác minh caption bằng OCR, tạo ground_truth")
run_tab, view_tab = st.tabs(["🚀 Chạy", "🏷️ Xem / sửa kết quả"])
with run_tab:
    tab_run()
with view_tab:
    tab_view()
