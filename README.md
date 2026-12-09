# SN13 — Building a Chinese-Vietnamese parallel corpus from web sources

Trần Anh Tú — 22120400 — mã việc WFGC_03 — môn Nhập môn Xử lý ngôn ngữ tự nhiên (CSC15006).

Web Streamlit cho **Yêu cầu 1**: nhận input là link bài viết Facebook hoặc file `.jsonl` (`post_id`, `label` = caption bài viết, `images`), lấy ảnh qua `url` bài viết, tìm vùng chữ (bounding box) bằng **một** model (Qwen hoặc Gemini), tính `percentage` / `verify`, và tạo `ground_truth` **ưu tiên chữ của caption**.

## 1. Chạy trên máy

```bash
python -m venv .venv
.venv\Scripts\activate               # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env              # Linux/macOS: cp .env.example .env — rồi điền DASHSCOPE_API_KEY
streamlit run src/app.py
```

Mở http://localhost:8501.

## 2. Chạy online (Streamlit Community Cloud)

1. Đưa repo lên GitHub.
2. Vào https://share.streamlit.io → **Create app** → chọn repo, branch `main`, **Main file path** `src/app.py`.
3. **Advanced settings** → Python **3.12**; ô **Secrets** điền key (định dạng TOML, cùng tên biến như `.env`):
   ```toml
   DASHSCOPE_API_KEY = "sk-..."
   APP_PASSWORD = "..."
   ```
4. **Deploy**. Dữ liệu trên Cloud (ảnh, cache, các lần chạy) chỉ là tạm thời, mất khi app khởi động lại.

## 3. Cách dùng web

1. Tab **🚀 Chạy**, chọn **Kiểu input**:
   - **Link bài viết Facebook**: dán mỗi dòng một link (hoặc upload `urls.txt`). Caption lấy từ mô tả xem trước của bài (bài dài có thể bị cắt), ảnh lấy từ trang bài viết.
   - **File .jsonl (định dạng diff.jsonl)**: upload file hoặc dán nội dung. Mỗi dòng:
     `{"post_id": "UzpfSTEw...", "label": "<caption bài viết>", "images": ["https://scontent...jpg", ...]}`
     — file mẫu: `sample/sample_input.jsonl` (3 dòng đầu của file được giao). Chọn khoảng bản ghi.
2. Bấm **▶️ Chạy Yêu cầu 1** (tối đa 10 link / bản ghi mỗi lần; nghỉ giữa các bài theo ô ở thanh bên, mặc định 5 giây). Mỗi ảnh hiện: ảnh vẽ box `ground_truth`, `percentage`, `verify`, caption gốc, `label`, chuỗi `ground_truth`, bảng `ground_truth` từng dòng (chữ model đọc, nguồn chữ: caption / caption + model / một phần caption / model), bản ghi JSON.
3. Tab **🏷️ Xem / sửa kết quả**: bảng tổng hợp các lần chạy, tải `result.jsonl` / CSV, sửa `label`, chuỗi `ground_truth` và chữ từng box rồi lưu (để nguyên ô `ground_truth` thì chuỗi tự nối lại từ chữ các box; sửa `label` thì dóng lại caption vào box, tính lại `percentage` / `verify`, không gọi API).
4. Thanh bên: model đang dùng, bật/tắt hỏi model với box khớp một phần caption, số giây nghỉ giữa các bài.

Mỗi bài chỉ lấy **ảnh đầu tiên**.

Mỗi lần chạy lưu ở `data/runs/<tên>/`: `input.jsonl`, `result.jsonl` (đúng định dạng đề), `details.jsonl` (chữ OCR gốc, nguồn chữ, lỗi nếu có).

## 4. Output (mỗi ảnh một dòng)

```json
{"image": "/images/785695240_27668565949511235_5128863603977672_n.jpg",
 "post_id": "UzpfSTEwMDAwMzUzNjA0MTQ0NzpWSzoyODAwNjg0NzYwMzE4Mjgw",
 "url": "https://www.facebook.com/groups/549457308456387/posts/2800684760318280/",
 "ground_truth": "忽然一夜清香發散作乾坤萬里春元王冕咏梅句雪峰偶铭",
 "verify": false, "percentage": 67.86,
 "label": "感謝書友欣賞行草元王冕白梅句忽然一夜清香發散作乾坤萬里春",
 "ground_truth": [{"text": "忽然一夜清香發", "bounding_box": [45, 651, 937, 809]},
                  {"text": "散作乾坤萬里春", "bounding_box": [44, 405, 937, 602]},
                  {"text": "元王冕咏梅句雪峰偶铭", "bounding_box": [95, 273, 727, 352]}]}
```

Thứ tự trường theo mẫu của đề: `ground_truth` xuất hiện 2 lần — lần đầu là chuỗi chữ trong hình (nối chữ các box theo thứ tự đọc), lần sau là danh sách box. `label` = caption chỉ giữ chữ Hán–Nôm. `bounding_box` = `[ymin, xmin, ymax, xmax]`, thang 0–1000 theo kích thước ảnh. Ảnh giữ tên gốc (tên file trong link ở trường `images`).

## 5. Pipeline

1. **url**: `post_id` (base64 của `S:_I<user>:VK:<id bài>`) → id bài → `https://www.facebook.com/groups/<GROUP_ID>/posts/<id bài>/` (hàm `get_numeric_post_id` của `post_url.py` được phát).
2. **Ảnh**: thử link trong `images`; link đã hết hạn thì đọc trang bài viết công khai, lấy link ảnh mới cùng tên file (cách lấy theo code tham khảo của giảng viên).
3. **Label sạch** (`label`): caption chỉ giữ chữ Hán–Nôm (bỏ emoji, dấu câu, Latin, tiếng Việt, số).
4. **Tìm box** (một model, mặc định Qwen `qwen3-vl-plus`): mỗi cột (chữ dọc, phải → trái) / dòng (chữ ngang) một box + chữ đọc được; prompt theo các quy tắc trong code tham khảo (box sát chữ, không lấy hoạ tiết, không gộp/tách cột). Kết quả gọi API được cache trong `data/ocr/`.
   **Bỏ dấu mộc** (`seals.py`): box có màu đỏ đặc, hoặc nét gần như toàn màu đỏ trong khi chữ ở các box khác không đỏ, được coi là dấu mộc và bỏ đi.
5. **Dóng caption vào box** (`ground_truth.py`) — ưu tiên chữ caption nhưng không tin tuyệt đối:
   - Tách caption gốc thành từng câu (theo xuống dòng và dấu câu), lọc chữ Hán từng câu.
   - Mỗi box so với từng câu / vài câu liền nhau, hoặc một đoạn bất kỳ của caption; độ giống = số chữ trùng đúng thứ tự (sau khi quy về giản thể) / số chữ của đoạn dài hơn.
   - **3 mức**: độ giống ≥ `CAPTION_THRESHOLD` (mặc định 85%) → box lấy **nguyên đoạn caption** (kể cả chỗ model đọc khác); từ `MIX_THRESHOLD` (50%, ít nhất 2 chữ trùng) đến dưới 85% → **một phần caption**: chữ trùng lấy theo caption, chữ khác giữ chữ model; thấp hơn → giữ chữ model đọc (lạc khoản, chữ ký, caption diễn giải hoặc không liên quan). Box chứa cả câu trong caption lẫn lạc khoản → phần khớp xử lý như trên, phần còn lại giữ chữ model.
   - Mỗi đoạn caption chỉ gán cho một box, ưu tiên theo thứ tự đọc; box lấy nguyên caption mà còn thiếu tối đa 2 chữ ở đầu/cuối câu (model bỏ sót) thì lấp vào, trừ khi các chữ này giống chữ của một box khác.
   - Tuỳ chọn (tắt mặc định): box ở mức một phần caption thì gửi ảnh kèm 2 phương án (chữ model / chữ caption) cho model chọn; model chọn caption → lấy nguyên đoạn caption.
6. **percentage** = số chữ lấy từ caption đặt vào box (mức nguyên caption: cả đoạn; mức một phần: chữ trùng) / số chữ label sạch × 100. **verify** = `percentage > 90`. Box lấy từ model.

## 6. Cấu trúc

```
src/
├── app.py           web Streamlit
├── config.py        cấu hình (đọc .env / Secrets)
├── common.py        tìm ảnh, lọc chữ Hán, chuẩn hoá
├── post_url.py      post_id → url
├── fb_post.py       đọc bài viết, lấy ảnh qua url bài viết
├── ocr.py           gọi Qwen / Gemini tìm box, cache
├── seals.py         bỏ box dấu mộc
└── ground_truth.py  dóng caption vào box, percentage, verify, ground_truth cho một ảnh
sample/sample_input.jsonl   input mẫu
requirements.txt, .env.example
```

## 7. Cấu hình (`.env` khi chạy trên máy, **Secrets** khi chạy trên Streamlit Cloud)

| Biến | Ý nghĩa |
|---|---|
| `OCR_PROVIDER` | `qwen` (mặc định) hoặc `gemini` |
| `DASHSCOPE_API_KEY`, `QWEN_MODEL` | key Alibaba Model Studio (Singapore), model Qwen (mặc định `qwen3-vl-plus`) |
| `GEMINI_API_KEY`, `GEMINI_MODEL` | key và model Gemini |
| `CAPTION_THRESHOLD` | độ giống tối thiểu để box lấy nguyên chữ caption (mặc định 0.85) |
| `MIX_THRESHOLD` | độ giống tối thiểu để box lấy một phần chữ caption (mặc định 0.5) |
| `REFINE_WITH_MODEL` | `1` = mặc định bật ô hỏi model với box khớp một phần caption (mặc định 0) |
| `APP_PASSWORD` | mật khẩu vào web (để trống = không cần) |
| `MAX_POSTS` | số link / bản ghi tối đa mỗi lần chạy (mặc định 10) |
| `POST_DELAY` | số giây nghỉ giữa các bài mặc định ở thanh bên (5) |

## 8. Tham khảo

Giao diện, prompt tìm box và cách lấy ảnh từ bài viết tham khảo từ https://github.com/DucMinhNgo/claude-fb-streamlit (code giảng viên cung cấp); phần tạo url, label sạch, dóng caption vào box, percentage/verify, định dạng output theo đề Yêu cầu 1.
