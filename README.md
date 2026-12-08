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
2. Bấm **▶️ Chạy Yêu cầu 1** (tối đa 10 link / bản ghi mỗi lần; nghỉ giữa các bài theo ô ở thanh bên, mặc định 5 giây). Mỗi ảnh hiện: ảnh vẽ box `ground_truth` (bật/tắt xem box OCR gốc), `percentage`, `verify`, caption, label sạch, bảng `ground_truth` từng dòng (kèm chữ OCR và nguồn chữ), bản ghi JSON.
3. Tab **🏷️ Xem / sửa kết quả**: bảng tổng hợp các lần chạy, tải `result.jsonl` / CSV, sửa `label` và chữ `ground_truth` rồi lưu (sửa `label` thì `percentage` / `verify` được tính lại).
4. Thanh bên: model đang dùng, bật/tắt hiệu đính bằng model, chỉ xử lý ảnh đầu tiên của mỗi bài, số giây nghỉ giữa các bài.

Mỗi lần chạy lưu ở `data/runs/<tên>/`: `input.jsonl`, `result.jsonl` (đúng định dạng đề), `details.jsonl` (chữ OCR gốc, nguồn chữ, lỗi nếu có).

## 4. Output (mỗi ảnh một dòng)

```json
{"image": "/images/785695240_27668565949511235_5128863603977672_n.jpg",
 "post_id": "UzpfSTEwMDAwMzUzNjA0MTQ0NzpWSzoyODAwNjg0NzYwMzE4Mjgw",
 "url": "https://www.facebook.com/groups/549457308456387/posts/2800684760318280/",
 "verify": false, "percentage": 67.86,
 "label": "感謝書友欣賞行草元王冕白梅句忽然一夜清香發散作乾坤萬里春",
 "ground_truth": [{"text": "忽然一夜清香發", "bounding_box": [45, 651, 937, 809]},
                  {"text": "散作乾坤萬里春", "bounding_box": [44, 405, 937, 602]},
                  {"text": "元王冕咏梅句雪峰偶铭", "bounding_box": [95, 273, 727, 352]},
                  {"text": "薛锋印", "bounding_box": [767, 279, 826, 358]}]}
```

`bounding_box` = `[ymin, xmin, ymax, xmax]`, thang 0–1000 theo kích thước ảnh. Ảnh giữ tên gốc (tên file trong link ở trường `images`).

## 5. Pipeline

1. **url**: `post_id` (base64 của `S:_I<user>:VK:<id bài>`) → id bài → `https://www.facebook.com/groups/<GROUP_ID>/posts/<id bài>/` (hàm `get_numeric_post_id` của `post_url.py` được phát).
2. **Ảnh**: thử link trong `images`; link đã hết hạn thì đọc trang bài viết công khai, lấy link ảnh mới cùng tên file (cách lấy theo code tham khảo của giảng viên).
3. **Label sạch**: caption chỉ giữ chữ Hán–Nôm (bỏ emoji, dấu câu, Latin, tiếng Việt, số).
4. **Tìm box** (một model, mặc định Qwen `qwen3-vl-plus`): mỗi cột (chữ dọc, phải → trái) / dòng (chữ ngang) một box + chữ đọc được; prompt theo các quy tắc trong code tham khảo (box sát chữ, không lấy hoạ tiết, không gộp/tách cột). Kết quả gọi API được cache trong `data/ocr/`.
5. **percentage** = % chữ của label sạch tìm thấy trong chữ OCR (dãy chữ chung dài nhất, so sau khi chuẩn hoá phồn/giản; box được xếp theo vị trí xuất hiện trong caption). **verify** = `percentage > 90`.
6. **ground_truth** (ưu tiên caption — theo `ocr_refine_v3` trong code tham khảo): dóng từng dòng OCR với caption; dòng khớp caption → lấy **đúng chữ của caption**; dòng chưa khớp → hỏi lại model kèm caption (tuỳ chọn) rồi kiểm tra; dòng không liên quan caption (ấn, chữ ký, caption khác nội dung) → giữ chữ đọc từ ảnh. Box luôn lấy từ model.

## 6. Cấu trúc

```
src/
├── app.py           web Streamlit
├── config.py        cấu hình (đọc .env / Secrets)
├── common.py        tìm ảnh, lọc chữ Hán, chuẩn hoá
├── post_url.py      post_id → url
├── fb_post.py       đọc bài viết, lấy ảnh qua url bài viết
├── ocr.py           gọi Qwen / Gemini tìm box, cache
├── refine.py        hiệu đính ưu tiên caption (từ ocr_refine_v3 của code tham khảo)
└── ground_truth.py  percentage, verify, ground_truth cho một ảnh
sample/sample_input.jsonl   input mẫu
requirements.txt, .env.example
```

## 7. Cấu hình (`.env` khi chạy trên máy, **Secrets** khi chạy trên Streamlit Cloud)

| Biến | Ý nghĩa |
|---|---|
| `OCR_PROVIDER` | `qwen` (mặc định) hoặc `gemini` |
| `DASHSCOPE_API_KEY`, `QWEN_MODEL` | key Alibaba Model Studio (Singapore), model Qwen (mặc định `qwen3-vl-plus`) |
| `GEMINI_API_KEY`, `GEMINI_MODEL` | key và model Gemini |
| `REFINE_WITH_MODEL` | `1` = gọi model lần 2 cho dòng chưa khớp caption |
| `APP_PASSWORD` | mật khẩu vào web (để trống = không cần) |
| `MAX_POSTS` | số link / bản ghi tối đa mỗi lần chạy (mặc định 10) |
| `POST_DELAY` | số giây nghỉ giữa các bài mặc định ở thanh bên (5) |

## 8. Tham khảo

Giao diện, prompt tìm box, cách lấy ảnh từ bài viết và thuật toán hiệu đính ưu tiên caption tham khảo từ https://github.com/DucMinhNgo/claude-fb-streamlit (code giảng viên cung cấp); phần tạo url, label sạch, percentage/verify, định dạng output theo đề Yêu cầu 1.
