# X-Ray Studio — Web tăng cường chất lượng hiển thị ảnh X-quang

Dự án web cá nhân được tách gọn từ phần lõi xử lý ảnh, loại bỏ dữ liệu thừa và thông tin cá nhân/lịch sử Git cũ.

## Cấu trúc thư mục

- `streamlit_app.py`: Giao diện web Streamlit (có thể sửa `APP_BADGE`, `APP_TITLE`, `APP_SUBTITLE`, `APP_FOOTER` ở đầu file).
- `processor.py`: Module xử lý ảnh X-quang (Chuẩn hóa, P0 HE, P1 CLAHE, P2 Pipeline, Sobel/Canny, ROI, chỉ số & histogram).
- `app_utils.py`: Kiểm tra ảnh đầu vào, tham số và định dạng bảng chỉ số CSV.
- `.streamlit/config.toml`: Cấu hình giao diện tối và giới hạn upload 16 MB.
- `static/samples/`: 3 ảnh mẫu (cổ tay, bàn tay, đầu gối).

## Cách chạy trên máy của bạn

1. Cài **Python 3.12** từ [python.org](https://www.python.org/downloads/) (nhớ tích chọn **Add python.exe to PATH** khi cài).
2. Mở PowerShell tại thư mục `my_xray_web` và chạy:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

3. Mở trình duyệt tại `http://localhost:8501`.

## Đưa web lên mạng (Deploy miễn phí)

1. Tạo repository mới trên GitHub của bạn và đẩy toàn bộ thư mục `my_xray_web` lên.
2. Truy cập [share.streamlit.io](https://share.streamlit.io), kết nối tới repository vừa tạo và chọn Main file path là `streamlit_app.py`.
