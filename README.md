# Camera AI đếm số lượng

Đếm người, xe và 80 loại vật thể qua camera bằng AI. Có hai cách dùng:

- **Trang web (GitHub Pages)**: `index.html`, `style.css`, `script.js`. Chạy hoàn toàn trong trình duyệt, tự xin quyền camera khi mở trang, không cần máy chủ.
- **Bản Python**: `app.py`. Dùng OpenCV và YOLO, tự mở camera hoặc chạy trên file video.

## Trang web

### Tính năng

- Tự động xin quyền camera ngay khi mở trang (trình duyệt luôn hiện hộp thoại “Cho phép”, không thể bỏ qua bước này).
- Nhận diện bằng TensorFlow.js + COCO-SSD, vẽ khung và nhãn tiếng Việt cho từng vật thể.
- Bộ đếm **Trong khung**, **Vào**, **Ra** với đường đếm ngang hoặc dọc, chỉnh vị trí và đảo chiều.
- Chọn đối tượng cần đếm (người, xe cộ, động vật, đồ ăn hoặc từng loại), chỉnh độ tin cậy.
- Đổi camera trước/sau, tạm dừng, chụp ảnh có khung, nhật ký lượt qua và xuất CSV.
- Ghi nhớ cài đặt trên thiết bị. Video không được gửi đi đâu.

### Đưa lên GitHub Pages

1. Tạo repository mới trên GitHub, tải `index.html`, `style.css`, `script.js` lên thư mục gốc.
2. Vào **Settings → Pages**, chọn **Deploy from a branch**, nhánh `main`, thư mục `/ (root)`, rồi **Save**.
3. Mở liên kết dạng `https://<tên-tài-khoản>.github.io/<tên-repo>/`.

Camera chỉ hoạt động trên **HTTPS** hoặc `localhost`. GitHub Pages đã có sẵn HTTPS.

Lần đầu mở trang cần Internet để tải thư viện AI và mô hình (vài MB). Nếu bị từ chối quyền camera: bấm biểu tượng ổ khóa cạnh thanh địa chỉ → Quyền → Camera → Cho phép, rồi bấm **Thử lại camera**.

### Chạy thử trên máy

```bash
python -m http.server 8000
```

Mở `http://localhost:8000`.

## Bản Python

### Cài đặt

```bash
pip install -r requirements.txt
```

Lần chạy đầu cần Internet để tải trọng số `yolov8n.pt`.

### Chạy

```bash
python app.py                                   # mở camera mặc định, đếm tất cả
python app.py --classes person                  # chỉ đếm người
python app.py --classes car,motorcycle --line-dir v --line-pos 0.4
python app.py --source video.mp4 --save ket-qua.mp4 --csv nhat-ky.csv
python app.py --no-line                         # chỉ đếm số vật thể đang trong khung
```

Các tuỳ chọn chính: `--source`, `--model`, `--conf`, `--classes`, `--line-dir h|v`, `--line-pos`, `--swap`, `--no-line`, `--mirror`, `--save`, `--csv`, `--no-window`. Xem đầy đủ bằng `python app.py --help`.

Phím tắt: `q` hoặc `Esc` thoát, `Space` tạm dừng, `r` đặt lại số đếm, `s` chụp ảnh.

Cửa sổ OpenCV hiển thị nhãn bằng tiếng Anh (OpenCV không vẽ được chữ có dấu); kết quả tổng hợp in ra cuối chương trình bằng tiếng Việt.

Nếu không mở được camera: kiểm tra quyền camera của hệ điều hành cho Terminal hoặc IDE, đóng ứng dụng khác đang dùng camera, hoặc thử `--source 1`.

## Cách đếm Vào / Ra

Mỗi vật thể được gán một ID và theo dõi qua từng khung hình. Khi tâm của vật thể đi từ phía này sang phía kia của đường đếm (có vùng chết nhỏ để chống rung), bộ đếm tăng một lượt. Mặc định, đi từ trên xuống (đường ngang) hoặc từ trái sang (đường dọc) là **Vào**; bấm **Đảo chiều Vào / Ra** để đổi.

Kết quả tốt nhất khi camera đặt cố định, vật thể không bị che khuất lâu khi đi qua đường đếm. Vật thể bị che quá lâu có thể được gán ID mới và không được tính lượt qua.
