# Lab 1 — Combining Images (Point Operations)

Thực hành các phép toán điểm để kết hợp nhiều ảnh trong xử lý ảnh số.  
Nguyên tắc chung: các phép `+`, `-`, `abs()`, `> θ` chỉ đúng khi ảnh đã được **căn chỉnh (alignment)**.

## Yêu cầu

```bash
pip install opencv-python numpy matplotlib pillow
```

> Yêu cầu `opencv-python >= 4.x`

## Cấu trúc

```
Picture/
├── 1. Image_Averaging/         # Khử nhiễu bằng trung bình ảnh
├── 2. HDR/                     # Exposure Fusion [Mertens 2007]
├── 3. Image_Subtraction/       # Trừ ảnh (Digital Subtraction Angiography)
├── 4. Background_Subtraction/  # Tách nền video
├── 5. Mask_Comparison/         # Kiểm tra photomask IC
└── 6. Defect_Detection/        # Phát hiện lỗi + Block Matching + Sub-pixel
```

## Các bài thực hành

### 1. Image Averaging — Khử nhiễu bằng trung bình ảnh

Tạo N ảnh nhiễu Gaussian (`σ = 25–30`) từ 1 ảnh gốc, sau đó tính trung bình để khử nhiễu.  
Độ lệch chuẩn nhiễu giảm theo `σ/√N`, PSNR tăng dần khi N tăng.

- **Dữ liệu:** `quadnight.jpeg` (1024×768)
- **Thử nghiệm:** N = 1, 2, 8, 32
- **Output:** `comparison.png`, PSNR log (20.1 dB → 30.1 dB)

### 2. HDR — Exposure Fusion

Kết hợp 4 ảnh phơi sáng khác nhau (`-8, -2, +2, +4 f-stops`) bằng Exposure Fusion.  
Tính trọng số theo Contrast, Saturation, Well-exposedness rồi blend đa phân giải (Laplacian Pyramid).

- **Dữ liệu:** 3 bộ ảnh — `house/`, `stlouis_high/`, `stlouis_low/`
- **Output:** `comparison_house.jpg`, `comparison_stlouis_*.jpg`

### 3. Image Subtraction — DSA

Phát hiện mạch máu trong ảnh y tế (Digital Subtraction Angiography) bằng phép trừ ảnh trước/sau bơm thuốc, kết hợp CLAHE để tăng tương phản cục bộ.

- **Dữ liệu:** `mask.jpg` + `live.jpg` (176×470, grayscale)
- **Output:** `diff_enhanced.png`, `diff_clahe.png`, `overlay.png`

### 4. Background Subtraction — Tách nền video

Tách đối tượng di chuyển khỏi nền bằng cách cập nhật nền động theo thời gian thực:  
`Background[t] = α × Background[t-1] + (1-α) × New[t]`

- **Dữ liệu:** `surveillance.avi` (320×240, 397 frames), ảnh nền ban đầu + ground truth
- **Tham số:** `θ = 30`, `α = 0.95`
- **Output:** `video_foreground.avi`, `video_overlay.avi`, `evaluation.txt` (ACC, IoU)

### 5. Mask Comparison — Kiểm tra photomask IC

So sánh hai photomask bán dẫn đã aligned, xác định vị trí và vùng lỗi bằng Connected Components.

- **Dữ liệu:** `mask1.png` + `mask2.png` (512×512, grayscale)
- **Output:** `defects_overlay.png`, `defects_list.txt` (14 defect phát hiện được)

### 6. Defect Detection — Block Matching + Sub-pixel

Phát hiện lỗi PCB khi ảnh chưa aligned. Ước lượng độ dịch `(Δx, Δy)` bằng SSD Block Matching, tinh chỉnh sub-pixel bằng nội suy parabol, sau đó mới so sánh để tìm defect.

- **Dữ liệu:** `pcb.png`, `pcbCropped.png`, `pcbCroppedTranslated.png`, `pcbCroppedTranslatedDefected.png` (790×790)
- **Tham số:** Window 64×64, Search range ±20
- **Output:** `ssd_map_*.png`, `diff_aligned_*.png`, `defect_overlay_*.png`

## Chạy

```bash
python "Picture/1. Image_Averaging/image_averaging.py"
python "Picture/2. HDR/hdr_fusion.py"
python "Picture/3. Image_Subtraction/image_subtraction.py"
python "Picture/4. Background_Subtraction/background_subtraction.py"
python "Picture/5. Mask_Comparison/mask_comparison.py"
python "Picture/6. Defect_Detection/defect_detection.py"
```

> Mỗi script tự tạo output trong cùng thư mục, không ghi đè ảnh gốc.
