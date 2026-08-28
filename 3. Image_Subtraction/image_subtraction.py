"""
Bài 3: Trừ ảnh tìm mạch máu bằng |live - mask| (Kỹ thuật DSA, slide trang 4)
"""
import cv2
import numpy as np
import os

DIR = os.path.dirname(os.path.abspath(__file__))
MASK = os.path.join(DIR, "mask.jpg")
LIVE = os.path.join(DIR, "live.jpg")


def label(img, text):
    """Thêm nhãn trên đầu ảnh."""
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    hd = np.full((30, img.shape[1], 3), 255, np.uint8)
    cv2.putText(hd, text, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([hd, img])


def enhance(diff):
    """Kéo giãn tương phản về 0-255 để nhìn rõ mạch máu."""
    mn, mx = float(diff.min()), float(diff.max())
    if mx == mn:
        return diff
    return ((diff.astype(np.float32) - mn) / (mx - mn) * 255).astype(np.uint8)


def main():
    mask = cv2.imread(MASK, cv2.IMREAD_GRAYSCALE)
    live = cv2.imread(LIVE, cv2.IMREAD_GRAYSCALE)
    if mask is None or live is None:
        print("[ERROR] Không đọc được mask/live")
        return

    # Hiệu tuyệt đối: vùng giống nhau -> 0, mạch máu -> sáng
    diff = cv2.absdiff(live, mask)

    # Tăng tương phản (diff gốc rất tối, mean ~4.9)
    enh = enhance(diff)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(diff)  # cục bộ
    hist = cv2.equalizeHist(diff)  # toàn cục

    # Nhị phân hóa bằng Otsu
    _, otsu = cv2.threshold(enh, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Tô đỏ vùng mạch máu lên ảnh live
    overlay = cv2.cvtColor(live, cv2.COLOR_GRAY2BGR)
    blended = overlay.copy()
    blended[otsu > 0] = [0, 0, 255]
    blended = cv2.addWeighted(overlay, 0.7, blended, 0.3, 0)

    print(f"diff min={diff.min()} max={diff.max()} mean={diff.mean():.1f}  otsu={np.count_nonzero(otsu)} px")

    # Ghép 2 hàng x 4 cột
    panels = [
        (mask,  "1. Mask"),
        (live,  "2. Live"),
        (diff,  "3. Diff |live-mask|"),
        (enh,   "4. Enhance"),
        (clahe, "5. CLAHE"),
        (hist,  "6. HistEq"),
        (otsu,  "7. Binary Otsu"),
        (blended, "8. Overlay"),
    ]
    labeled = [label(img, txt) for img, txt in panels]
    row1 = np.hstack(labeled[:4])
    row2 = np.hstack(labeled[4:])

    gap = np.full((10, row1.shape[1], 3), 200, np.uint8)
    title = np.full((40, row1.shape[1], 3), 30, np.uint8)
    cv2.putText(title, "Image Subtraction - DSA: |live-mask| -> enhance -> binary -> overlay",
                (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    out = np.vstack([title, row1, gap, row2])
    cv2.imwrite(os.path.join(DIR, "comparison.png"), out)
    print(f"[DONE] comparison.png {out.shape[1]}x{out.shape[0]}")


if __name__ == "__main__":
    main()
