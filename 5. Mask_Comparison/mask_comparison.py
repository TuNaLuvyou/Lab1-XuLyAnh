"""
Bài 5: So sánh photomask IC - tìm lỗi bằng |mask1 - mask2| (slide trang 6)
"""
import cv2
import numpy as np
import os

DIR = os.path.dirname(os.path.abspath(__file__))
M1 = os.path.join(DIR, "mask1.png")
M2 = os.path.join(DIR, "mask2.png")


def label(img, text, h=26):
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    hd = np.full((h, img.shape[1], 3), 255, np.uint8)
    cv2.putText(hd, text, (5, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([hd, img])


def main():
    m1 = cv2.imread(M1, cv2.IMREAD_GRAYSCALE)
    m2 = cv2.imread(M2, cv2.IMREAD_GRAYSCALE)
    if m1 is None or m2 is None:
        print("[ERROR] Không đọc được mask1/mask2")
        return

    # Hiệu tuyệt đối: vùng lỗi sẽ sáng
    diff = cv2.absdiff(m1, m2)
    print(f"diff non-zero {np.count_nonzero(diff)}/{diff.size} ({100*np.count_nonzero(diff)/diff.size:.2f}%) mean={diff.mean():.2f}")

    # Nhị phân hóa bằng Otsu (fallback ngưỡng 30 nếu Otsu ra 0)
    _, binary = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.count_nonzero(binary) == 0:
        _, binary = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)

    # Xóa chấm nhỏ
    clean = cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))

    # Tìm từng vùng lỗi liên thông
    _, _, stats, cent = cv2.connectedComponentsWithStats(clean, connectivity=8)
    defects = [(s[0], s[1], s[2], s[3], s[4], cent[i])
               for i, s in enumerate(stats) if i != 0 and s[4] >= 10]  # lọc area < 10
    print(f"[DEFECT] {len(defects)} vùng (area>=10)")
    for i, (x, y, w, h, a, c) in enumerate(defects, 1):
        print(f"  #{i} ({x},{y},{w}x{h}) area={a}")

    # Vẽ HCN đỏ + tâm xanh lên mask1
    overlay = cv2.cvtColor(m1, cv2.COLOR_GRAY2BGR)
    for x, y, w, h, _, c in defects:
        cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 0, 255), 2)
        cv2.circle(overlay, (int(c[0]), int(c[1])), 3, (0, 255, 0), -1)

    # Ghép 1 hàng x 4 cột
    TH = 360
    def thumb(gray):
        return cv2.resize(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), (TH, TH), interpolation=cv2.INTER_NEAREST)

    p1 = label(thumb(m1), "1. Mask1")
    p2 = label(thumb(m2), "2. Mask2")
    p3 = label(thumb(cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX) if diff.max() > 0 else diff),
               f"3. Diff ({np.count_nonzero(diff)} px)")
    p4 = label(cv2.resize(overlay, (TH, TH), interpolation=cv2.INTER_NEAREST),
               f"4. Overlay {len(defects)} defects")

    row = np.hstack([p1, p2, p3, p4])
    title = np.full((34, row.shape[1], 3), 45, np.uint8)
    cv2.putText(title, "Mask Comparison | diff=|m1-m2| -> Otsu -> connectedComponents",
                (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)
    outer = np.full((40, row.shape[1], 3), 30, np.uint8)
    cv2.putText(outer, "Bài 5: Kiểm tra photomask IC", (12, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 0), 1, cv2.LINE_AA)

    footer = np.full((70, row.shape[1], 3), 255, np.uint8)
    cv2.putText(footer, f"Tổng {len(defects)} defect (area>=10)", (10, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    line = " ".join(f"#{i}({x},{y},{w}x{h})" for i, (x, y, w, h, _, _) in enumerate(defects[:8], 1))
    if len(defects) > 8:
        line += f" ...+{len(defects)-8}"
    cv2.putText(footer, line or "Không thấy defect", (10, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.34, (30, 30, 30), 1, cv2.LINE_AA)

    out = np.vstack([outer, np.vstack([title, row]), footer])
    cv2.imwrite(os.path.join(DIR, "comparison.png"), out)
    print(f"[DONE] comparison.png {out.shape[1]}x{out.shape[0]}")


if __name__ == "__main__":
    main()
