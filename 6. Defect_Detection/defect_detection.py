"""
Bài 6: Phát hiện lỗi khi ảnh lệch - Block Matching SSD + nội suy sub-pixel (slide 7-21)
Nếu trừ trực tiếp |f-g| khi chưa căn chỉnh sẽ nhiễu, phải tìm độ dịch trước.
"""
import cv2
import numpy as np
import os

DIR = os.path.dirname(os.path.abspath(__file__))
CROPPED = os.path.join(DIR, "pcbCropped.png")
DEFECTED = os.path.join(DIR, "pcbCroppedTranslatedDefected.png")
TRANSLATED = os.path.join(DIR, "pcbCroppedTranslated.png")

WIN, R = 64, 20  # cửa sổ 64x64 giữa ảnh, tìm dịch trong +-20 pixel


def ssd(a, b):
    """Tổng bình phương sai khác giữa 2 cửa sổ."""
    return np.sum((a.astype(np.float32) - b.astype(np.float32)) ** 2)


def block_match(ref, tar, win=WIN, r=R):
    """Full search: thử mọi (dx,dy) trong [-r,r], chọn SSD nhỏ nhất."""
    h, w = ref.shape
    cx, cy = w // 2, h // 2
    x1, y1 = cx - win // 2, cy - win // 2
    x2, y2 = x1 + win, y1 + win
    ref_win = ref[y1:y2, x1:x2]

    ssd_map = np.full((2 * r + 1, 2 * r + 1), np.inf, np.float32)
    best, bdx, bdy = np.inf, 0, 0

    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            tx1, ty1 = x1 + dx, y1 + dy
            tx2, ty2 = x2 + dx, y2 + dy
            if tx1 < 0 or ty1 < 0 or tx2 > w or ty2 > h:
                continue
            v = ssd(ref_win, tar[ty1:ty2, tx1:tx2])
            ssd_map[dy + r, dx + r] = v
            if v < best:
                best, bdx, bdy = v, dx, dy

    return bdx, bdy, ssd_map, (x1, y1, x2, y2)


def subpixel(ssd_map, bdx, bdy):
    """Nội suy parabola qua 3 điểm để được sub-pixel."""
    r, c = bdy + R, bdx + R
    dxs, dys = 0, 0
    if 0 < c < ssd_map.shape[1] - 1:
        y0, y1, y2 = ssd_map[r, c - 1], ssd_map[r, c], ssd_map[r, c + 1]
        den = 2 * (y0 - 2 * y1 + y2)
        dxs = (y0 - y2) / den if den != 0 else 0
    if 0 < r < ssd_map.shape[0] - 1:
        y0, y1, y2 = ssd_map[r - 1, c], ssd_map[r, c], ssd_map[r + 1, c]
        den = 2 * (y0 - 2 * y1 + y2)
        dys = (y0 - y2) / den if den != 0 else 0
    return bdx + dxs, bdy + dys


def label(img, text):
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    hd = np.full((26, img.shape[1], 3), 255, np.uint8)
    cv2.putText(hd, text, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([hd, img])


def main():
    ref = cv2.imread(CROPPED, cv2.IMREAD_GRAYSCALE)
    tar = cv2.imread(DEFECTED, cv2.IMREAD_GRAYSCALE)
    if ref is None or tar is None:
        print("[ERROR] Thiếu file pcbCropped / Defected")
        return

    # Trừ khi chưa căn chỉnh -> nhiễu
    diff_no = cv2.absdiff(ref, tar)
    bdx, bdy, ssd_map, _ = block_match(ref, tar)
    dxs, dys = subpixel(ssd_map, bdx, bdy)
    print(f"[W/O] mean={diff_no.mean():.2f} non-zero={100*np.count_nonzero(diff_no)/diff_no.size:.1f}%")
    print(f"[MATCH] Dx={bdx},Dy={bdy} sub=({dxs:.2f},{dys:.2f})")

    # Vẽ SSD map (jet colormap, cross tại min)
    vis = ssd_map.copy()
    vis[~np.isfinite(vis)] = np.nanmax(vis[np.isfinite(vis)])
    ssd_norm = cv2.normalize(vis, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    ssd_color = cv2.applyColorMap(
        cv2.resize(ssd_norm, (300, 300), interpolation=cv2.INTER_NEAREST), cv2.COLORMAP_JET)
    cv2.drawMarker(ssd_color,
                   (int((bdx + R) * 300 / ssd_map.shape[1]), int((bdy + R) * 300 / ssd_map.shape[0])),
                   (255, 255, 255), cv2.MARKER_CROSS, 20, 2)

    # Căn chỉnh rồi trừ -> diff sạch, hiện defect
    aligned = cv2.warpAffine(tar, np.float32([[1, 0, -bdx], [0, 1, -bdy]]),
                             (ref.shape[1], ref.shape[0]),
                             flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    diff_ok = cv2.absdiff(ref, aligned)
    print(f"[W/] mean={diff_ok.mean():.2f}")

    _, binary = cv2.threshold(diff_ok, 30, 255, cv2.THRESH_BINARY)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    _, _, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    defects = [s for s in stats[1:] if s[4] >= 20]
    print(f"[DEFECT] {len(defects)} vùng")

    overlay = cv2.cvtColor(ref, cv2.COLOR_GRAY2BGR)
    for x, y, w, h, a in defects:
        cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 0, 255), 2)

    # Ghép 2 hàng x 3 cột: W/O vs W/ alignment
    TH = 300
    def thumb(gray):
        return cv2.resize(
            cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR) if len(gray.shape) == 2 else gray,
            (TH, TH), interpolation=cv2.INTER_AREA)

    p1 = label(thumb(ref), "1. Ref: pcbCropped")
    p2 = label(thumb(tar), f"2. Target Dx={bdx},Dy={bdy}")
    p3 = label(thumb(diff_no), f"3. Diff NO mean={diff_no.mean():.1f}")
    p4 = label(ssd_color, f"4. SSD min=({bdx},{bdy})")
    p5 = label(thumb(diff_ok), f"5. Diff OK mean={diff_ok.mean():.1f}")
    p6 = label(cv2.resize(overlay, (TH, TH), interpolation=cv2.INTER_AREA),
               f"6. Overlay {len(defects)} defect")

    def bar(w, txt):
        b = np.full((32, w, 3), 45, np.uint8)
        cv2.putText(b, txt, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        return b

    row1 = np.vstack([bar(3 * TH, "W/O alignment -> nhiễu"), np.hstack([p1, p2, p3])])
    row2 = np.vstack([bar(3 * TH, "W/ alignment -> SSD -> defect"), np.hstack([p4, p5, p6])])

    title = np.full((42, 3 * TH, 3), 30, np.uint8)
    cv2.putText(title, "Bài 6: Block Matching SSD + sub-pixel", (12, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 0), 1, cv2.LINE_AA)
    out = np.vstack([title, row1, np.full((12, 3 * TH, 3), 200, np.uint8), row2])
    cv2.imwrite(os.path.join(DIR, "comparison.png"), out)
    print(f"[DONE] comparison.png {out.shape[1]}x{out.shape[0]}")


if __name__ == "__main__":
    main()
