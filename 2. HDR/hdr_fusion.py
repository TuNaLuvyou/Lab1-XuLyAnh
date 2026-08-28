"""
Bài 2: HDR Exposure Fusion - gộp 4 ảnh phơi sáng thành 1 ảnh đủ chi tiết (Mertens 2007, slide trang 3)
Trọng số: Wc (contrast) * Ws (saturation) * We (well-exposedness), blend bằng pyramid.
"""
import cv2
import numpy as np
import os
import glob

DIR = os.path.dirname(os.path.abspath(__file__))
# 3 bộ ảnh, mỗi bộ 4 mức phơi sáng từ tối -> sáng
SETS = {
    "house":        os.path.join(DIR, "house", "*.jpg"),
    "stlouis_high": os.path.join(DIR, "stlouis_high", "*.jpg"),
    "stlouis_low":  os.path.join(DIR, "stlouis_low", "*.jpg"),
}


def merge_mertens(imgs):
    """Gộp ảnh bằng Mertens: W = Wc*Ws*We, blend đa phân giải."""
    h, w = imgs[0].shape[:2]
    # Đảm bảo cùng kích thước
    imgs = [cv2.resize(im, (w, h)) if im.shape[:2] != (h, w) else im for im in imgs]
    mertens = cv2.createMergeMertens(contrast_weight=1, saturation_weight=1, exposure_weight=1)
    fused = mertens.process(imgs)  # float [0,1]
    return np.clip(fused * 255, 0, 255).astype(np.uint8)


def label(img, text, h=28):
    """Thêm nhãn trắng trên đầu ảnh."""
    hd = np.full((h, img.shape[1], 3), 255, np.uint8)
    cv2.putText(hd, text, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([hd, img])


def resize_h(img, th=260):
    """Resize giữ tỉ lệ theo chiều cao."""
    h, w = img.shape[:2]
    return cv2.resize(img, (int(w * th / h), th), interpolation=cv2.INTER_AREA)


def make_grid(name, paths, fused, avg):
    """Tạo 1 khung: hàng 1 = 4 ảnh input, hàng 2 = Average vs Fused."""
    imgs = [cv2.imread(p) for p in sorted(paths)]
    th = 280 if name == "stlouis_high" else 260 if name == "house" else 240

    thumbs = [label(resize_h(im, th), os.path.splitext(os.path.basename(p))[0])
              for im, p in zip(imgs, sorted(paths))]
    row1 = np.hstack(thumbs)
    t1 = np.full((32, row1.shape[1], 3), 45, np.uint8)
    cv2.putText(t1, f"{name} - 4 exposures (tối -> sáng)", (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    row1 = np.vstack([t1, row1])

    # Hàng 2: so sánh Average (trung bình cộng) vs Fused (Mertens)
    half_w = row1.shape[1] // 2
    res_h = 380 if name == "stlouis_high" else 320

    def pad(img, tw, th):
        """Resize + pad nền trắng cho vừa khung."""
        s = min(tw / img.shape[1], th / img.shape[0])
        nw, nh = int(img.shape[1] * s), int(img.shape[0] * s)
        rs = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        canvas = np.full((th, tw, 3), 255, np.uint8)
        canvas[(th - nh)//2:(th - nh)//2 + nh, (tw - nw)//2:(tw - nw)//2 + nw] = rs
        return canvas

    avg_p = label(pad(avg, half_w, res_h), "Average (naive)")
    fus_p = label(pad(fused, half_w, res_h), "Fused (Mertens)")
    row2 = np.hstack([avg_p, fus_p])
    t2 = np.full((32, row2.shape[1], 3), 45, np.uint8)
    cv2.putText(t2, "So sánh: Average vs Fused", (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    row2 = np.vstack([t2, row2])

    gap = np.full((12, row1.shape[1], 3), 200, np.uint8)
    out = np.vstack([row1, gap, row2])
    outer = np.full((40, out.shape[1], 3), 30, np.uint8)
    cv2.putText(outer, f"HDR Exposure Fusion - {name} | Mertens 2007", (12, 27),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1, cv2.LINE_AA)
    return np.vstack([outer, out])


def process_set(name, pattern):
    paths = sorted(glob.glob(pattern))
    if len(paths) < 2:
        print(f"[SKIP] {name}: không đủ ảnh")
        return None

    imgs = [cv2.imread(p) for p in paths if cv2.imread(p) is not None]
    fused = merge_mertens(imgs)
    # Ảnh trung bình cộng để đối chứng (sẽ bị mờ/bão hòa)
    avg = np.mean(np.stack([cv2.resize(im, (imgs[0].shape[1], imgs[0].shape[0]))
                            for im in imgs]).astype(np.float32), axis=0).astype(np.uint8)

    grid = make_grid(name, paths, fused, avg)
    cv2.imwrite(os.path.join(DIR, f"comparison_{name}.jpg"), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    print(f"[DONE] {name}: {grid.shape[1]}x{grid.shape[0]}")
    return grid


def main():
    # Xóa kết quả cũ
    for pat in ["fused_*.jpg", "avg_*.jpg", "comparison*.jpg", "comparison*.png"]:
        for p in glob.glob(os.path.join(DIR, pat)):
            try: os.remove(p)
            except: pass
        for p in glob.glob(os.path.join(DIR, "*", pat)):
            try: os.remove(p)
            except: pass

    results = {}
    for name, pat in SETS.items():
        g = process_set(name, pat)
        if g is not None:
            results[name] = g

    # Ghép dọc 3 bộ thành 1 ảnh tổng hợp
    if len(results) == 3:
        w = min(im.shape[1] for im in results.values())
        resized = [cv2.resize(results[n], (w, int(results[n].shape[0] * w / results[n].shape[1])))
                   for n in ["house", "stlouis_low", "stlouis_high"]]
        gap = np.full((16, w, 3), 255, np.uint8)
        all_img = resized[0]
        for im in resized[1:]:
            all_img = np.vstack([all_img, gap, im])
        cv2.imwrite(os.path.join(DIR, "comparison.png"), all_img)
        print(f"[DONE] comparison.png {all_img.shape[1]}x{all_img.shape[0]}")


if __name__ == "__main__":
    main()
