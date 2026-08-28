"""
Bài 1: Khử nhiễu bằng trung bình ảnh (Slide trang 2)
Ý tưởng: trung bình N ảnh nhiễu độc lập giúp giảm độ lệch chuẩn nhiễu theo sigma/sqrt(N).
"""
import cv2
import numpy as np
import os
import glob

# --- Cấu hình ---
DIR = os.path.dirname(os.path.abspath(__file__))
INPUT = os.path.join(DIR, "quadnight.jpeg")
SIGMA = 30              # độ lệch chuẩn nhiễu Gaussian
N_LIST = [1, 2, 8, 32]   # các mức N cần thử
SEED = 42               # seed cố định để tái lập kết quả


def add_noise(img, sigma, seed):
    """Cộng nhiễu Gaussian N(0, sigma^2) vào ảnh."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, sigma, img.shape).astype(np.float32)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def psnr(a, b):
    """Tính PSNR giữa ảnh gốc và ảnh trung bình, càng cao càng tốt."""
    mse = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)
    if mse == 0:
        return float("inf")
    return 20 * np.log10(255 / np.sqrt(mse))


def label(img, text, h=26):
    """Thêm nhãn trắng trên đầu ảnh."""
    header = np.full((h, img.shape[1], 3), 255, np.uint8)
    cv2.putText(header, text, (5, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([header, img])


def thumb(img, th=260):
    """Resize giữ tỉ lệ, cố định chiều cao = th."""
    h, w = img.shape[:2]
    return cv2.resize(img, (int(w * th / h), th), interpolation=cv2.INTER_AREA)


def main():
    # Xóa kết quả cũ
    for pat in ["averaged_*.jpg", "noisy_*.jpg", "comparison*.png"]:
        for p in glob.glob(os.path.join(DIR, pat)):
            try:
                os.remove(p)
            except:
                pass

    img = cv2.imread(INPUT)
    if img is None:
        print(f"[ERROR] Không đọc được {INPUT}")
        return
    print(f"[INFO] Ảnh gốc {img.shape}, sigma={SIGMA}, N={N_LIST}")

    # Tạo max(N) ảnh nhiễu độc lập, mỗi ảnh dùng seed khác nhau
    noisy_set = [add_noise(img, SIGMA, SEED + i) for i in range(max(N_LIST))]

    # Trung bình N ảnh: f_hat = 1/N * sum(g_i)
    avg = {}
    for n in N_LIST:
        stack = np.stack(noisy_set[:n]).astype(np.float32)
        avg[n] = np.clip(np.mean(stack, axis=0), 0, 255).astype(np.uint8)
        print(f"  N={n:2d}  PSNR={psnr(img, avg[n]):.2f} dB  sigma_eff={SIGMA/np.sqrt(n):.1f}")

    # Ghép 2 hàng x 3 cột thành 1 ảnh duy nhất
    TH = 260
    p0 = label(thumb(img, TH), "1. Original")
    p1 = label(thumb(noisy_set[0], TH), f"2. Noisy sigma={SIGMA}")
    p2 = label(thumb(avg[1], TH), f"3. N=1  PSNR {psnr(img, avg[1]):.1f} dB")
    p3 = label(thumb(avg[2], TH), f"4. N=2  PSNR {psnr(img, avg[2]):.1f} dB")
    p4 = label(thumb(avg[8], TH), f"5. N=8  PSNR {psnr(img, avg[8]):.1f} dB")
    p5 = label(thumb(avg[32], TH), f"6. N=32 PSNR {psnr(img, avg[32]):.1f} dB")

    def bar(w, txt):
        b = np.full((32, w, 3), 45, np.uint8)
        cv2.putText(b, txt, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        return b

    row1 = np.vstack([bar(sum(x.shape[1] for x in [p0, p1, p2]), "Gốc + Nhiễu (sigma=30)"), np.hstack([p0, p1, p2])])
    row2 = np.vstack([bar(sum(x.shape[1] for x in [p3, p4, p5]), "Trung bình N ảnh: sigma_eff = sigma/sqrt(N)"), np.hstack([p3, p4, p5])])

    gap = np.full((10, row1.shape[1], 3), 200, np.uint8)
    title = np.full((40, row1.shape[1], 3), 30, np.uint8)
    cv2.putText(title, "Bài 1: Image Averaging  |  f_hat=1/N sum g_i  sigma_eff=sigma/sqrt(N)",
                (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 0), 1, cv2.LINE_AA)

    out = np.vstack([title, row1, gap, row2])
    cv2.imwrite(os.path.join(DIR, "comparison.png"), out)
    print(f"[DONE] comparison.png {out.shape[1]}x{out.shape[0]}")


if __name__ == "__main__":
    main()
