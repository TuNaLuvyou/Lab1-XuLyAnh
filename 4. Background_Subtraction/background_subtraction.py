"""
Bài 4: Trừ nền video - tách người khỏi nền và cập nhật nền theo thời gian (slide trang 5)
Công thức: foreground = |curr-bg| > theta,  BG[t] = alpha*BG[t-1] + (1-alpha)*New[t]
"""
import cv2
import numpy as np
import os
import glob

DIR = os.path.dirname(os.path.abspath(__file__))
BG = os.path.join(DIR, "Background_Subtraction_background.png")
CURR = os.path.join(DIR, "Background_Subtraction_curr.png")
GT = os.path.join(DIR, "Background_Subtraction_thresh.png")
VIDEO = os.path.join(DIR, "surveillance.avi") if os.path.exists(os.path.join(DIR, "surveillance.avi")) else os.path.join(DIR, "surveillance.mpg")

THETA = 30   # ngưỡng tách nền
ALPHA = 0.95  # hệ số cập nhật nền


def label(img, text):
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    hd = np.full((28, img.shape[1], 3), 255, np.uint8)
    cv2.putText(hd, text, (5, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([hd, img])


def evaluate(pred, gt):
    """Tính ACC và IoU so với ground truth."""
    pb = (pred > 0).astype(np.uint8)
    gb = (gt > 0).astype(np.uint8)
    tp = np.sum((pb == 1) & (gb == 1))
    tn = np.sum((pb == 0) & (gb == 0))
    fp = np.sum((pb == 1) & (gb == 0))
    fn = np.sum((pb == 0) & (gb == 1))
    acc = (tp + tn) / pred.size
    iou = tp / (tp + fp + fn + 1e-12)
    return acc, iou


def process_static():
    """Xử lý 1 frame tĩnh: |curr - bg| > theta."""
    bg = cv2.imread(BG, cv2.IMREAD_GRAYSCALE)
    curr = cv2.imread(CURR, cv2.IMREAD_GRAYSCALE)
    gt = cv2.imread(GT, cv2.IMREAD_GRAYSCALE)
    if bg is None or curr is None:
        print("[ERROR] Không đọc được background/curr")
        return None

    diff = cv2.absdiff(curr, bg)
    _, fg = cv2.threshold(diff, THETA, 255, cv2.THRESH_BINARY)

    # Khử nhiễu bằng morphology
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    clean = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel)
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel)

    _, otsu = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Đánh giá nếu có ground truth
    if gt is not None:
        gt_bin = (gt > 127).astype(np.uint8) * 255
        for name, pred in [(f"theta{THETA}", fg), ("clean", clean), ("otsu", otsu)]:
            acc, iou = evaluate(pred, gt_bin)
            print(f"  [EVAL {name}] ACC={acc:.4f} IoU={iou:.4f}")

    panels = [(bg, "1. Background"), (curr, "2. Current"), (diff, "3. Diff"),
              (fg, f"4. Theta={THETA}"), (clean, "5. Clean"), (otsu, "6. Otsu")]
    labeled = [label(p, t) for p, t in panels]
    row1 = np.hstack(labeled[:3])
    row2 = np.hstack(labeled[3:])

    title = np.full((36, row1.shape[1], 3), 30, np.uint8)
    cv2.putText(title, "Background Subtraction - |curr-bg| > theta", (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    out = np.vstack([title, row1, np.full((8, row1.shape[1], 3), 200, np.uint8), row2])
    cv2.imwrite(os.path.join(DIR, "comparison.png"), out)
    print(f"[DONE] comparison.png {out.shape[1]}x{out.shape[0]}")
    return bg


def process_video(bg_init):
    """Xử lý video: tách foreground và cập nhật nền liên tục."""
    if not os.path.exists(VIDEO):
        print("[SKIP] Không tìm thấy video")
        return

    cap = cv2.VideoCapture(VIDEO)
    if not cap.isOpened():
        print(f"[ERROR] Không mở được {VIDEO}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 20
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[VIDEO] {w}x{h} {int(cap.get(cv2.CAP_PROP_FRAME_COUNT))} frames  theta={THETA} alpha={ALPHA}")

    # Khởi tạo nền từ ảnh mẫu
    bg = cv2.resize(bg_init, (w, h)).astype(np.float32) if bg_init is not None else None

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_fg = cv2.VideoWriter(os.path.join(DIR, "video_foreground.mp4"), fourcc, fps, (w, h), False)
    gray_mode = True
    if not out_fg.isOpened():
        out_fg = cv2.VideoWriter(os.path.join(DIR, "video_foreground.mp4"), fourcc, fps, (w, h), True)
        gray_mode = False
    out_ov = cv2.VideoWriter(os.path.join(DIR, "video_overlay.mp4"), fourcc, fps, (w, h), True)
    out_mov = cv2.VideoWriter(os.path.join(DIR, "video_overlay.mov"), fourcc, fps, (w, h), True)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    n = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if bg is None:
            bg = gray.astype(np.float32)

        # Tách foreground
        _, fg = cv2.threshold(cv2.absdiff(gray, bg.astype(np.uint8)), THETA, 255, cv2.THRESH_BINARY)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel)  # lọc nhiễu nhỏ

        # Cập nhật nền
        bg = ALPHA * bg + (1 - ALPHA) * gray.astype(np.float32)

        out_fg.write(fg if gray_mode else cv2.cvtColor(fg, cv2.COLOR_GRAY2BGR))
        ov = frame.copy()
        ov[fg > 0] = [0, 0, 255]
        blended = cv2.addWeighted(frame, 0.7, ov, 0.3, 0)
        out_ov.write(blended)
        out_mov.write(blended)
        n += 1

    cap.release()
    out_fg.release()
    out_ov.release()
    out_mov.release()
    print(f"[DONE] video {n} frames")


def main():
    bg = process_static()   # làm ảnh tĩnh trước
    process_video(bg)       # rồi chạy video


if __name__ == "__main__":
    main()
