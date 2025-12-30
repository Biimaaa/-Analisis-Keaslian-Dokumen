import cv2
import numpy as np

# ===============================
# 1. Pixel Gradient Anomaly (FIX BUG)
# ===============================
def pixel_gradient_anomaly(gray, threshold=25):
    gx = cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_16S, 0, 1, ksize=3)

    grad = cv2.convertScaleAbs(
        cv2.addWeighted(cv2.abs(gx), 1.0, cv2.abs(gy), 1.0, 0)
    )

    _, mask = cv2.threshold(grad, threshold, 255, cv2.THRESH_BINARY)
    return mask


# ===============================
# 2. Local Noise Inconsistency
# ===============================
def local_noise_anomaly(gray, blur=5):
    smooth = cv2.GaussianBlur(gray, (blur, blur), 0)
    noise = cv2.absdiff(gray, smooth)

    _, mask = cv2.threshold(noise, 15, 255, cv2.THRESH_BINARY)
    return mask


# ===============================
# 3. Texture Density (LBP-like)
# ===============================
def texture_density(gray):
    lap = cv2.Laplacian(gray, cv2.CV_16S)
    lap = cv2.convertScaleAbs(lap)

    _, mask = cv2.threshold(lap, 20, 255, cv2.THRESH_BINARY)
    return mask


# ===============================
# 4. Level Sweep (BARU)
# ===============================
def level_sweep(gray, sweep=8, width=12):
    """
    sweep  : jarak antar level
    width  : toleransi level
    """

    h, w = gray.shape
    final = np.zeros((h, w), dtype=np.uint8)

    for level in range(0, 256, sweep):
        lower = max(level - width, 0)
        upper = min(level + width, 255)

        mask = cv2.inRange(gray, lower, upper)
        final = cv2.bitwise_or(final, mask)

    return final


# ===============================
# 5. Combine Masks (FIX ERROR SIZE)
# ===============================
def combine_masks(masks, shape):
    h, w = shape
    final = np.zeros((h, w), dtype=np.uint8)

    for m in masks:
        if m is None:
            continue

        if m.shape != (h, w):
            m = cv2.resize(m, (w, h))

        m = m.astype(np.uint8)
        final = cv2.bitwise_or(final, m)

    return final
