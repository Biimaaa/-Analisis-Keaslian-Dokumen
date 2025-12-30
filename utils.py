import cv2
import numpy as np

def apply_pixel_mask(image, mask, opacity=0.6):
    """
    Menampilkan kerapian piksel:
    - Area anomali → sharpen + kontras
    - Area normal → dibiarkan
    """

    if mask.dtype != np.uint8:
        mask = mask.astype(np.uint8)

    mask = cv2.resize(mask, (image.shape[1], image.shape[0]))
    mask = np.where(mask > 0, 255, 0).astype(np.uint8)

    # Sharpen kernel
    kernel = np.array([[0, -1, 0],
                       [-1, 5,-1],
                       [0, -1, 0]])

    sharpen = cv2.filter2D(image, -1, kernel)

    result = image.copy()
    for c in range(3):
        result[:, :, c] = np.where(
            mask == 255,
            cv2.addWeighted(image[:, :, c], 1-opacity, sharpen[:, :, c], opacity, 0),
            image[:, :, c]
        )

    return result
