from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from backend.models import Box


def create_mask_from_bbox(width: int, height: int, box: Box) -> np.ndarray:
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError("Mask 坐标超出图片范围或为空")
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[y1:y2, x1:x2] = 255
    return mask


def _kernel(radius: int) -> np.ndarray:
    if radius < 0:
        raise ValueError("半径不能为负")
    return cv2.getStructuringElement(cv2.MORPH_RECT, (2 * radius + 1, 2 * radius + 1))


def dilate_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    return cv2.dilate(mask, _kernel(radius))


def erode_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    return cv2.erode(mask, _kernel(radius), borderType=cv2.BORDER_CONSTANT, borderValue=0)


def expand_mask(mask: np.ndarray, pixels: int) -> np.ndarray:
    return dilate_mask(mask, pixels)


def shrink_mask(mask: np.ndarray, pixels: int) -> np.ndarray:
    return erode_mask(mask, pixels)


def feather_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    return cv2.GaussianBlur(mask, _kernel(radius).shape, 0) if radius else mask.copy()


def merge_masks(*masks: np.ndarray) -> np.ndarray:
    return np.maximum.reduce(masks)


def visualize_mask(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    alpha = mask[..., None].astype(np.float32) / 255 * 0.42
    color = np.array([112, 244, 178], dtype=np.float32)
    return np.rint(image * (1 - alpha) + color * alpha).astype(np.uint8)


def crop_region(image: np.ndarray, box: Box) -> np.ndarray:
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= image.shape[1] and 0 <= y1 < y2 <= image.shape[0]):
        raise ValueError("裁剪区域超出图片边界")
    return image[y1:y2, x1:x2].copy()


def load_mask(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("L"))
