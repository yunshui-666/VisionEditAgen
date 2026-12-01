from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from backend.models import Box, LocatedRegion
from backend.tools.grounding import to_pixels
from backend.tools.mask import crop_region


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def adjust_brightness(image: np.ndarray, amount: float) -> np.ndarray:
    table = np.clip(np.arange(256) * (1 + amount), 0, 255).astype(np.uint8)
    return cv2.LUT(image, table)


def adjust_saturation(image: np.ndarray, amount: float) -> np.ndarray:
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    hsv[..., 1] = adjust_brightness(hsv[..., 1].copy(), amount)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def crop_image(image: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray:
    return crop_region(image, pixel_crop_box(image, box))


def pixel_crop_box(image: np.ndarray, box: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
    region = LocatedRegion(bbox=box, coordinate_space="normalized_1", label="crop", confidence=1)
    return to_pixels(region, image.shape[1], image.shape[0])


def place_generated_subject(original: np.ndarray, generated: np.ndarray, subject: Box,
                            placement: Box) -> np.ndarray:
    """Extract the located foreground and fit it into the original placement region."""
    x1, y1, x2, y2 = subject
    height, width = generated.shape[:2]
    pad = max(2, min(x2-x1, y2-y1) // 40)
    left, top = max(0, x1-pad), max(0, y1-pad)
    right, bottom = min(width, x2+pad), min(height, y2+pad)
    if (right-left)*(bottom-top) > width*height*.9:
        raise ValueError("无法分离占满生成图的主体")
    selection = np.zeros((height, width), np.uint8)
    try:
        background = np.zeros((1, 65), np.float64)
        foreground = np.zeros((1, 65), np.float64)
        cv2.grabCut(generated, selection, (left, top, right-left, bottom-top),
                    background, foreground, 3, cv2.GC_INIT_WITH_RECT)
    except cv2.error as error:
        raise ValueError("生成主体的边缘无法可靠分离") from error
    selection = (selection == cv2.GC_FGD) | (selection == cv2.GC_PR_FGD)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(selection.astype(np.uint8))
    if count < 2:
        raise ValueError("没有分离出可放置的主体")
    component = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    sx, sy, sw, sh, area = map(int, stats[component])
    if area < 16:
        raise ValueError("分离的主体太小")
    alpha = (labels[sy:sy+sh, sx:sx+sw] == component).astype(np.float32)
    foreground_rgb = generated[sy:sy+sh, sx:sx+sw] * alpha[..., None]
    px1, py1, px2, py2 = placement
    margin = min(4, max(0, min(px2-px1, py2-py1) // 10))
    scale = min((px2-px1-2*margin)/sw, (py2-py1-2*margin)/sh, 1.0)
    size = (max(1, round(sw*scale)), max(1, round(sh*scale)))
    color = cv2.resize(foreground_rgb, size, interpolation=cv2.INTER_AREA)
    opacity = cv2.resize(alpha, size, interpolation=cv2.INTER_AREA)[..., None]
    place_x = px1 + (px2-px1-size[0])//2
    place_y = py2-margin-size[1]
    edited = original.copy()
    region = edited[place_y:place_y+size[1], place_x:place_x+size[0]]
    region[:] = np.clip(np.rint(color + region*(1-opacity)), 0, 255).astype(np.uint8)
    return edited
