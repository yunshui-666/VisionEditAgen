import math
from typing import Optional

from backend.models import Box, Grounding, LocatedRegion


def to_pixels(region: LocatedRegion, width: int, height: int) -> Box:
    values = region.bbox
    unit = {"normalized_1": 1, "normalized_999": 999, "normalized_1000": 1000}
    if region.coordinate_space != "pixels":
        base = unit[region.coordinate_space]
        values = tuple(value * (width if i % 2 == 0 else height) / base for i, value in enumerate(values))
    left, right = sorted((values[0], values[2]))
    top, bottom = sorted((values[1], values[3]))
    box = (max(0, math.floor(left)), max(0, math.floor(top)),
           min(width, math.ceil(right)), min(height, math.ceil(bottom)))
    if box[2] - box[0] < 2 or box[3] - box[1] < 2:
        raise ValueError("定位框在图像内的有效区域不足 2 像素")
    return box


def choose_region(result: Grounding, width: int, height: int, confidence: float) -> tuple[Optional[Box], str]:
    if result.ambiguous or len(result.candidates) > 1:
        return None, result.reason or "存在多个候选位置，请指定目标"
    if not result.candidates:
        return None, result.reason or "未找到符合描述的目标"
    region = result.candidates[0]
    if region.confidence < confidence:
        return None, f"定位置信度 {region.confidence:.2f} 低于 {confidence:.2f}。{result.reason}"
    try:
        return to_pixels(region, width, height), result.reason
    except ValueError as error:
        return None, str(error)
