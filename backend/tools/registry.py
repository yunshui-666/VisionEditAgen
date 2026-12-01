from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from backend.models import EditTask, Operation
from backend.providers.base import Capabilities
from backend.tools.image_processing import adjust_brightness, adjust_saturation, crop_image
from backend.tools.mask import expand_mask, shrink_mask


@dataclass(frozen=True)
class Tool:
    name: str
    engine: str
    mask_mode: str
    run: Optional[Callable] = None


TOOLS = {
    tool.name: tool for tool in (
        Tool("remove_object", "cloud", "optional"),
        Tool("add_object", "cloud", "optional"),
        Tool("replace_object", "cloud", "optional"),
        Tool("modify_object", "cloud", "optional"),
        Tool("adjust_brightness", "cpu", "none", adjust_brightness),
        Tool("adjust_saturation", "cpu", "none", adjust_saturation),
        Tool("crop_image", "cpu", "none", crop_image),
        Tool("adjust_mask", "cpu", "required", lambda mask, pixels: (
            expand_mask(mask, pixels) if pixels >= 0 else shrink_mask(mask, -pixels))),
        Tool("restore_version", "storage", "none"),
        Tool("preserve_background", "cpu", "required",
             lambda source, edited, mask: np.where(mask[..., None] > 0, edited, source)),
    )
}


def select_tool(task: EditTask, has_mask: bool, capabilities: Capabilities) -> tuple[Tool, str, str]:
    if task.adjustment:
        tool_name = {"brightness": "adjust_brightness", "saturation": "adjust_saturation",
                     "crop": "crop_image"}[task.adjustment.kind]
        return TOOLS[tool_name], "none", "确定性操作由 OpenCV 执行"
    tool_name = {Operation.ADD: "add_object", Operation.REMOVE: "remove_object",
                 Operation.REPLACE: "replace_object"}.get(task.operation, "modify_object")
    if has_mask and capabilities.mask:
        return TOOLS[tool_name], "native", capabilities.region_description
    if capabilities.full_image:
        message = "服务缺少原生 Mask 能力，使用全图指令模式并检查保护区" if has_mask else "使用全图指令模式"
        return TOOLS[tool_name], "full", message
    raise ValueError("所选 Provider 既无法消费当前 Mask，也不支持全图编辑")


def edit_mask(mask: np.ndarray, change: int) -> np.ndarray:
    result = TOOLS["adjust_mask"].run(mask, change)
    if not np.any(result):
        raise ValueError("缩小后 Mask 为空")
    return result
