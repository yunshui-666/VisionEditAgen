from dataclasses import dataclass

from backend.models import Error
from backend.workflow.state import State


@dataclass(frozen=True)
class Correction:
    node: str
    strategy: str
    mask_change: int = 0
    technique: str = ""


def recovery(error: Error, has_mask: bool, technique: str, retryable: bool, attempts: int) -> Correction:
    if error in (Error.TARGET_NOT_FOUND, Error.WRONG_LOCATION):
        return Correction("grounding_node", "重新定位，补充定位证据")
    if error == Error.MASK_TOO_SMALL and has_mask:
        return Correction("mask_node", "扩大 Mask，覆盖遗漏边缘", mask_change=16)
    if error == Error.MASK_TOO_LARGE and has_mask:
        return Correction("mask_node", "缩小 Mask，减少编辑范围", mask_change=-7)
    if error in (Error.BACKGROUND_CHANGED, Error.PREVIOUS_TASK_BROKEN) and has_mask:
        if technique == "native":
            return Correction("tool_selection_node", "切换到生成后保护区像素复合", technique="preserve")
        return Correction("mask_node", "保留像素复合并缩小 Mask", mask_change=-5)
    if error == Error.API_ERROR or (error == Error.GENERATION_FAILED and not retryable):
        return Correction("select_task_node", "停止该子任务，保留上一成功版本")
    if error == Error.UNKNOWN_ERROR and attempts > 0:
        return Correction("select_task_node", "终止该子任务，保留上一成功版本")
    return Correction("execute_node", "优化提示词与保护约束，更新生成种子")


def next_route(state: State) -> str:
    return state["route"]
