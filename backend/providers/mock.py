from pathlib import Path
from typing import Callable
import re

import cv2
import numpy as np
from PIL import Image, ImageDraw

from backend.demo import BLUE, CUP, LEAF, POT, SOFA, WINDOW
from backend.models import (Box, EditTask, Error, GlobalAdjustment, Grounding, LocatedRegion,
                            Operation, Plan, ProviderError, RepairAdvice, ReviewFinding, Scene, SceneObject,
                            SemanticReview)
from backend.providers.base import CallJournal, Capabilities, EditRequest
from backend.tools.image_processing import load_rgb
from backend.tools.mask import load_mask


def _matches(image: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    return np.all(image == color, axis=-1)


def _bounds(pixels: np.ndarray):
    rows, cols = np.nonzero(pixels)
    if len(rows) < 12:
        return None
    return int(cols.min()), int(rows.min()), int(cols.max()) + 1, int(rows.max()) + 1


def _themes(text: str) -> list[tuple[str, Operation]]:
    text = text.casefold()
    concepts = [
        ("沙发", Operation.RECOLOR, r"深蓝|蓝色|\bblue\b", r"沙发|\bsofa\b"),
        ("杯子", Operation.REMOVE, r"删|移除|去掉|去除|\bremove\b", r"杯|\bcup\b"),
        ("绿植", Operation.ADD, r"添加|放一|加一|增加|\badd\b", r"绿植|盆栽|\bplant\b"),
    ]
    matched = []
    for target, operation, action, noun in concepts:
        obj = re.search(noun, text)
        if obj and re.search(action, text):
            matched.append((obj.start(), target, operation))
    return [(target, operation) for _, target, operation in sorted(matched)]


def _mock_tasks(instruction: str) -> list[EditTask]:
    tasks: list[EditTask] = []
    descriptions = {
        "沙发": ("将沙发改成深蓝色", "沙发主体为深蓝，轮廓保持", None),
        "杯子": ("删除桌上的杯子", "桌上红杯完全消失", None),
        "绿植": ("在窗边添加一盆绿植", "窗边出现绿色盆栽", "窗下右侧空白区域"),
    }
    for target, operation in _themes(instruction):
        action, criterion, placement = descriptions[target]
        tasks.append(EditTask(task_id=f"t{len(tasks)+1}", operation=operation, target=target,
                              instruction=action, placement=placement, acceptance_criteria=[criterion]))
    for kind, names in (("brightness", r"亮度|调亮|调暗|brightness"), ("saturation", r"饱和度|saturation")):
        if re.search(names, instruction, re.I):
            decrease = re.search(r"降低|减少|调暗|darker|decrease", instruction, re.I)
            percentage = re.search(r"(\d{1,3})\s*%", instruction)
            amount = min(1, int(percentage[1]) / 100) if percentage else 0.2
            tasks.append(EditTask(task_id=f"t{len(tasks)+1}", target="整张图片", operation=Operation.GLOBAL,
                                  instruction=instruction, acceptance_criteria=["全图属性按指定方向调整"],
                                  adjustment=GlobalAdjustment(kind=kind, amount=-amount if decrease else amount)))
    crop = re.search(r"(?:裁剪|\bcrop\b).*?\[([0-9.,\s]+)\]", instruction, re.I)
    if crop:
        values = tuple(float(value) for value in crop[1].split(","))
        tasks.append(EditTask(task_id=f"t{len(tasks)+1}", target="整张图片", operation=Operation.GLOBAL,
                              instruction=instruction, acceptance_criteria=["按所给矩形裁剪"],
                              adjustment=GlobalAdjustment(kind="crop", crop_box=values)))
    if not tasks:
        raise ProviderError("Mock 仅识别示例客厅指令、亮度、饱和度及带 [x1,y1,x2,y2] 的裁剪")
    if re.search(r"保持|preserve|unchanged", instruction, re.I):
        tasks = [task.model_copy(update={"constraints": ["保护非编辑区域"]}) for task in tasks]
    return tasks


class MockProvider:
    capabilities = Capabilities("mock", "CPU 模拟", mask=True, full_image=True, simulated=True)

    def perceive(self, image: Path, instruction: str, key: str, journal: CallJournal) -> Scene:
        journal.consume("mock.perception", 0, key=key)
        rgb = load_rgb(image)
        objects = []
        for name, color_name, color in (("沙发", "棕色", SOFA), ("杯子", "红色", CUP), ("窗户", "浅蓝", WINDOW)):
            box = _bounds(_matches(rgb, color))
            if box:
                objects.append(SceneObject(name=name, color=color_name, position=str(box)))
        return Scene(scene_type="Mock 客厅" if objects else "未知场景",
                     objects=objects, relationships=["红杯位于桌上"] if len(objects) == 3 else [],
                     style="CPU 示例", lighting="未评估",
                     protected_content=["非编辑区域"] if "保持" in instruction else [])

    def plan(self, scene: Scene, instruction: str, key: str, journal: CallJournal) -> Plan:
        journal.consume("mock.plan", 0, key=key)
        return Plan(tasks=_mock_tasks(instruction))

    def locate(self, image: Path, task: EditTask, hint: str, key: str, journal: CallJournal) -> Grounding:
        journal.consume("mock.grounding", 0, key=key)
        rgb = load_rgb(image)
        box = None
        if task.target == "沙发":
            box = _bounds(_matches(rgb, SOFA))
        elif task.target == "杯子":
            box = _bounds(_matches(rgb, CUP))
            if box:
                # Reproduce an imperfect detector on the fixture: the thin handle falls outside.
                x1, y1, x2, y2 = box
                box = (x1, y1, max(x1 + 2, x2 - 9), y2)
        elif task.target == "绿植":
            if task.operation == Operation.ADD:
                window = _bounds(_matches(rgb, WINDOW))
                if window:
                    x1, _, x2, y2 = window
                    box = (x1 + (x2-x1)//2, y2 + 33, x2, min(rgb.shape[0], y2 + 177))
            else:
                box = _bounds(_matches(rgb, LEAF))
        if not box:
            return Grounding(candidates=[], ambiguous=False, reason="Mock 未检测到对应的示例色块")
        return Grounding(candidates=[LocatedRegion(bbox=box, coordinate_space="pixels", label=task.target,
                                                    confidence=0.9)],
                         ambiguous=False, reason="Mock 从示例图的实际色块计算定位框")

    def edit(self, request: EditRequest, journal: CallJournal,
             save: Callable[[Path, np.ndarray], None]) -> None:
        if request.target_path.is_file():
            return
        journal.consume("mock.image", 0, key=request.key)
        rgb = load_rgb(request.image).copy()
        mask = load_mask(request.mask) > 0 if request.mask else np.ones(rgb.shape[:2], dtype=bool)
        actions = _themes(request.task.instruction) if request.task.target == "整张图片" else [
            (request.task.target, request.task.operation)
        ]
        for target, operation in actions:
            if (target, operation) == ("沙发", Operation.RECOLOR):
                rgb[_matches(rgb, SOFA) & mask] = BLUE
            elif (target, operation) == ("杯子", Operation.REMOVE):
                pixels = _matches(rgb, CUP) & mask
                if pixels.any():
                    rgb = cv2.inpaint(rgb, pixels.astype(np.uint8) * 255, 5, cv2.INPAINT_TELEA)
            elif (target, operation) == ("绿植", Operation.ADD):
                self._add_plant(rgb, mask)
        save(request.target_path, rgb)

    @staticmethod
    def _add_plant(rgb: np.ndarray, mask: np.ndarray) -> None:
        area = _bounds(mask)
        if mask.all():
            window = _bounds(_matches(rgb, WINDOW))
            area = (window[0] + 100, window[3] + 33, window[2], window[3] + 177) if window else None
        if not area:
            return
        x1, y1, x2, y2 = area
        x, h = (x1+x2)//2, y2-y1
        width = max(3, min(30, (x2-x1)//4))
        canvas = Image.fromarray(rgb)
        draw = ImageDraw.Draw(canvas)
        draw.polygon([(x-width, y2-h//3), (x+width, y2-h//3), (x+width//2, y2-5),
                      (x-width//2, y2-5)], fill=POT)
        draw.line((x, y2-h//3, x, y1+5), fill=LEAF, width=5)
        draw.ellipse((x-width, y1+h//6, x, y1+h//2), fill=LEAF)
        draw.ellipse((x, y1+4, x+width, y1+h//3), fill=LEAF)
        rgb[mask] = np.asarray(canvas)[mask]

    def review(self, before: Path, after: Path, instruction: str, tasks: list[EditTask],
               previous: list[EditTask], key: str, journal: CallJournal, *,
               focus_box: Box | None = None, quality_issues: list[ReviewFinding] | None = None) -> SemanticReview:
        journal.consume("mock.critic", 0, key=key)
        source, rgb = load_rgb(before), load_rgb(after)
        failed: list[str] = []
        findings: list[ReviewFinding] = []
        error_type = None
        for task in tasks + previous:
            passed = True
            if task.target == "沙发":
                passed = bool(_matches(rgb, BLUE).sum() >= 12 and _matches(rgb, SOFA).sum() < 12)
            elif task.target == "杯子":
                passed = bool(_matches(rgb, CUP).sum() < 4)
                if key.startswith("critic:") and task not in previous:
                    passed = passed and bool(_matches(source, CUP).sum() >= 4)
            elif task.target == "绿植":
                window = _bounds(_matches(rgb, WINDOW))
                leaves = _bounds(_matches(rgb, LEAF))
                passed = bool(leaves and window and leaves[1] >= window[3] and leaves[2] <= window[2])
            elif task.adjustment is not None:
                # Deterministic outputs are independently verified by the per-step Critic.
                if task.adjustment.kind == "crop":
                    passed = rgb.shape[0] <= source.shape[0] and rgb.shape[1] <= source.shape[1]
                else:
                    passed = not np.array_equal(source, rgb)
            elif task.target == "整张图片":
                try:
                    sub = _mock_tasks(task.instruction)
                except ProviderError:
                    passed = False
                else:
                    if any(item.target == "整张图片" for item in sub):
                        passed = False
                    else:
                        assessment = self._check_demo_only(rgb, sub)
                        passed = assessment
            if not passed:
                failed.append(task.task_id)
                if task in previous:
                    error_type = Error.PREVIOUS_TASK_BROKEN
                elif error_type is None:
                    error_type = Error.MASK_TOO_SMALL if task.target == "杯子" and not key.startswith("final") else Error.SEMANTIC_MISMATCH
            repair = None
            observation = "Mock 像素检查通过" if passed else "Mock 像素检查未达到要求"
            if not passed and task.target == "杯子" and task not in previous:
                remaining = _bounds(_matches(rgb, CUP))
                if remaining:
                    observation = "首次编辑后，原红杯右侧仍有红色杯柄残留"
                    repair = RepairAdvice(action="refine", instruction="仅清除剩下的红色杯柄，延续现有桌面",
                                          region=LocatedRegion(bbox=remaining, coordinate_space="pixels",
                                                               label="红色残留", confidence=1))
            findings.append(ReviewFinding(task_id=task.task_id, requirement=task.acceptance_criteria[0],
                                         verdict="passed" if passed else "failed",
                                         observation=observation, repair=repair))
        return SemanticReview(
            task_completed=not failed, target_preserved=error_type != Error.PREVIOUS_TASK_BROKEN,
            constraint_satisfied=not failed, semantic_score=0.25 if failed else 1,
            error_type=error_type, failed_task_ids=failed, findings=findings,
            reason=f"Mock 像素规则未通过：{', '.join(failed)}" if failed else "Mock 像素规则通过",
            correction_suggestion="扩大杯子范围，纳入把手边缘" if error_type == Error.MASK_TOO_SMALL
            else ("复核实际编辑结果" if failed else ""))

    @staticmethod
    def _check_demo_only(rgb: np.ndarray, tasks: list[EditTask]) -> bool:
        for item in tasks:
            if item.target == "沙发" and (_matches(rgb, BLUE).sum() < 12 or _matches(rgb, SOFA).sum() >= 12):
                return False
            if item.target == "杯子" and _matches(rgb, CUP).sum() >= 4:
                return False
            if item.target == "绿植" and _matches(rgb, LEAF).sum() < 12:
                return False
        return True
