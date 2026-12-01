from functools import wraps
import hashlib
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from langgraph.types import interrupt

from backend.config import Settings
from backend.evaluation.critic import check_cpu, combine
from backend.evaluation.visual import protected_metrics
from backend.models import (Box, EditTask, Error, Evaluation, LocatedRegion, Operation, ProviderError, RepairAdvice,
                            ReviewFinding, Scene, Version, VisualReview)
from backend.providers.base import EditRequest, ImageEditProvider, Intelligence
from backend.storage.database import Database, Journal, now
from backend.storage.images import ImageStore
from backend.storage.versions import Versions
from backend.tools.color import balance_color, preserve_recolor
from backend.tools.grounding import choose_region, to_pixels
from backend.tools.image_processing import load_rgb, pixel_crop_box, place_generated_subject
from backend.tools.mask import create_mask_from_bbox, expand_mask, load_mask, visualize_mask
from backend.tools.registry import TOOLS, edit_mask, select_tool
from backend.workflow.router import Correction, recovery
from backend.workflow.state import State

NODE_NAMES = (
    "perception_node", "planner_node", "select_task_node", "grounding_node", "mask_node",
    "tool_selection_node", "execute_node", "refine_node", "evaluate_node", "reflection_node", "commit_version_node",
    "final_review_node", "output_node",
)
MAX_STAGE_QUALITY_REPAIRS = 3
PROMPT_LABEL = "保持其他区域、原有光照、几何结构及已完成编辑。"


def _dump(model) -> dict:
    return model.model_dump(mode="json")


def _task(state: State) -> EditTask:
    return next(EditTask.model_validate(task) for task in state["tasks"]
                if task["task_id"] == state["current_task_id"])


def _update_task(state: State, **values) -> list[dict]:
    return [{**task, **values} if task["task_id"] == state["current_task_id"] else task for task in state["tasks"]]


def _attempt(state: State) -> str:
    attempt = f"{state['final_retry_count']}-{state['current_task_id']}-{state['retry_count']}"
    if (state.get("targeted_repair") or {}).get("phase") == "quality":
        return f"{attempt}-quality-{state['quality_retry_count']}"
    return attempt


def _failure(error: Error, reason: str, suggestion: str = "") -> dict:
    return _dump(Evaluation(passed=False, error_type=error, reason=reason, correction_suggestion=suggestion))


class Nodes:
    def __init__(self, settings: Settings, database: Database, images: ImageStore, versions: Versions,
                 models: dict[str, tuple[Intelligence, ImageEditProvider]]):
        self.settings = settings
        self.db = database
        self.images = images
        self.versions = versions
        self.models = models

    def instrument(self, name: str) -> Callable:
        run = getattr(self, name)

        @wraps(run)
        def node(state: State) -> State:
            journal = Journal(self.db, state["job_id"], self.settings)
            if name != "output_node":
                journal.check()
            entering = {**state, "node": name,
                        "status": state["status"] if name == "output_node" else "running"}
            self.db.progress(state["job_id"], entering)
            result = run(entering, journal)
            counters = self.db.job(state["job_id"])
            patch: State = {**result, "node": name, "total_api_calls": counters["api_calls"],
                            "model_calls": counters["model_calls"], "estimated_cost": counters["cost"],
                            "logs": [*state.get("logs", [])[-59:], name]}
            self.db.progress(state["job_id"], {**entering, **patch})
            return patch

        return node

    def perception_node(self, state: State, journal: Journal) -> State:
        if state["mode"] == "baseline":
            return {}
        scene = self.models[state["provider"]][0].perceive(
            self.images.path(state["original_image_path"]), state["user_instruction"], "perception", journal)
        self.db.event(state["job_id"], "perception", f"原图风格：{scene.style}",
                      source_style=scene.style, source_lighting=scene.lighting)
        return {"scene_description": _dump(scene)}

    def planner_node(self, state: State, journal: Journal) -> State:
        if state["mode"] == "baseline":
            task = EditTask(task_id="baseline", operation=Operation.GLOBAL, target="整张图片",
                            instruction=state["user_instruction"], acceptance_criteria=["完整用户指令得到满足"])
            return {"tasks": [_dump(task)]}
        plan = self.models[state["provider"]][0].plan(
            Scene.model_validate(state["scene_description"]), state["user_instruction"], "plan", journal)
        self.db.event(state["job_id"], "planning", f"已规划 {len(plan.tasks)} 个串行子任务",
                      task_ids=[task.task_id for task in plan.tasks])
        return {"tasks": [_dump(task) for task in plan.tasks]}

    def select_task_node(self, state: State, journal: Journal) -> State:
        tasks = [task.copy() for task in state["tasks"]]
        statuses = {task["task_id"]: task["status"] for task in tasks}
        for task in tasks:
            if task["status"] != "pending":
                continue
            if any(statuses[dep] != "succeeded" for dep in task["dependencies"]):
                task["status"] = statuses[task["task_id"]] = "skipped"
                self.db.event(state["job_id"], "task", "跳过未满足依赖的子任务", task_id=task["task_id"])
                continue
            task["status"] = "running"
            own = task["retry_count"]
            current_task = EditTask.model_validate(task)
            scene = state.get("scene_description")
            region_is_hint = self._region_is_hint(state)
            start_prompt = (task["instruction"] if state["mode"] == "baseline" else
                            self._prompt(current_task, scene=scene, region_is_hint=region_is_hint))
            technique = "native"
            previous_repair = state.get("correction_strategy")
            if previous_repair and previous_repair.get("global_task") == task["task_id"]:
                start_prompt = self._prompt(current_task, previous_repair["detail"], scene=scene,
                                            region_is_hint=region_is_hint)
                if (previous_repair.get("error_type") in (Error.BACKGROUND_CHANGED, Error.PREVIOUS_TASK_BROKEN)
                        and not region_is_hint):
                    technique = "preserve"
            return {
                "route": "grounding_node", "tasks": tasks, "current_task_id": task["task_id"],
                "quality_retry_count": 0, "stage_reference_version_id": state["current_version_id"],
                "retry_count": own, "generation_prompt": start_prompt, "selected_tool": None,
                "bounding_box": None, "model_bbox": None, "grounding_candidates": [], "grounding_reason": "",
                "grounding_retry_count": 0,
                "mask_path": None, "overlay_path": None, "mask_padding": 2, "scope": "",
                "technique": technique, "seed": self._seed(state, task["task_id"], own),
                "candidate_version_id": None, "candidate_image_path": None, "evaluation_result": None,
                "error_type": None, "retryable_error": False, "correction_strategy": None, "targeted_repair": None,
            }
        return {"route": "final_review_node", "tasks": tasks, "current_task_id": None}

    @staticmethod
    def _seed(state: State, task_id: str, retry: int) -> int:
        data = f"{state['user_instruction']}:{task_id}:{state['final_retry_count']}:{retry}".encode()
        return int.from_bytes(hashlib.sha256(data).digest()[:4], "big") % (2**31)

    @staticmethod
    def _addition_appearance(task: EditTask, scene: dict | None) -> str:
        if task.operation != Operation.ADD:
            return ""
        reference = scene or {}
        style = reference.get("style", "").strip()[:80]
        lighting = reference.get("lighting", "").strip()[:60]
        return (
            f"参考原图风格：{style or '从图中判断'}；光照：{lighting or '从图中判断'}。"
            "新增物体沿用原图的媒介、边缘、材质、透视与明暗表现，仅在原图风格适合时加入接触阴影。"
            "用户明确指定风格时遵循其要求。"
        )

    @classmethod
    def _prompt(cls, task: EditTask, correction: str = "", *, scene: dict | None = None,
                region_is_hint: bool = False) -> str:
        paragraphs = [(task.generation_instruction or task.instruction)[:490]]
        if not task.generation_instruction and task.operation == Operation.ADD:
            area = "在所指位置" if region_is_hint else "编辑区域内"
            paragraphs.insert(0, f"{area}呈现完整、清楚可辨的{task.target[:80]}。")
        if task.placement and not task.generation_instruction:
            paragraphs.append(f"放置位置：{task.placement[:110]}")
        if correction:
            paragraphs.append(f"本轮修正：{correction[:130]}")
        custom = "；".join(task.constraints)[:95] if not task.generation_instruction else ""
        if custom:
            label = "修补区外的保护约束" if task.operation in (Operation.REMOVE, Operation.REPLACE) else "约束"
            paragraphs.append(f"{label}：{custom}")
        protection = PROMPT_LABEL if task.operation != Operation.GLOBAL else "保持未要求修改的内容。"
        appearance = cls._addition_appearance(task, scene)
        if region_is_hint and task.operation == Operation.ADD:
            appearance = "新增主体参照原图的媒介、材质、透视和光照。画面效果以自然融合为准，遵循用户明确指定的风格。"
        suffix = " ".join(filter(None, [appearance, protection]))
        return f"{' '.join(paragraphs)[:800-len(suffix)-1]} {suffix}"

    def _parent(self, state: State) -> Version:
        return self.versions.get(state["job_id"], state["current_version_id"])

    def _region_is_hint(self, state: State) -> bool:
        return self.models[state["provider"]][1].capabilities.region_is_hint

    def grounding_node(self, state: State, journal: Journal) -> State:
        task = _task(state)
        if task.operation == Operation.GLOBAL or state["mode"] in ("baseline", "planner"):
            return {"route": "mask_node"}
        x, y, right, bottom = self._parent(state).frame
        retries = state.get("grounding_retry_count", 0)
        key = "ground:" + _attempt(state) + (f":retry-{retries}" if retries else "")
        hint = (state.get("correction_strategy") or {}).get("detail", "")
        if retries and task.operation == Operation.ADD:
            hint = "根据现有参照物重新判断新增物体的放置区。"
        try:
            grounding = self.models[state["provider"]][0].locate(
                self.images.path(state["current_image_path"]), task,
                hint, key, journal)
        except ProviderError as error:
            return self._error_route(error, "reflection_node")
        local, reason = choose_region(grounding, right-x, bottom-y, self.settings.grounding_confidence)
        candidates = []
        for candidate in grounding.candidates:
            try:
                left, top, end, low = to_pixels(candidate, right-x, bottom-y)
            except ValueError:
                continue
            candidates.append({"bbox": [left+x, top+y, end+x, low+y], "label": candidate.label,
                               "confidence": candidate.confidence})
        patch: State = {"grounding_candidates": candidates, "grounding_reason": reason}
        if local is None:
            if state["mode"] != "full-agent":
                return {**patch, **self._error_route(ProviderError(reason, Error.TARGET_NOT_FOUND),
                                                     "reflection_node")}
            if retries < state["max_retries"]:
                self.db.event(state["job_id"], "reflection", "重新定位编辑位置", task_id=task.task_id,
                              action="重新定位编辑位置", detail=reason, grounding_retry_count=retries+1)
                return {**patch, "route": "grounding_node", "grounding_retry_count": retries+1}
            event = {"token": key, "task_id": task.task_id, "reason": reason,
                     "frame": [x, y, right, bottom], "candidates": candidates}
            self.db.progress(state["job_id"], {**state, **patch, "status": "awaiting_confirmation",
                                               "correction_strategy": {"action": "等待用户框选", "detail": reason}})
            result = interrupt(event)
            if result.get("task_id") != task.task_id or result.get("token") != key:
                raise ValueError("该目标确认与当前检查点不匹配")
            left, top, end, low = result["resume_bbox"]
            if not (x <= left < end <= right and y <= top < low <= bottom and end-left >= 2 and low-top >= 2):
                raise ValueError("用户确认的像素坐标与当前图像不匹配")
            model_box = (left, top, end, low)
            patch["grounding_reason"] = "使用用户框选的真实图像区域"
            patch["generation_prompt"] = self._prompt(task, scene=state.get("scene_description"),
                                                       region_is_hint=self._region_is_hint(state))
            patch["correction_strategy"] = None
        else:
            left, top, end, low = local
            model_box = (left+x, top+y, end+x, low+y)
        self.db.event(state["job_id"], "grounding", patch["grounding_reason"],
                      task_id=task.task_id, bbox=model_box, candidates=candidates)
        return {**patch, "model_bbox": model_box, "bounding_box": model_box,
                "route": "mask_node", "error_type": None, "evaluation_result": None}

    def mask_node(self, state: State, journal: Journal) -> State:
        if state.get("model_bbox") is None:
            return {"route": "tool_selection_node"}
        source = load_rgb(self.images.path(state["current_image_path"]))
        x, y, _, _ = self._parent(state).frame
        left, top, right, bottom = state["model_bbox"]
        height, width = source.shape[:2]
        mask = create_mask_from_bbox(width, height, (left-x, top-y, right-x, bottom-y))
        try:
            mask = edit_mask(mask, state["mask_padding"])
        except ValueError as error:
            return self._error_route(ProviderError(str(error), Error.MASK_TOO_SMALL), "reflection_node")
        occupied = np.argwhere(mask)
        top, left = occupied.min(axis=0)
        bottom, right = occupied.max(axis=0)
        applied = (int(left)+x, int(top)+y, int(right)+x+1, int(bottom)+y+1)
        key_base = f"{state['job_id']}/v-{_attempt(state)}"
        mask_path, overlay = key_base + "-mask.png", key_base + "-overlay.png"
        self.images.save(mask_path, mask)
        self.images.save(overlay, visualize_mask(source, mask))
        self.db.event(state["job_id"], "mask", "已更新矩形编辑区域", task_id=state["current_task_id"],
                      bbox=applied, padding=state["mask_padding"])
        return {"route": "tool_selection_node", "bounding_box": applied,
                "mask_path": mask_path, "overlay_path": overlay, "error_type": None}

    def tool_selection_node(self, state: State, journal: Journal) -> State:
        task = _task(state)
        provider = self.models[state["provider"]][1]
        tool, scope, reason = select_tool(task, bool(state.get("mask_path")), provider.capabilities)
        if state["technique"] == "preserve" and not provider.capabilities.region_is_hint:
            reason += "；生成后在本地复合保护区"
        self.db.event(state["job_id"], "tool_selection", reason, task_id=task.task_id, tool=tool.name,
                      scope=scope, technique=state["technique"], model=provider.capabilities.model)
        return {"selected_tool": tool.name, "scope": scope, "error_type": None}

    def execute_node(self, state: State, journal: Journal) -> State:
        task = _task(state)
        job = state["job_id"]
        files = self.images
        attempt = _attempt(state)
        version_id = "v-" + attempt
        target = f"{job}/{version_id}.png"
        prior = self._parent(state)
        frame = prior.frame
        source = files.path(prior.image_path)
        tool = TOOLS[state["selected_tool"]]
        provider = self.models[state["provider"]][1]
        region_is_hint = provider.capabilities.region_is_hint
        prompt = state["generation_prompt"]
        try:
            if tool.engine == "cpu":
                adjustment = task.adjustment
                assert adjustment is not None
                rgb = load_rgb(source)
                argument = adjustment.crop_box if adjustment.kind == "crop" else adjustment.amount
                if adjustment.kind == "crop":
                    x1, y1, x2, y2 = pixel_crop_box(rgb, argument)
                    origin_x, origin_y = prior.frame[:2]
                    frame = (origin_x+x1, origin_y+y1, origin_x+x2, origin_y+y2)
                files.save(target, tool.run(rgb, argument))
                self.db.event(job, "tool_call", "执行 OpenCV 图像工具", tool=tool.name, task_id=task.task_id)
            elif state["technique"] == "zoom_preserve" and not region_is_hint:
                prompt, edited = self._edit_zoomed_addition(state, task, source, version_id, journal)
                files.save(target, edited)
            else:
                mask = files.path(state["mask_path"]) if state.get("mask_path") else None
                native = state["scope"] == "native"
                composite = state["technique"] == "preserve" and mask is not None and not region_is_hint
                if mask is not None and not native:
                    x, y = prior.frame[:2]
                    left, top, right, bottom = state["bounding_box"]
                    box = f"[{left-x},{top-y},{right-x},{bottom-y}]"
                    region_prompt = (f"用像素框 {box} 定位编辑作用点，相关视觉效果可自然延展并保留无关内容。"
                                     if region_is_hint else f"仅修改参考图像的像素区域 {box}。")
                    prompt = f"{prompt[:720]} {region_prompt}"
                stabilize = region_is_hint and state["mode"] == "full-agent" and mask is not None
                generated = f"{job}/{version_id}-raw.png" if composite or stabilize else target
                req = EditRequest(job, f"edit:{attempt}", task, prompt, source, mask if native else None,
                                  files.path(generated), state["seed"])
                provider.edit(req, journal, files.save_path)
                if composite:
                    before, after = load_rgb(source), load_rgb(req.target_path)
                    if before.shape == after.shape:
                        after = TOOLS["preserve_background"].run(before, after, load_mask(mask))
                        self.db.event(job, "tool_call", "已用父版本像素保护 Mask 外区域",
                                      tool="preserve_background", task_id=task.task_id, scope=state["scope"])
                    files.save(target, after)
                elif stabilize:
                    after = self._stabilize_color(state, task, prior, load_rgb(req.target_path), load_mask(mask))
                    files.save(target, after)
        except ProviderError as error:
            return {**self._error_route(error, "evaluate_node"),
                    "candidate_version_id": None, "candidate_image_path": None}
        except ValueError as error:
            return {**self._error_route(ProviderError(str(error), Error.GENERATION_FAILED), "evaluate_node"),
                    "candidate_version_id": None, "candidate_image_path": None}

        cumulative_key = self._cumulative_mask(state, task, prior, version_id)
        version = Version(version_id=version_id, parent_version_id=prior.version_id, task_id=task.task_id,
                          image_path=target, mask_path=state.get("mask_path"), overlay_path=state.get("overlay_path"),
                          cumulative_mask_path=cumulative_key, frame=frame, prompt=prompt,
                          tool_name=tool.name, status="candidate", created_at=now())
        self.versions.stage(job, version)
        return {"candidate_version_id": version_id, "candidate_image_path": target,
                "route": "evaluate_node", "evaluation_result": None, "error_type": None, "retryable_error": False}

    def _stabilize_color(self, state: State, task: EditTask, base: Version, candidate: np.ndarray,
                         mask: np.ndarray | None, *, phase: str | None = None) -> np.ndarray:
        if task.operation == Operation.GLOBAL:
            return candidate
        tasks = {item["task_id"]: EditTask.model_validate(item) for item in state["tasks"]}
        chain = {version.version_id: version for version in self.versions.list(state["job_id"])}
        anchor = chain["V0"]
        colors: dict[str, Version] = {}
        for version_id in state["version_history"]:
            version = chain[version_id]
            previous = tasks.get(version.task_id)
            if previous and previous.operation == Operation.GLOBAL and not (
                previous.adjustment and previous.adjustment.kind == "crop"
            ):
                anchor = version
                colors.clear()
            elif previous and previous.operation == Operation.RECOLOR and version.mask_path:
                colors.setdefault(previous.task_id, version)

        left, top, right, bottom = base.frame
        if candidate.shape[:2] != (bottom-top, right-left):
            return candidate
        edits = np.zeros(candidate.shape[:2], np.uint8) if mask is None else mask.copy()
        if anchor.version_id == "V0" and base.cumulative_mask_path:
            edits |= load_mask(self.images.path(base.cumulative_mask_path))[top:bottom, left:right]
        elif anchor.version_id != "V0" or (base.status != "original" and not base.cumulative_mask_path):
            # The current image carries an intentional global edit or has no reliable map of earlier edits.
            # A local comparison still prevents each new edit from adding another color cast.
            anchor = base
        if mask is not None or np.any(edits):
            x, y, _, _ = anchor.frame
            reference = load_rgb(self.images.path(anchor.image_path))[top-y:bottom-y, left-x:right-x]
            candidate, shift = balance_color(reference, candidate, edits)
            if np.any(shift):
                self.db.event(state["job_id"], "tool_call", "已根据保护区校正色偏", tool="balance_color",
                              task_id=task.task_id, lab_shift=[round(float(value), 2) for value in shift])

        no_exclusion = np.zeros(candidate.shape[:2], np.uint8)
        for task_id, version in colors.items():
            if task_id == task.task_id and phase not in ("quality", "final"):
                continue
            before = chain.get(version.parent_version_id)
            if not before or before.frame != version.frame:
                continue
            recolored = load_mask(self.images.path(version.mask_path))
            recolored = expand_mask(recolored, max(2, round(min(recolored.shape) * 0.04)))
            x, y, _, _ = version.frame
            bx, by, width, height = cv2.boundingRect(recolored)
            a, b = max(left, x+bx), max(top, y+by)
            c, d = min(right, x+bx+width), min(bottom, y+by+height)
            if a >= c or b >= d:
                continue
            reference_slice = np.s_[b-y:d-y, a-x:c-x]
            output_slice = np.s_[b-top:d-top, a-left:c-left]
            exclusion = no_exclusion if mask is None or task_id == task.task_id else mask
            incoming = candidate[output_slice]
            stable = preserve_recolor(load_rgb(self.images.path(before.image_path))[reference_slice],
                                       load_rgb(self.images.path(version.image_path))[reference_slice], incoming,
                                       recolored[reference_slice], exclusion[output_slice])
            if stable is not incoming:
                candidate = candidate.copy()
                candidate[output_slice] = stable
        return candidate

    def _edit_zoomed_addition(self, state: State, task: EditTask, source: Path, version_id: str,
                              journal: Journal) -> tuple[str, np.ndarray]:
        rgb = load_rgb(source)
        height, width = rgb.shape[:2]
        origin_x, origin_y, _, _ = self._parent(state).frame
        left, top, right, bottom = state["bounding_box"]
        left, right = left-origin_x, right-origin_x
        top, bottom = top-origin_y, bottom-origin_y
        pad_x = max(8, min(20, round((right-left) * .16)))
        pad_y = max(16, min(52, round((bottom-top) * .85)))
        x1, y1, x2, y2 = max(0, left-pad_x), max(0, top-pad_y), min(width, right+pad_x), min(height, bottom+pad_y)
        crop_width, crop_height = x2-x1, y2-y1
        scale = max(512 / crop_width, 512 / crop_height, 1)
        canvas = (round(crop_width * scale), round(crop_height * scale))
        if max(canvas) > 4096:
            raise ProviderError("待精修区域过窄，无法安全放大", Error.GENERATION_FAILED)
        key = f"{state['job_id']}/{version_id}"
        context_key = key + "-context.png"
        context = cv2.resize(rgb[y1:y2, x1:x2], canvas, interpolation=cv2.INTER_CUBIC)
        self.images.save(context_key, context)
        relative_height = round((bottom-top)/crop_height * 65)
        prompt = (f"在这张局部图中央新增{task.target[:80]}，完整、清楚可辨，主体高度约占局部图的"
                  f"{relative_height}%。放置要求：{(task.placement or task.instruction)[:115]}。"
                  f" {self._addition_appearance(task, state.get('scene_description'))}")
        request = EditRequest(state["job_id"], f"edit:{_attempt(state)}", task, prompt,
                              self.images.path(context_key), None,
                              self.images.path(key + "-zoom-raw.png"), state["seed"])
        self.models[state["provider"]][1].edit(request, journal, self.images.save_path)
        generated = load_rgb(request.target_path)
        extraction = task.model_copy(update={
            "operation": Operation.MODIFY, "placement": None,
            "instruction": f"只依据当前生成图定位已经可见的{task.target}。",
        })
        grounding = self.models[state["provider"]][0].locate(
            request.target_path, extraction,
            "只框生成图中清晰可见的新增目标，包含整个主体（如有果梗也包括），排除阴影和承托面。",
            f"zoom-detect:{_attempt(state)}", journal)
        box, reason = choose_region(grounding, generated.shape[1], generated.shape[0],
                                    self.settings.grounding_confidence)
        if box is None:
            raise ProviderError(f"无法可靠定位生成主体：{reason}", Error.TARGET_NOT_FOUND)
        edited = place_generated_subject(rgb, generated, box, (left, top, right, bottom))
        self.db.event(state["job_id"], "tool_call", "从放大生成图中提取主体，放回原图的指定位置",
                      tool="preserve_background", task_id=task.task_id, scope="zoomed")
        return prompt, edited

    def _cumulative_mask(self, state: State, task: EditTask, parent: Version, version_id: str) -> str | None:
        cropped = task.adjustment is not None and task.adjustment.kind == "crop"
        if parent.cumulative_mask_path:
            cumulative = load_mask(self.images.path(parent.cumulative_mask_path)).copy()
        elif parent.status == "original":
            original = load_rgb(self.images.path(state["original_image_path"]))
            cumulative = np.zeros(original.shape[:2], dtype=np.uint8)
        else:
            return None
        x1, y1, x2, y2 = parent.frame
        if state.get("mask_path"):
            current = load_mask(self.images.path(state["mask_path"]))
            cumulative[y1:y2, x1:x2] |= current
        elif task.operation == Operation.GLOBAL and not cropped and state["mode"] != "baseline":
            cumulative[y1:y2, x1:x2] = 255
        elif not cropped:
            return None
        key = f"{state['job_id']}/{version_id}-cumulative.png"
        self.images.save(key, cumulative)
        return key

    def refine_node(self, state: State, journal: Journal) -> State:
        repair = state["targeted_repair"]
        task = _task(state)
        job = state["job_id"]
        prior = self._parent(state)
        base = self.versions.get(job, repair["source_version"])
        reference = self.versions.get(job, repair["reference_version"])
        attempt = _attempt(state)
        version_id = f"v-{attempt}"
        key = f"{job}/{version_id}"
        image_path, mask_path, overlay_path = key + ".png", key + "-mask.png", key + "-overlay.png"
        source = load_rgb(self.images.path(base.image_path))
        x, y, right, bottom = base.frame
        box = repair["bbox"]
        mask = create_mask_from_bbox(right-x, bottom-y, (box[0]-x, box[1]-y, box[2]-x, box[3]-y)) if box else None
        tool_name = "restore_region" if repair["action"] == "restore" else ("refine_region" if box else "refine_image")
        provider = self.models[state["provider"]][1]
        try:
            if tool_name == "restore_region":
                original = load_rgb(self.images.path(reference.image_path))
                if base.frame != reference.frame or source.shape != original.shape:
                    raise ProviderError("修正区域与参考版本的画幅不同", Error.GENERATION_FAILED)
                generated = original
            else:
                if not (provider.capabilities.mask or provider.capabilities.full_image):
                    raise ProviderError("当前图像服务没有可用的精修能力")
                if mask is not None:
                    self.images.save(mask_path, mask)
                request = EditRequest(job, f"refine:{attempt}", task, repair["instruction"],
                                      self.images.path(base.image_path),
                                      self.images.path(mask_path) if mask is not None and provider.capabilities.mask else None,
                                      self.images.path(key + "-raw.png"), state["seed"])
                provider.edit(request, journal, self.images.save_path)
                generated = load_rgb(request.target_path)
                if generated.shape != source.shape:
                    raise ProviderError("精修结果画幅发生变化，无法安全合成", Error.GENERATION_FAILED)
                if provider.capabilities.region_is_hint and state["mode"] == "full-agent":
                    generated = self._stabilize_color(state, task, base, generated, mask, phase=repair["phase"])
            if mask is not None and (tool_name == "restore_region" or not provider.capabilities.region_is_hint):
                generated = TOOLS["preserve_background"].run(source, generated, mask)
            self.images.save(image_path, generated)
            if mask is not None:
                self.images.save(mask_path, mask)
                self.images.save(overlay_path, visualize_mask(source, mask))
        except ProviderError as error:
            return {**self._error_route(error, "evaluate_node"),
                    "candidate_version_id": None, "candidate_image_path": None}

        final = repair["phase"] == "final"
        baseline_mask = base.validation_mask_path or base.mask_path
        validation_mask = None
        if not final and baseline_mask:
            validation_mask = baseline_mask
            if tool_name == "refine_region":
                validation_mask = key + "-validation.png"
                self.images.save(validation_mask, load_mask(self.images.path(baseline_mask)) | mask)
        if final and (tool_name == "restore_region" or mask is None):
            cumulative = base.cumulative_mask_path
        else:
            cumulative = self._cumulative_mask({**state, "mask_path": mask_path if final else validation_mask},
                                               task, base if final else prior, version_id)
        version = Version(
            version_id=version_id, parent_version_id=prior.version_id, task_id=task.task_id,
            image_path=image_path, mask_path=mask_path if box else None, overlay_path=overlay_path if box else None,
            cumulative_mask_path=cumulative, validation_mask_path=validation_mask,
            repair_source_version_id=base.version_id, repair_reference_version_id=reference.version_id,
            frame=base.frame, prompt=repair["instruction"], tool_name=tool_name, status="candidate", created_at=now(),
        )
        self.versions.stage(job, version)
        action = {"restore_region": "已局部恢复参考版本", "refine_region": "已精修指定区域", "refine_image": "已精修整图"}
        self.db.event(job, "tool_call", action[tool_name], tool=tool_name, task_id=task.task_id, bbox=box, source_version=base.version_id,
                      reference_version=reference.version_id)
        return {"route": "evaluate_node", "candidate_version_id": version_id, "candidate_image_path": image_path,
                "selected_tool": tool_name, "mask_path": version.mask_path, "overlay_path": version.overlay_path,
                "bounding_box": tuple(box) if box else None, "error_type": None, "evaluation_result": None}

    def evaluate_node(self, state: State, journal: Journal) -> State:
        if not state.get("candidate_version_id"):
            self.db.event(state["job_id"], "evaluation", state["evaluation_result"]["reason"],
                          task_id=state["current_task_id"], passed=False, error_type=state["error_type"])
            return {"route": "reflection_node"}
        job = state["job_id"]
        task = _task(state)
        parent = self._parent(state)
        version = self.versions.get(job, state["candidate_version_id"])
        repair = state.get("targeted_repair")
        result = version.evaluation
        if result is None:
            before = self.images.path(parent.image_path)
            after = self.images.path(version.image_path)
            source, edited = load_rgb(before), load_rgb(after)
            h, w = edited.shape[:2]
            x1, y1, x2, y2 = version.frame
            if (w, h) != (x2-x1, y2-y1):
                result = combine(None, VisualReview(status="unaligned", reason="候选画幅与已知编辑坐标系不一致"),
                                 self.settings)
            elif repair and repair["phase"] == "final":
                all_tasks = [EditTask.model_validate(entry) for entry in _update_task(state, status="succeeded")]
                result = self._final_evaluate(state, version, all_tasks, journal)
                self._record_final(state, version, result)
            elif task.adjustment:
                semantic = check_cpu(task, version.tool_name, source, edited)
                result = combine(semantic, None, self.settings)
                history = self._completed(state)
                if result.passed and history and state["mode"] == "full-agent":
                    try:
                        semantic = self.models[state["provider"]][0].review(
                            before, after, task.instruction, [], history, f"critic:{_attempt(state)}", journal)
                        result = combine(semantic, None, self.settings, stage=True)
                    except ProviderError as error:
                        result = Evaluation(passed=False, reason=str(error), error_type=error.kind,
                                            review_pending=error.retryable)
            elif state["mode"] != "full-agent":
                result = combine(None, None, self.settings)
            else:
                audit_mask = version.validation_mask_path if repair else version.mask_path
                visual = protected_metrics(source, edited, load_mask(self.images.path(audit_mask)),
                                           self.settings.changed_pixel_threshold) if audit_mask else None
                try:
                    if repair and repair["phase"] == "quality":
                        original_stage = self.versions.get(job, state["stage_reference_version_id"])
                        before = self.images.path(original_stage.image_path)
                    result = self._review_stage(state, task, parent.frame, before, after, visual, journal)
                except ProviderError as error:
                    result = Evaluation(passed=False, reason=str(error), error_type=error.kind, visual=visual,
                                        review_pending=error.retryable)
            self.versions.assess(job, version.version_id, result)
        return {"evaluation_result": _dump(result), "error_type": result.error_type.value if result.error_type else None,
                "retryable_error": bool(result.visual and result.visual.status == "unaligned"),
                "route": "commit_version_node" if result.passed else "reflection_node"}

    def _review_stage(self, state: State, task: EditTask, frame: Box, before: Path, after: Path,
                      visual: VisualReview | None, journal: Journal) -> Evaluation:
        reviewer = self.models[state["provider"]][0]
        key = f"critic:{_attempt(state)}"
        history = [previous for previous in self._completed(state) if previous.task_id != task.task_id]
        enforce_protection = not self._region_is_hint(state)
        semantic = reviewer.review(before, after, task.instruction, [task], history, key, journal)
        first = combine(semantic, visual, self.settings, enforce_protection=enforce_protection, stage=True)
        box = state.get("model_bbox")
        previous_failed = any(checked.task_id in first.failed_task_ids for checked in history)
        if (first.passed or not box or state["provider"] == "mock" or not semantic.target_preserved or previous_failed
                or first.error_type in (Error.BACKGROUND_CHANGED, Error.PREVIOUS_TASK_BROKEN)):
            return first

        left, top, right, bottom = box
        x, y, _, _ = frame
        focus = (left-x, top-y, right-x, bottom-y)
        try:
            second = reviewer.review(before, after, task.instruction, [task], history, f"{key}:focus", journal,
                                     focus_box=focus)
        except ProviderError as error:
            self.db.event(state["job_id"], "evaluation", "局部证据复核未完成", task_id=task.task_id, phase="recheck",
                          version_id=state["candidate_version_id"], initial_reason=first.reason, detail=str(error))
            return first
        confirmed = combine(second, visual, self.settings, enforce_protection=enforce_protection, stage=True)
        self.db.event(state["job_id"], "evaluation", "已用原候选的整图和局部放大图复核", task_id=task.task_id,
                      phase="recheck",
                      version_id=state["candidate_version_id"], passed=confirmed.passed, bbox=box,
                      initial_reason=first.reason, recheck_reason=confirmed.reason)
        return confirmed

    @staticmethod
    def _completed(state: State) -> list[EditTask]:
        return [EditTask.model_validate(task) for task in state["tasks"] if task["status"] == "succeeded"]

    def reflection_node(self, state: State, journal: Journal) -> State:
        task = _task(state)
        error = Error(state["error_type"] or Error.UNKNOWN_ERROR)
        evaluation = state["evaluation_result"] or {}
        repair = state.get("targeted_repair")
        if repair and repair["phase"] == "quality":
            if evaluation.get("review_pending"):
                return {"route": "select_task_node", "targeted_repair": None}
            return self._continue_quality(state, task)
        if repair and repair["phase"] == "final":
            prior_statuses = _update_task(state, status=repair["initial_task_status"])
            if (state.get("candidate_version_id") and evaluation
                    and state["final_retry_count"] < self.settings.max_final_repairs):
                candidate = self.versions.get(state["job_id"], state["candidate_version_id"])
                tasks = [EditTask.model_validate(item) for item in prior_statuses]
                checked = Evaluation.model_validate(evaluation)
                base = candidate if checked.semantic and checked.semantic.target_preserved else self._parent(state)
                next_repair = self._prepare_final_refinement({**state, "tasks": prior_statuses}, tasks, checked, base)
                if next_repair:
                    return next_repair
            note = evaluation.get("reason") or "精修候选未通过整体验收"
            self.db.event(state["job_id"], "reflection", "精修未通过，保留精修前版本",
                          task_id=task.task_id, action="保留精修前版本", detail=note,
                          rollback_version=state["current_version_id"], error_type=error.value)
            return {"route": "output_node", "status": "partial", "targeted_repair": None,
                    "tasks": prior_statuses}
        detail = evaluation.get("correction_suggestion") or evaluation.get("reason") or "检查指令与实际效果"
        edit_feedback = evaluation.get("correction_suggestion", "") if state.get("candidate_version_id") else ""
        region_is_hint = self._region_is_hint(state)
        can_retry = (state["mode"] == "full-agent" and task.retry_count < state["max_retries"] and not task.adjustment)
        if can_retry and state.get("candidate_version_id") and evaluation:
            base = self.versions.get(state["job_id"], state["candidate_version_id"])
            checked = Evaluation.model_validate(evaluation)
            targeted = self._prepare_refinement(state, [task], checked.semantic.findings if checked.semantic else [],
                                                base, phase="local")
            if targeted:
                return targeted
        use_full_image = (
            can_retry and task.operation == Operation.ADD and error == Error.TARGET_NOT_FOUND
            and bool(state.get("candidate_version_id")) and bool(state.get("mask_path"))
            and state["scope"] == "native" and self.models[state["provider"]][1].capabilities.full_image
        )
        use_zoom = (
            can_retry and not region_is_hint and task.operation == Operation.ADD and error == Error.TARGET_NOT_FOUND
            and bool(state.get("candidate_version_id")) and bool(state.get("mask_path"))
            and state["scope"] == "full" and state["technique"] == "preserve"
            and self.models[state["provider"]][1].capabilities.full_image
        )
        if use_full_image:
            correction = (Correction("execute_node", "改用全图指令，根据定位线索生成") if region_is_hint
                          else Correction("execute_node", "改用全图指令生成，仅合成允许编辑的区域", technique="preserve"))
        elif use_zoom:
            correction = Correction("execute_node", "放大局部后生成，保留周围原图", technique="zoom_preserve")
        else:
            correction = recovery(error, bool(state.get("mask_path")) and not region_is_hint, state["technique"],
                                  state["retryable_error"], task.retry_count) if can_retry else None
        choice = correction.strategy if correction else "结束该子任务，保留上一成功版本"
        route = correction.node if correction else "select_task_node"
        retry = task.retry_count + (route != "select_task_node")
        change = correction.mask_change if correction else 0
        technique = (correction.technique or state["technique"]) if correction else state["technique"]
        padding = state["mask_padding"] + change
        seed = self._seed(state, task.task_id, retry)
        strategy = {
            "action": choice, "detail": detail, "error_type": error.value,
            "rollback_version": state["current_version_id"], "route": route,
            "before": {"padding": state["mask_padding"], "technique": state["technique"], "seed": state["seed"],
                       "prompt": state["generation_prompt"], "bbox": state.get("bounding_box")},
            "after": {"padding": padding, "technique": technique, "seed": seed,
                      "prompt": self._prompt(task, edit_feedback, scene=state.get("scene_description"), region_is_hint=region_is_hint)
                      if route != "select_task_node" else state["generation_prompt"]},
        }
        self.db.event(state["job_id"], "reflection", choice, task_id=task.task_id, **strategy)
        if route == "select_task_node":
            return {"route": route, "tasks": _update_task(state, status="failed"), "correction_strategy": strategy,
                    "targeted_repair": None}
        return {"route": route, "tasks": _update_task(state, retry_count=retry), "correction_strategy": strategy,
                "retry_count": retry, "mask_padding": padding, "technique": technique,
                "scope": "full" if use_full_image else state["scope"],
                "generation_prompt": strategy["after"]["prompt"], "seed": seed,
                "candidate_version_id": None, "candidate_image_path": None, "targeted_repair": None}

    def commit_version_node(self, state: State, journal: Journal) -> State:
        accepted = self.versions.accept(state["job_id"], state["candidate_version_id"])
        repair = state.get("targeted_repair")
        result: State = {"current_image_path": accepted.image_path, "current_version_id": accepted.version_id,
                "version_history": [*state["version_history"], accepted.version_id],
                "tasks": _update_task(state, status="succeeded"), "route": "select_task_node",
                "targeted_repair": None}
        if repair and repair["phase"] == "final":
            result.update(route="output_node", status="succeeded", final_evaluation=state["evaluation_result"],
                          tasks=[{**task, "status": "succeeded"} for task in state["tasks"]], quality_issues={})
            return result
        task = _task(state)
        result["stage_reference_version_id"] = state.get("stage_reference_version_id", state["current_version_id"])
        quality = dict(state.get("quality_issues", {}))
        semantic = accepted.evaluation.semantic
        pending = [_dump(finding) for finding in semantic.findings
                   if finding.task_id == task.task_id and finding.verdict == "deferred"] if semantic else []
        if pending:
            quality[task.task_id] = pending
        else:
            quality.pop(task.task_id, None)
        result["quality_issues"] = quality
        return {**result, **self._continue_quality({**state, **result}, task)}

    def _continue_quality(self, state: State, task: EditTask) -> State:
        pending = [ReviewFinding.model_validate(item) for item in state.get("quality_issues", {}).get(task.task_id, [])]
        if pending and state.get("quality_retry_count", 0) < MAX_STAGE_QUALITY_REPAIRS:
            current = self._parent(state)
            box = state.get("model_bbox")
            if box:
                x, y, _, _ = current.frame
                left, top, right, bottom = box
                first = pending[0]
                fallback = RepairAdvice(action="refine", instruction=f"修正{first.requirement}。{first.observation}"[:400],
                                        region=LocatedRegion(bbox=(left-x, top-y, right-x, bottom-y),
                                                             coordinate_space="pixels", label=task.target, confidence=1))
                pending.append(first.model_copy(update={"repair": fallback}))
            repair = self._prepare_refinement(state, [task], pending, current, phase="quality")
            if repair:
                return repair
        if pending:
            self.db.event(state["job_id"], "reflection", "主要效果已通过，剩余细节带入整图复查", task_id=task.task_id,
                          action="保留当前结果并继续", detail="、".join(finding.observation for finding in pending),
                          quality_attempts=state.get("quality_retry_count", 0))
        return {"route": "select_task_node", "targeted_repair": None}

    def final_review_node(self, state: State, journal: Journal) -> State:
        task_list = [EditTask.model_validate(task) for task in state["tasks"]]
        unresolved = [task.task_id for task in task_list if task.status != "succeeded"]
        current = self._parent(state)
        if current.status == "original":
            result = Evaluation(passed=False, reason="没有子任务生成通过验收的版本",
                                error_type=Error.SEMANTIC_MISMATCH, failed_task_ids=unresolved)
        elif state["mode"] != "full-agent":
            result = Evaluation(passed=not unresolved, failed_task_ids=unresolved,
                                reason="消融模式仅记录执行状态，质量由独立评测计算")
        else:
            result = self._with_unresolved(self._final_evaluate(state, current, task_list, journal), unresolved)
        self._record_final(state, current, result)
        if (not result.passed and not unresolved and state["mode"] == "full-agent"
                and current.status != "original" and state["final_retry_count"] < self.settings.max_final_repairs):
            repair = self._prepare_final_refinement(state, task_list, result, current)
            if repair:
                return {**repair, "final_evaluation": _dump(result)}
        status = "succeeded" if result.passed else ("failed" if current.status == "original" else "partial")
        return {"route": "output_node", "status": status, "final_evaluation": _dump(result),
                "quality_issues": {} if result.passed else state.get("quality_issues", {})}

    @staticmethod
    def _with_unresolved(result: Evaluation, unresolved: list[str]) -> Evaluation:
        if not unresolved:
            return result
        return result.model_copy(update={"passed": False,
            "failed_task_ids": list(dict.fromkeys([*result.failed_task_ids, *unresolved])),
            "reason": f"未完成子任务 {', '.join(unresolved)}。{result.reason}"})

    def _record_final(self, state: State, version: Version, result: Evaluation) -> None:
        self.db.event(state["job_id"], "final_review", result.reason, passed=result.passed,
                      error_type=result.error_type, failed_task_ids=result.failed_task_ids,
                      version_id=version.version_id)

    def _prepare_final_refinement(self, state: State, tasks: list[EditTask], result: Evaluation, base: Version) -> State | None:
        if not result.semantic:
            return None
        findings = result.semantic.findings
        targeted = self._prepare_refinement(state, tasks, findings, base, phase="final")
        if targeted:
            return targeted
        failed = [finding for finding in findings if finding.verdict == "failed"]
        if (not failed or not self.models[state["provider"]][1].capabilities.full_image
                or not (state.get("quality_issues") or any(item.criterion_id == "overall_appearance" for item in failed))):
            return None
        eligible = [task for task in tasks if not task.adjustment and task.status != "skipped"]
        if not eligible:
            return None
        targets = {item.task_id for item in failed}
        task = next((item for item in eligible if item.task_id in targets), eligible[0])
        detail = "。".join(finding.observation for finding in failed)
        instruction = result.correction_suggestion or detail
        return self._queue_refinement(state, task, base, self._parent(state), None, phase="final", action="refine",
                                      instruction=f"修正整图中这些明显问题。{instruction[:800]}。保留所有已经完成的编辑。",
                                      detail=detail, requirement="整图效果")

    def _prepare_refinement(self, state: State, tasks: list[EditTask], findings: list[ReviewFinding],
                            base: Version, *, phase: str) -> State | None:
        if base.frame != self._parent(state).frame:
            return None
        eligible = {task.task_id: task for task in tasks
                    if (phase != "local" or task.retry_count < state["max_retries"])
                    and not task.adjustment and task.status != "skipped"}
        verdict = "deferred" if phase == "quality" else "failed"
        region_is_hint = self._region_is_hint(state)
        x, y, right, bottom = base.frame
        for finding in findings:
            advice = finding.repair
            task = eligible.get(finding.task_id)
            if (finding.verdict != verdict or not advice or not task
                    or advice.region.confidence < self.settings.grounding_confidence):
                continue
            try:
                left, top, end, low = to_pixels(advice.region, right-x, bottom-y)
            except ValueError:
                continue
            if (advice.action == "restore" or not region_is_hint) and (end-left)*(low-top) > (right-x)*(bottom-y)*0.35:
                continue
            box = (left+x, top+y, end+x, low+y)
            reference = self._parent(state)
            if advice.action == "restore":
                if phase == "final":
                    reference = self._restore_reference(state, base, task.task_id, box)
                    if reference is None:
                        continue
                area = np.s_[top:low, left:end]
                candidate_region = load_rgb(self.images.path(base.image_path))[area]
                reference_region = load_rgb(self.images.path(reference.image_path))[area]
                if np.array_equal(candidate_region, reference_region):
                    continue
            instruction = f"{advice.instruction.rstrip('。')}。只修正这一处，保留其余已有成果和画面。"
            if advice.action == "refine" and region_is_hint:
                instruction = (f"{advice.instruction.rstrip('。')}。保留原任务约束、其余已有成果和无关内容，"
                               "让修正与原图自然融合。")
            elif advice.action == "refine":
                appearance = self._addition_appearance(task, state.get("scene_description"))
                if appearance:
                    instruction += f" {appearance}"
            if phase == "quality" and advice.action == "refine":
                if task.operation in (Operation.REMOVE, Operation.REPLACE):
                    instruction = ("用修补区边缘可见的邻近表面作参照，顺接局部纹理和明暗。保留已完成的编辑和周围物体，"
                                   "不要带回原有目标及它的残影。")
                elif task.operation == Operation.RECOLOR:
                    instruction = "保留当前已通过的颜色。延续同一表面的自然明暗和材质，让改色处过渡均匀。保持原有轮廓和其他内容。"
            return self._queue_refinement(state, task, base, reference, box, phase=phase, action=advice.action,
                                          instruction=instruction, detail=finding.observation, requirement=finding.requirement)
        return None

    def _queue_refinement(self, state: State, task: EditTask, base: Version, reference: Version, box: Box | None,
                          *, phase: str, action: str, instruction: str, detail: str, requirement: str) -> State:
        retry = task.retry_count + (phase == "local")
        final_round = state["final_retry_count"] + (phase == "final")
        quality_round = state.get("quality_retry_count", 0) + (phase == "quality")
        if phase == "final":
            issues = "、".join(issue.observation for issue in self._quality_issues(state))
            original = state["user_instruction"]
            fix = instruction[:4500 - len(original)]
            pending = issues[:4800 - len(original) - len(fix)] or "见本次修正"
            instruction = f"{fix}\n用户原始指令：{original}\n仍需复查的细节：{pending}。"
        label = "恢复误改区域" if action == "restore" else ("精修未达标区域" if box else "精修整图")
        strategy = {"action": label, "detail": detail, "requirement": requirement, "instruction": instruction, "bbox": box,
                    "repair_source_version": base.version_id, "reference_version": reference.version_id, "phase": phase}
        self.db.event(state["job_id"], "reflection", label, task_id=task.task_id, **strategy)
        return {
            "route": "refine_node", "current_task_id": task.task_id, "retry_count": retry,
            "final_retry_count": final_round, "quality_retry_count": quality_round,
            "candidate_version_id": None, "candidate_image_path": None,
            "tasks": _update_task({**state, "current_task_id": task.task_id},
                                  status="succeeded" if phase == "quality" else "running", retry_count=retry),
            "seed": self._seed({**state, "final_retry_count": final_round}, task.task_id,
                               retry + (quality_round if phase == "quality" else 0)),
            "targeted_repair": {"phase": phase, "action": action, "bbox": box, "instruction": instruction,
                                "source_version": base.version_id, "reference_version": reference.version_id,
                                "initial_task_status": task.status},
            "correction_strategy": strategy,
        }

    @staticmethod
    def _quality_issues(state: State) -> list[ReviewFinding]:
        return [ReviewFinding.model_validate(item) for entries in state.get("quality_issues", {}).values() for item in entries]

    def _restore_reference(self, state: State, current: Version, task_id: str, box: Box) -> Version | None:
        job = state["job_id"]
        chain = [self.versions.get(job, version) for version in state["version_history"]]
        index = next((i for i, version in enumerate(chain) if version.task_id == task_id), None)
        if index is None or not chain[index].parent_version_id:
            return None
        reference = self.versions.get(job, chain[index].parent_version_id)
        if reference.frame != current.frame:
            return None
        for later in chain[index+1:]:
            if later.task_id == task_id:
                continue
            path = later.validation_mask_path or later.mask_path
            if later.frame != current.frame or not path:
                return None
            x, y, _, _ = later.frame
            l, t, r, b = box
            if load_mask(self.images.path(path))[t-y:b-y, l-x:r-x].any():
                return None
        return reference

    def _final_evaluate(self, state: State, current: Version, tasks: list[EditTask], journal: Journal) -> Evaluation:
        origin = self.images.path(state["original_image_path"])
        edited = self.images.path(current.image_path)
        visual = None
        if current.cumulative_mask_path:
            cumulative = load_mask(self.images.path(current.cumulative_mask_path))
            visual = protected_metrics(load_rgb(origin), load_rgb(edited), cumulative,
                                       self.settings.changed_pixel_threshold, frame=current.frame)
        try:
            pending = self._quality_issues(state)
            semantic = self.models[state["provider"]][0].review(
                origin, edited, state["user_instruction"], tasks, [], f"final:{state['final_retry_count']}", journal,
                **({"quality_issues": pending} if pending else {}))
            return combine(semantic, visual, self.settings, enforce_protection=not self._region_is_hint(state),
                           enforce_score=False)
        except ProviderError as error:
            return Evaluation(passed=False, error_type=error.kind, reason=str(error), visual=visual,
                              review_pending=error.retryable)

    def output_node(self, state: State, journal: Journal) -> State:
        final = state.get("final_evaluation") or {}
        version_id = state["current_version_id"] if state["current_image_path"] != state["original_image_path"] else None
        message = final.get("reason", "输出已验收版本" if version_id else "暂无已验收结果")
        self.db.event(state["job_id"], "output", message, version_id=version_id)
        return {"status": state["status"]}

    @staticmethod
    def _error_route(error: ProviderError, route: str) -> State:
        return {"route": route, "error_type": error.kind.value, "retryable_error": error.retryable,
                "evaluation_result": _failure(error.kind, str(error))}
