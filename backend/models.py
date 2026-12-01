from enum import Enum
from typing import Annotated, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, str_strip_whitespace=True)


class Operation(str, Enum):
    ADD = "add"
    REMOVE = "remove"
    REPLACE = "replace"
    RECOLOR = "recolor"
    MODIFY = "modify"
    GLOBAL = "global_adjust"


class Error(str, Enum):
    TARGET_NOT_FOUND = "TARGET_NOT_FOUND"
    WRONG_LOCATION = "WRONG_LOCATION"
    MASK_TOO_SMALL = "MASK_TOO_SMALL"
    MASK_TOO_LARGE = "MASK_TOO_LARGE"
    SEMANTIC_MISMATCH = "SEMANTIC_MISMATCH"
    BACKGROUND_CHANGED = "BACKGROUND_CHANGED"
    PREVIOUS_TASK_BROKEN = "PREVIOUS_TASK_BROKEN"
    GENERATION_FAILED = "GENERATION_FAILED"
    API_ERROR = "API_ERROR"
    UNKNOWN_ERROR = "UNKNOWN_ERROR"


Box = tuple[int, int, int, int]
Mode = Literal["baseline", "planner", "mask-control", "full-agent"]
ProviderName = Literal["mock", "wanx", "wanx27", "seedream"]
TaskStatus = Literal["pending", "running", "succeeded", "failed", "skipped"]
Identifier = Annotated[str, Field(pattern=r"^[a-zA-Z0-9_-]{1,40}$")]


class SceneObject(Model):
    name: str
    color: str
    position: str


class Scene(Model):
    scene_type: str
    objects: list[SceneObject]
    relationships: list[str]
    style: str
    lighting: str
    protected_content: list[str]


class GlobalAdjustment(Model):
    kind: Literal["brightness", "saturation", "crop"]
    amount: Optional[float] = Field(default=None, ge=-1, le=2)
    crop_box: Optional[tuple[float, float, float, float]] = None

    @model_validator(mode="after")
    def valid_adjustment(self):
        if self.kind == "crop":
            if self.crop_box is None or self.amount is not None:
                raise ValueError("裁剪仅接受 crop_box")
            x1, y1, x2, y2 = self.crop_box
            if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
                raise ValueError("裁剪坐标必须在 0–1 内且左上先于右下")
        elif self.amount is None or self.crop_box is not None or self.amount == 0:
            raise ValueError("亮度和饱和度调整需要非零 amount")
        return self


class EditTask(Model):
    task_id: Identifier
    operation: Operation
    target: str = Field(min_length=1, max_length=400)
    instruction: str = Field(min_length=1, max_length=4000)
    generation_instruction: Optional[str] = Field(default=None, min_length=1, max_length=480)
    constraints: list[str] = Field(default_factory=list, max_length=20)
    acceptance_criteria: list[str] = Field(min_length=1, max_length=10)
    primary_goal: Optional[str] = Field(default=None, min_length=1, max_length=400)
    refinement_criteria: list[str] = Field(default_factory=list, max_length=6)
    dependencies: list[Identifier] = Field(default_factory=list, max_length=12)
    placement: Optional[str] = Field(default=None, max_length=400)
    adjustment: Optional[GlobalAdjustment] = None
    status: TaskStatus = "pending"
    retry_count: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def supports_adjustment(self):
        if self.operation != Operation.GLOBAL and self.adjustment is not None:
            raise ValueError("只有 global_adjust 可以设置 adjustment")
        return self


class Plan(Model):
    tasks: list[EditTask] = Field(min_length=1, max_length=12)

    @model_validator(mode="after")
    def dependency_order(self):
        pending = {task.task_id: task for task in self.tasks}
        if len(pending) != len(self.tasks):
            raise ValueError("task_id 必须唯一")
        ordered: list[EditTask] = []
        done: set[str] = set()
        while pending:
            task = next((item for item in pending.values() if set(item.dependencies) <= done), None)
            if task is None:
                raise ValueError("有循环依赖或依赖了不存在的任务")
            done.add(task.task_id)
            ordered.append(task.model_copy(update={"status": "pending", "retry_count": 0}))
            del pending[task.task_id]
        self.tasks = ordered
        return self


class LocatedRegion(Model):
    bbox: tuple[float, float, float, float]
    coordinate_space: Literal["pixels", "normalized_1", "normalized_999", "normalized_1000"]
    label: str
    confidence: float = Field(ge=0, le=1)


class Grounding(Model):
    candidates: list[LocatedRegion] = Field(max_length=12)
    ambiguous: bool
    reason: str


class RepairAdvice(Model):
    action: Literal["refine", "restore"]
    region: LocatedRegion
    instruction: str = Field(min_length=1, max_length=400)


class ReviewFinding(Model):
    task_id: Optional[Identifier] = None
    criterion_id: Optional[Identifier] = None
    requirement: str = Field(min_length=1, max_length=400)
    verdict: Literal["passed", "failed", "uncertain", "deferred"]
    observation: str = Field(min_length=1, max_length=500)
    repair: Optional[RepairAdvice] = None


class SemanticReview(Model):
    task_completed: bool
    target_preserved: bool
    constraint_satisfied: bool
    semantic_score: float = Field(ge=0, le=1)
    error_type: Optional[Error] = None
    reason: str
    correction_suggestion: str
    failed_task_ids: list[Identifier] = Field(default_factory=list)
    findings: list[ReviewFinding] = Field(default_factory=list, max_length=40)


class VisualReview(Model):
    status: Literal["measured", "no_protected_pixels", "insufficient_pixels", "unaligned"]
    ssim: Optional[float] = None
    mae: Optional[float] = None
    changed_ratio: Optional[float] = None
    protected_pixels: int = 0
    ssim_pixels: int = 0
    reason: str = ""


class Evaluation(Model):
    passed: bool
    review_pending: bool = False
    error_type: Optional[Error] = None
    reason: str
    correction_suggestion: str = ""
    semantic: Optional[SemanticReview] = None
    visual: Optional[VisualReview] = None
    failed_task_ids: list[str] = Field(default_factory=list)


class Version(Model):
    version_id: str
    parent_version_id: Optional[str] = None
    task_id: Optional[str] = None
    image_path: str
    mask_path: Optional[str] = None
    overlay_path: Optional[str] = None
    cumulative_mask_path: Optional[str] = None
    validation_mask_path: Optional[str] = None
    repair_source_version_id: Optional[str] = None
    repair_reference_version_id: Optional[str] = None
    frame: Box
    prompt: str = ""
    tool_name: str = ""
    evaluation: Optional[Evaluation] = None
    status: Literal["original", "candidate", "accepted", "rejected", "rolled_back", "restored"]
    created_at: str


DEFAULT_TASK_RETRIES = 4
MAX_TASK_RETRIES = 8


class JobCreate(Model):
    image_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    instruction: str = Field(min_length=2, max_length=4000)
    provider: ProviderName = "mock"
    max_retries: int = Field(default=DEFAULT_TASK_RETRIES, ge=0, le=MAX_TASK_RETRIES)


class ManualRegion(Model):
    bbox: Box
    task_id: Identifier


class RollbackRequest(Model):
    version_id: str = Field(min_length=1, max_length=100)


class JobLimit(Exception):
    """The job is canceled or has no remaining time/call/cost budget."""


class ProviderError(Exception):
    def __init__(self, message: str, kind: Error = Error.API_ERROR, *, retryable: bool = False):
        super().__init__(message)
        self.kind = kind
        self.retryable = retryable
