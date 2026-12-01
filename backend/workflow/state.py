from typing import Literal, TypedDict

from backend.models import Box, Mode


class State(TypedDict, total=False):
    user_id: str
    thread_id: str
    job_id: str
    user_instruction: str
    provider: str
    mode: Mode
    max_retries: int
    budget_cny: float
    original_image_path: str
    current_image_path: str
    current_version_id: str
    candidate_image_path: str | None
    candidate_version_id: str | None
    scene_description: dict
    tasks: list[dict]
    current_task_id: str | None
    bounding_box: Box | None
    model_bbox: Box | None
    grounding_candidates: list[dict]
    grounding_reason: str
    grounding_retry_count: int
    mask_path: str | None
    overlay_path: str | None
    mask_padding: int
    scope: str
    selected_tool: str | None
    generation_prompt: str
    technique: Literal["native", "preserve", "zoom_preserve"]
    seed: int
    evaluation_result: dict | None
    final_evaluation: dict | None
    error_type: str | None
    retryable_error: bool
    correction_strategy: dict | None
    targeted_repair: dict | None
    quality_issues: dict[str, list[dict]]
    quality_retry_count: int
    stage_reference_version_id: str
    retry_count: int
    final_retry_count: int
    version_history: list[str]
    total_api_calls: int
    model_calls: int
    estimated_cost: float
    status: str
    node: str
    route: str
    logs: list[str]
