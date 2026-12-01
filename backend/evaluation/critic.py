import numpy as np

from backend.config import Settings
from backend.evaluation.visual import visual_failure
from backend.models import EditTask, Error, Evaluation, SemanticReview, VisualReview
from backend.tools.registry import TOOLS


def check_cpu(task: EditTask, tool: str, before: np.ndarray, after: np.ndarray) -> SemanticReview:
    adjustment = task.adjustment
    assert adjustment is not None
    argument = adjustment.crop_box if adjustment.kind == "crop" else adjustment.amount
    expected = TOOLS[tool].run(before, argument)
    same = np.array_equal(after, expected)
    changed = not np.array_equal(before, after)
    # Fully clipped or constant inputs can make a requested transform a no-op.
    passed = bool(same and changed)
    return SemanticReview(task_completed=passed, target_preserved=same, constraint_satisfied=same,
                          semantic_score=1 if passed else 0,
                          error_type=None if passed else Error.SEMANTIC_MISMATCH,
                          reason="已用 OpenCV 校验确定性输出" if passed else "输出未满足参数或在该图像上无可见变化",
                          correction_suggestion="核对变换范围或幅度" if not passed else "")


def combine(semantic: SemanticReview | None, visual: VisualReview | None, settings: Settings, *,
            enforce_protection: bool = True, stage: bool = False, enforce_score: bool = True) -> Evaluation:
    passing_verdicts = {"passed", "deferred"} if stage else {"passed"}
    findings = [check for check in semantic.findings if check.verdict not in passing_verdicts] if semantic else []
    if visual and visual.status == "unaligned":
        return Evaluation(passed=False, error_type=Error.GENERATION_FAILED, reason=visual.reason,
                          correction_suggestion="保持上一成功版本的画幅和坐标系",
                          semantic=semantic, visual=visual)
    if visual and visual.status == "measured" and not enforce_protection:
        visual = visual.model_copy(update={"reason": "定位框外像素差异供参考，由画面验收区分合理延展与误改。"})
    if semantic and (findings or not semantic.task_completed or not semantic.target_preserved or not semantic.constraint_satisfied
                     or (not stage and enforce_score and semantic.semantic_score < settings.semantic_min) or semantic.error_type):
        failed_tasks = [*semantic.failed_task_ids, *(check.task_id for check in findings if check.task_id)]
        reason = f"{findings[0].requirement}：{findings[0].observation}" if findings else semantic.reason
        return Evaluation(passed=False, error_type=semantic.error_type or Error.SEMANTIC_MISMATCH,
                          reason=reason or "关键语义条件未通过",
                          correction_suggestion=semantic.correction_suggestion,
                          semantic=semantic, visual=visual, failed_task_ids=list(dict.fromkeys(failed_tasks)))
    if enforce_protection and (failure := visual_failure(visual, settings)):
        return Evaluation(passed=False, error_type=Error.BACKGROUND_CHANGED, reason=failure,
                          correction_suggestion="锁定保护区并重新评估局部结果", semantic=semantic, visual=visual)
    return Evaluation(passed=True, reason=semantic.reason if semantic else "候选已生成并通过基本格式检查",
                      semantic=semantic, visual=visual)
