from dataclasses import replace
import time

import cv2
import numpy as np
import pytest

from backend.config import Settings
from backend.demo import BLUE, CUP, DEMO_INSTRUCTION, LEAF, SOFA, demo_room
from backend.evaluation.visual import protected_metrics
from backend.models import (Error, Grounding, JobCreate, LocatedRegion, Plan, ProviderError, RepairAdvice,
                            ReviewFinding, SemanticReview)
from backend.providers.mock import MockProvider
from backend.service import Service
from backend.tools.color import balance_color, preserve_recolor
from backend.tools.image_processing import load_rgb
from backend.tools.mask import create_mask_from_bbox
from backend.workflow.router import recovery


def create(service, instruction=DEMO_INSTRUCTION, rgb=None, retries=2, mode="full-agent"):
    owner = service.db.new_session()[1]
    upload = service.save_upload(owner, demo_room() if rgb is None else rgb)
    job = service.create_job(owner, JobCreate(image_id=upload["image_id"], instruction=instruction,
                                             max_retries=retries), mode=mode)
    return owner, job


def wait(service, job, not_status):
    deadline = time.monotonic() + 12
    while time.monotonic() < deadline:
        row = service.db.job(job)
        if row["status"] not in not_status:
            return row
        time.sleep(0.03)
    raise AssertionError("任务未及时结束")


@pytest.fixture
def service(tmp_path):
    result = Service(Settings(data_dir=tmp_path))
    yield result
    result.close()


@pytest.mark.parametrize(
    ("error", "mask", "technique", "retryable", "node"),
    [(Error.MASK_TOO_SMALL, True, "native", False, "mask_node"),
     (Error.BACKGROUND_CHANGED, True, "native", False, "tool_selection_node"),
     (Error.PREVIOUS_TASK_BROKEN, True, "preserve", False, "mask_node"),
     (Error.TARGET_NOT_FOUND, False, "native", False, "grounding_node"),
     (Error.API_ERROR, False, "native", True, "select_task_node"),
     (Error.GENERATION_FAILED, True, "native", True, "execute_node"),
     (Error.GENERATION_FAILED, True, "native", False, "select_task_node")],
)
def test_reflection_routes(error, mask, technique, retryable, node):
    assert recovery(error, mask, technique, retryable, 0).node == node


def test_protected_metrics_exclude_edit_window_halo_and_report_unaligned():
    before = np.zeros((31, 31, 3), np.uint8)
    after = before.copy()
    after[10:20, 10:20] = 255
    mask = create_mask_from_bbox(31, 31, (10, 10, 20, 20))
    result = protected_metrics(before, after, mask, 16)
    assert result.ssim == pytest.approx(1)
    assert result.mae == result.changed_ratio == 0
    assert result.ssim_pixels < result.protected_pixels
    after[0, 0] = 255
    assert protected_metrics(before, after, mask, 16).changed_ratio == 1 / (31*31-100)
    assert protected_metrics(before, after[1:], mask, 16).status == "unaligned"
    assert protected_metrics(before, after, np.full((31,31), 255, np.uint8), 16).ssim is None
    assert protected_metrics(before, before[2:24, 3:21], mask, 16, frame=(3,2,21,24)).ssim == pytest.approx(1)


def test_color_correction_keeps_local_lighting_and_skips_authorized_global_color():
    original = np.full((120, 140, 3), (142, 115, 98), np.uint8)
    mask = create_mask_from_bbox(140, 120, (40, 35, 85, 70))
    generated = original.copy()
    generated[mask > 0] = (44, 80, 158)
    generated[72:90, 50:80] = (108, 85, 74)
    assert balance_color(original, generated, mask)[0] is generated
    lab = cv2.cvtColor(generated.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
    lab[..., 1:] += (-6, 9)
    tinted = np.rint(cv2.cvtColor(lab, cv2.COLOR_Lab2RGB) * 255).astype(np.uint8)
    balanced, offset = balance_color(original, tinted, mask)
    assert offset == pytest.approx([6, -9], abs=1)
    assert np.max(np.abs(balanced.astype(int) - generated)) <= 3
    assert balance_color(original, tinted, np.full_like(mask, 255))[0] is tinted


def test_recolor_chroma_guard_preserves_luminance_and_overlapping_edits():
    before = np.full((40, 40, 3), (129, 105, 87), np.uint8)
    blue = before.copy()
    blue[8:32, 8:32] = BLUE
    green = before.copy()
    green[8:32, 8:32] = (17, 59, 32)
    region = create_mask_from_bbox(40, 40, (3, 3, 35, 35))
    overlap = create_mask_from_bbox(40, 40, (23, 10, 29, 25))
    result = preserve_recolor(before, blue, green, region, overlap)
    assert np.array_equal(result[overlap > 0], green[overlap > 0])
    assert np.array_equal(result[1:5], green[1:5])
    result_lab, green_lab, blue_lab = (cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
                                     for rgb in (result, green, blue))
    assert result_lab[15, 15, 0] == pytest.approx(green_lab[15, 15, 0], abs=1)
    assert result_lab[15, 15, 1:] == pytest.approx(blue_lab[15, 15, 1:], abs=1)


def test_location_hint_edits_preserve_blue_during_refinement_and_later_generation(service, monkeypatch):
    provider = service.models["mock"][0]
    monkeypatch.setattr(provider, "capabilities", replace(provider.capabilities, region_is_hint=True))
    original_edit, original_locate = provider.edit, provider.locate
    original = demo_room()
    sofa = np.all(original == SOFA, axis=2)

    def edit(request, journal, save):
        if request.key == "edit:0-t1-0":
            return original_edit(request, journal, save)

        def tint(path, image):
            lab = cv2.cvtColor(image.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
            lab[..., 1:] += (-6, 9)
            image = np.rint(cv2.cvtColor(lab, cv2.COLOR_Lab2RGB) * 255).astype(np.uint8)
            image[sofa] = (22, 60, 40)
            save(path, image)

        original_edit(request, journal, tint)

    def review(before, after, instruction, tasks, previous, key, journal, **kwargs):
        issues = []
        if key == "critic:0-t1-0":
            issues.append(ReviewFinding(task_id="t1", requirement="表面光泽", verdict="deferred", observation="局部仍偏暗"))
        return SemanticReview(task_completed=True, target_preserved=True, constraint_satisfied=True,
                              semantic_score=1, reason="模拟验收", correction_suggestion="", findings=issues)

    def locate(image, task, hint, key, journal):
        # The mock detects exact pixel values. This fixture tests color changes with fixed geometry.
        reference = service.images.path(service.versions.get(job, "V0").image_path)
        return original_locate(reference, task, hint, key, journal)

    monkeypatch.setattr(provider, "edit", edit)
    monkeypatch.setattr(provider, "review", review)
    monkeypatch.setattr(provider, "locate", locate)
    owner, job = create(service, "将沙发改成深蓝色，在窗边添加一盆绿植。")
    service.run(job)
    view = service.job_view(job, owner)
    assert view["status"] == "succeeded", view["note"]
    for version_id in ("v-0-t1-0-quality-1", "v-0-t2-0"):
        version = service.versions.get(job, version_id)
        image = load_rgb(service.images.path(version.image_path))
        assert np.median(image[sofa, 2].astype(int) - image[sofa, 1]) > 35
        assert np.max(np.abs(image[:55].astype(int) - original[:55])) <= 3
    assert sum(event.get("tool") == "balance_color" for event in service.db.events(job)) == 2


def test_full_flow_reflects_and_preserves_rejected_branch(service):
    owner, job = create(service)
    service.run(job)
    view = service.job_view(job, owner)
    assert view["status"] == "succeeded", view["note"]
    assert [task["status"] for task in view["tasks"]] == ["succeeded"] * 3
    assert view["tasks"][1]["retry_count"] == 1
    versions = service.versions.list(job)
    rejected = next(version for version in versions if version.status == "rejected")
    accepted = next(version for version in versions if version.task_id == "t2" and version.status == "accepted")
    assert accepted.parent_version_id == rejected.parent_version_id
    assert accepted.evaluation.passed and rejected.evaluation.error_type == Error.MASK_TOO_SMALL
    assert service.images.path(rejected.overlay_path).is_file()
    reflection = next(evt for evt in service.db.events(job) if evt["kind"] == "reflection")
    assert reflection["action"] == "精修未达标区域"
    assert "杯柄" in reflection["detail"]
    assert accepted.repair_source_version_id == rejected.version_id
    first_mask = create_mask_from_bbox(960, 640, tuple(reflection["bbox"])) > 0
    assert np.array_equal(load_rgb(service.images.path(rejected.image_path))[~first_mask],
                          load_rgb(service.images.path(accepted.image_path))[~first_mask])
    assert view["final_evaluation"]["visual"]["ssim"] == pytest.approx(1)
    assert view["total_api_calls"] == 0 and view["model_calls"] > 0 and view["estimated_cost"] == 0
    final = load_rgb(service.images.path(versions[-1].image_path))
    assert np.any(np.all(final == BLUE, axis=2))
    assert np.any(np.all(final == LEAF, axis=2))
    assert not np.any(np.all(final == CUP, axis=2))


def test_restore_creates_a_new_history_entry_and_rejects_failed_candidate(service):
    owner, job = create(service)
    service.run(job)
    old = service.job_view(job, owner)["current_version"]["version_id"]
    rejected = next(v for v in service.versions.list(job) if v.status == "rejected")
    with pytest.raises(ValueError, match="验收"):
        service.versions.restore(job, rejected.version_id)
    restored = service.versions.restore(job, "V0")
    assert restored.parent_version_id == "V0"
    assert restored.status == "restored"
    assert service.versions.get(job, old).status == "accepted"
    view = service.job_view(job, owner)
    assert view["status"] == "partial" and view["final_evaluation"] is None
    assert view["evaluation_result"] is None and "live_overlay_url" not in view
    assert all(task["status"] == "pending" for task in view["tasks"])
    assert view["current_version"]["version_id"] == restored.version_id
    assert len(service.versions.list(job)) == 6


def test_manual_interrupt_persists_across_restart(tmp_path):
    settings = Settings(data_dir=tmp_path)
    source = np.full((140, 180, 3), 100, np.uint8)
    source[36:38, 45:50] = CUP  # The color region is below the detector's 12-pixel threshold.
    first = Service(settings)
    try:
        owner, job = create(first, instruction="删除杯子", rgb=source, retries=0)
        first.run(job)
        view = first.job_view(job, owner)
        assert view["status"] == "awaiting_confirmation", view["note"]
        assert view["grounding_candidates"] == []
    finally:
        first.close()
    service = Service(settings)
    try:
        with pytest.raises(ValueError, match="范围"):
            service.confirm(job, "t1", (10, 10, 1000, 1000))
        service.confirm(job, "t1", (10, 15, 70, 90))
        row = wait(service, job, ("queued", "running", "awaiting_confirmation"))
        assert row["status"] == "succeeded", row["note"]
        relevant = [event for event in service.db.events(job) if event["kind"] == "grounding"]
        assert relevant[0]["bbox"] == [10, 15, 70, 90]
        grounding_calls = [event for event in service.db.events(job) if event["message"] == "mock.grounding"]
        assert len(grounding_calls) == 1
    finally:
        service.close()


def test_job_budget_keeps_v0(tmp_path):
    service = Service(Settings(data_dir=tmp_path, max_api_calls=1))
    try:
        owner, job = create(service)
        service.run(job)
        view = service.job_view(job, owner)
        assert view["status"] == "failed" and view["current_version"]["version_id"] == "V0"
        assert view["result_version"] is None
        assert "调用次数" in view["note"]
    finally:
        service.close()


def test_grounding_retry_keeps_image_retry_and_clean_generation_instruction(service, monkeypatch):
    provider = service.models["mock"][0]
    original_locate, original_plan = provider.locate, provider.plan
    seen = []
    enriched = "在窗下右侧的空白区域放一盆绿植，参考旁边窗台的光照，保留桌面和原有物件。"

    def plan(scene, instruction, key, journal):
        task = original_plan(scene, instruction, key, journal).tasks[0]
        return Plan(tasks=[task.model_copy(update={"generation_instruction": enriched})])

    def locate(image, task, hint, key, journal):
        seen.append(hint)
        if len(seen) == 1:
            return Grounding(candidates=[], ambiguous=False, reason="新增主体尚不存在，candidates 为空")
        return original_locate(image, task, hint, key, journal)

    monkeypatch.setattr(provider, "plan", plan)
    monkeypatch.setattr(provider, "locate", locate)
    owner, job_id = create(service, "在窗边添加一盆绿植", retries=1)
    service.run(job_id)
    view = service.job_view(job_id, owner)
    assert view["status"] == "succeeded", view["note"]
    assert view["tasks"][0]["retry_count"] == 0 and len(seen) == 2
    assert "candidates" not in seen[1]
    version = service.versions.list(job_id)[-1]
    assert version.prompt.startswith(enriched) and "candidates" not in version.prompt


def test_review_unavailable_keeps_one_generated_candidate_pending(service, monkeypatch):
    provider = service.models["mock"][0]

    def review(*args, **kwargs):
        raise ProviderError("视觉审查请求中断，已有图像保留为待复查", retryable=True)

    monkeypatch.setattr(provider, "review", review)
    owner, job_id = create(service, "在窗边添加一盆绿植", retries=2)
    service.run(job_id)
    versions = service.versions.list(job_id)
    assert len(versions) == 2 and versions[-1].status == "candidate"
    assert versions[-1].evaluation.review_pending
    assert service.job_view(job_id, owner)["result_version"] is None


def test_crop_uses_original_frame_and_zero_protected_error(service):
    owner, job = create(service, instruction="裁剪 [0.1,0.2,0.8,0.9]")
    service.run(job)
    view = service.job_view(job, owner)
    assert view["status"] == "succeeded", view["note"]
    assert view["current_version"]["frame"] == [96, 128, 768, 576]
    assert view["final_evaluation"]["visual"]["ssim"] == 1


def test_accepted_stage_remains_visible_when_later_edit_and_final_review_fail(service, monkeypatch):
    from backend.models import SemanticReview
    mock = service.models["mock"][0]
    original_edit, original_review = mock.edit, mock.review
    approval_during_second_edit = []

    def edit(request, journal, save):
        if request.task.task_id == "t2":
            approval_during_second_edit.append(service.job_view(job, owner)["result_version"])
            save(request.target_path, load_rgb(request.image))
            return
        original_edit(request, journal, save)

    def review(before, after, instruction, tasks, previous, key, journal):
        if key.startswith("final:"):
            return SemanticReview(task_completed=False, target_preserved=True, constraint_satisfied=False,
                                  semantic_score=.4, error_type=Error.BACKGROUND_CHANGED,
                                  reason="整图复查发现背景变化", correction_suggestion="", failed_task_ids=["t1"])
        return original_review(before, after, instruction, tasks, previous, key, journal)

    monkeypatch.setattr(mock, "edit", edit)
    monkeypatch.setattr(mock, "review", review)
    owner, job = create(service, "将沙发改成深蓝色，删除桌上的杯子。", retries=0)
    assert service.job_view(job, owner)["result_version"] is None
    service.run(job)
    view = service.job_view(job, owner)
    assert view["status"] == "partial", view["note"]
    assert [task["status"] for task in view["tasks"]] == ["succeeded", "failed"]
    assert view["result_version"]["task_id"] == "t1"
    assert view["result_version"]["status"] == "accepted"
    assert approval_during_second_edit == [view["result_version"]]
    output = next(event for event in service.db.events(job) if event["kind"] == "output")
    assert output["version_id"] == view["result_version"]["version_id"]


@pytest.mark.parametrize("passes_recheck", [True, False])
def test_stage_review_rechecks_the_same_image_before_regenerating(tmp_path, monkeypatch, passes_recheck):
    service = Service(Settings(data_dir=tmp_path, deepseek_api_key="test", dashscope_api_key="test"))
    mock = MockProvider()
    service.models["wanx27"] = (mock, mock)
    original_review = mock.review
    reviewed = []

    def review(before, after, instruction, tasks, previous, key, journal, *, focus_box=None):
        if key.startswith("critic:"):
            assert len(tasks) == 1 and instruction == tasks[0].instruction
        else:
            assert instruction == DEMO_INSTRUCTION
        result = original_review(before, after, instruction, tasks, previous, key, journal)
        if key.startswith("critic:0-t1-0"):
            reviewed.append((after, focus_box))
            if focus_box is None:
                return result.model_copy(update={"task_completed": False, "error_type": Error.SEMANTIC_MISMATCH,
                                                 "reason": "模型误判仍是原色"})
            if not passes_recheck:
                return result.model_copy(update={"constraint_satisfied": False, "error_type": Error.SEMANTIC_MISMATCH,
                                                 "reason": "颜色已变更，但存在明显接缝"})
        return result

    monkeypatch.setattr(mock, "review", review)
    try:
        owner = service.db.new_session()[1]
        upload = service.save_upload(owner, demo_room())
        job = service.create_job(owner, JobCreate(image_id=upload["image_id"], instruction=DEMO_INSTRUCTION,
                                                 provider="wanx27", max_retries=2))
        service.run(job)
        view = service.job_view(job, owner)
        events = service.db.events(job)
        first_target = next(event["bbox"] for event in events if event["kind"] == "grounding"
                            and event["task_id"] == "t1")
        assert len(reviewed) == 2
        assert reviewed == [(reviewed[0][0], None), (reviewed[0][0], tuple(first_target))]
        assert view["status"] == "succeeded", view["note"]
        assert view["tasks"][0]["retry_count"] == int(not passes_recheck)
        checked = next(event for event in events if event.get("phase") == "recheck" and event["task_id"] == "t1")
        assert checked["passed"] == passes_recheck
        if not passes_recheck:
            rejected = service.versions.get(job, checked["version_id"])
            assert rejected.evaluation.reason == checked["recheck_reason"] == "颜色已变更，但存在明显接缝"
    finally:
        service.close()


def finding_for(task_id, action, box, observation):
    return ReviewFinding(task_id=task_id, requirement="单独验收未达标的区域", verdict="failed",
                         observation=observation, repair=RepairAdvice(
                             action=action, instruction=observation,
                             region=LocatedRegion(bbox=box, coordinate_space="pixels", label="精修位置", confidence=1)))


@pytest.mark.parametrize(("style", "lighting"), [
    ("平面插画，纯色色块，边缘清晰", "均匀照明，无明显投影"),
    ("写实摄影，真实材质和景深", "左侧窗户的柔和自然光"),
])
def test_addition_passes_perceived_source_appearance_to_editor(service, monkeypatch, style, lighting):
    mock = service.models["mock"][0]
    original_perceive = mock.perceive
    original_edit = mock.edit
    actual_prompts = []

    def perceive(*args):
        return original_perceive(*args).model_copy(update={"style": style, "lighting": lighting})

    def edit(request, journal, save):
        actual_prompts.append(request.prompt)
        original_edit(request, journal, save)

    monkeypatch.setattr(mock, "perceive", perceive)
    monkeypatch.setattr(mock, "edit", edit)
    owner, job = create(service, "在窗边添加一盆绿植")
    service.run(job)
    view = service.job_view(job, owner)
    assert view["status"] == "succeeded", view["note"]
    assert len(actual_prompts) == 1
    prompt = actual_prompts[0]
    assert f"参考原图风格：{style}" in prompt and f"光照：{lighting}" in prompt
    assert "接触阴影" in prompt and "用户明确指定风格时遵循其要求" in prompt
    assert prompt.startswith("编辑区域内呈现完整、清楚可辨的绿植。")
    assert service.versions.list(job)[-1].prompt == prompt
    assert any(event.get("source_style") == style for event in service.db.events(job))


@pytest.mark.parametrize("zoom", [False, True])
def test_missing_addition_can_fall_back_to_full_generation_and_protect_pixels(service, monkeypatch, zoom):
    mock = service.models["mock"][0]
    original_edit, original_review = mock.edit, mock.review
    requests = []

    def edit(request, journal, save):
        requests.append(request)
        if len(requests) <= (2 if zoom else 1):
            save(request.target_path, load_rgb(request.image))
        elif zoom:
            zoomed = load_rgb(request.image).copy()
            height, width = zoomed.shape[:2]
            assert min(height, width) >= 512 and "局部图中央" in request.prompt
            zoomed[height//2-30:height//2+30, width//2-30:width//2+30] = LEAF
            save(request.target_path, zoomed)
        else:
            def add_collateral(path, image):
                image[0:20, 0:20] = 0
                save(path, image)
            original_edit(request, journal, add_collateral)

    def review(before, after, instruction, tasks, previous, key, journal):
        outcome = original_review(before, after, instruction, tasks, previous, key, journal)
        missing = {"critic:0-t1-0", "critic:0-t1-1"} if zoom else {"critic:0-t1-0"}
        return outcome.model_copy(update={"error_type": Error.TARGET_NOT_FOUND}) if key in missing else outcome

    monkeypatch.setattr(mock, "edit", edit)
    monkeypatch.setattr(mock, "review", review)
    owner, job = create(service, "在窗边添加一盆绿植", retries=2 if zoom else 1)
    service.run(job)
    view = service.job_view(job, owner)
    assert view["status"] == "succeeded", view["note"]
    assert len(requests) == (3 if zoom else 2) and requests[0].mask and requests[1].mask is None
    original, *rejected, accepted = service.versions.list(job)
    assert all(version.status == "rejected" for version in rejected) and accepted.status == "accepted"
    assert np.array_equal(load_rgb(service.images.path(original.image_path))[0:20, 0:20],
                          load_rgb(service.images.path(accepted.image_path))[0:20, 0:20])
    assert any(event["message"] == "改用全图指令生成，仅合成允许编辑的区域"
               for event in service.db.events(job))


@pytest.mark.parametrize("region_is_hint", [False, True])
def test_partial_recolor_is_refined_on_candidate_and_rechecked(service, monkeypatch, region_is_hint):
    mock = service.models["mock"][0]
    original_edit, original_review = mock.edit, mock.review
    if region_is_hint:
        monkeypatch.setattr(mock, "capabilities", replace(mock.capabilities, region_is_hint=True))
        service.settings.changed_ratio_max = 0.0
    box = (185, 342, 214, 360)
    left, top, right, bottom = box
    outside_hint = np.s_[top:bottom, 100:105]

    def edit(request, journal, save):
        def imperfect(path, image):
            if request.key == "edit:0-t1-0":
                image[top:bottom, left:right] = demo_room()[top:bottom, left:right]
            elif request.key == "refine:0-t1-1":
                image[outside_hint] = 0
            save(path, image)
        original_edit(request, journal, imperfect)

    def review(before, after, instruction, tasks, previous, key, journal):
        result = original_review(before, after, instruction, tasks, previous, key, journal)
        if key == "critic:0-t1-0":
            return result.model_copy(update={"findings": [
                finding_for("t1", "refine", box, "靠背左上角有一小块仍未改为蓝色")]})
        return result

    monkeypatch.setattr(mock, "edit", edit)
    monkeypatch.setattr(mock, "review", review)
    owner, job = create(service, "把沙发改成深蓝色")
    service.run(job)
    view = service.job_view(job, owner)
    assert view["status"] == "succeeded", view["note"]
    original, rejected, refined = service.versions.list(job)
    assert rejected.status == "rejected"
    assert refined.repair_source_version_id == rejected.version_id
    assert refined.repair_reference_version_id == original.version_id
    assert refined.tool_name == "refine_region" and refined.status == "accepted"
    refined_pixels = load_rgb(service.images.path(refined.image_path))
    assert np.all(refined_pixels[top:bottom, left:right] == BLUE)
    if region_is_hint:
        assert np.all(refined_pixels[outside_hint] == 0)
        assert refined.evaluation.visual.changed_ratio > 0
    else:
        assert np.array_equal(refined_pixels[outside_hint],
                              load_rgb(service.images.path(rejected.image_path))[outside_hint])


@pytest.mark.parametrize("passes_recheck", [True, False])
def test_global_review_restores_damage_then_checks_original_instruction(service, monkeypatch, passes_recheck):
    mock = service.models["mock"][0]
    original_edit, original_review = mock.edit, mock.review
    box = (197, 114, 218, 131)
    left, top, right, bottom = box
    final_reviews, edits = [], []

    def edit(request, journal, save):
        edits.append(request.key)
        def damage(path, image):
            if request.key == "edit:0-t1-0":
                image[top:bottom, left:right] = 0
            save(path, image)
        original_edit(request, journal, damage)

    def review(before, after, instruction, tasks, previous, key, journal):
        result = original_review(before, after, instruction, tasks, previous, key, journal)
        if key.startswith("final:"):
            final_reviews.append((key, instruction, [task.task_id for task in tasks]))
            if key == "final:0" or not passes_recheck:
                return result.model_copy(update={"findings": [
                    finding_for("t1", "restore", box, "挂画一角在沙发改色时被抹去")]})
        return result

    monkeypatch.setattr(mock, "edit", edit)
    monkeypatch.setattr(mock, "review", review)
    owner, job = create(service)
    service.run(job)
    view = service.job_view(job, owner)
    assert final_reviews == [("final:0", DEMO_INSTRUCTION, ["t1", "t2", "t3"]),
                             ("final:1", DEMO_INSTRUCTION, ["t1", "t2", "t3"])]
    assert len(edits) == 4  # Three original edits and one cup refinement; restoration is local.
    original, *_, before, repaired = service.versions.list(job)
    assert repaired.tool_name == "restore_region" and repaired.repair_reference_version_id == "V0"
    assert repaired.parent_version_id == before.version_id
    parent = load_rgb(service.images.path(before.image_path))
    after = load_rgb(service.images.path(repaired.image_path))
    mask = create_mask_from_bbox(960, 640, box) > 0
    assert np.array_equal(parent[~mask], after[~mask])
    assert np.array_equal(load_rgb(service.images.path(original.image_path))[mask], after[mask])
    assert view["status"] == ("succeeded" if passes_recheck else "partial")
    assert view["result_version"]["version_id"] == (repaired if passes_recheck else before).version_id
    assert repaired.status == ("accepted" if passes_recheck else "rejected")


@pytest.mark.parametrize("whole_image_passes", [True, False])
def test_deferred_details_keep_the_removal_and_reach_bounded_whole_image_refinement(service, monkeypatch,
                                                                                   whole_image_passes):
    mock = service.models["mock"][0]
    edit_image, review_image = mock.edit, mock.review
    locate_image = mock.locate
    instruction = "删除桌上的杯子，用木纹填补，再在窗边添加一盆绿植。"
    details = ReviewFinding(task_id="t1", criterion_id="quality_1", requirement="木纹填补",
                            verdict="deferred", observation="杯子已去掉，桌纹还有接缝")
    quality_sources, whole_prompts, final_reviews, plant_source = [], [], [], []

    def locate(image, task, hint, key, journal):
        result = locate_image(image, task, hint, key, journal)
        if task.task_id == "t1":
            region = result.candidates[0]
            left, top, right, bottom = region.bbox
            return result.model_copy(update={"candidates": [region.model_copy(update={"bbox": (left, top, right+9, bottom)})]})
        return result

    def edit(request, journal, save):
        if "-quality-" in request.key:
            live = service.job_view(job, owner)
            assert live["tasks"][0]["status"] == "succeeded"
            quality_sources.append(live["result_version"]["version_id"])
            if len(quality_sources) == 2:
                image = load_rgb(request.image).copy()
                pixels = (demo_room() == CUP).all(axis=2)
                image[pixels] = CUP
                save(request.target_path, image)
                return
        if request.key.startswith("edit:0-t2-"):
            plant_source.append(service.job_view(job, owner)["result_version"]["version_id"])
            assert not np.any(np.all(load_rgb(request.image) == CUP, axis=2))
        if request.key.startswith(("refine:1-", "refine:2-")):
            assert request.mask is None
            whole_prompts.append(request.prompt)
        edit_image(request, journal, save)

    def review(before, after, stage_instruction, tasks, previous, key, journal, *, quality_issues=None):
        result = review_image(before, after, stage_instruction, tasks, previous, key, journal)
        if key.startswith("critic:0-t1-") and result.task_completed:
            return result.model_copy(update={"findings": [*result.findings, details]})
        if key.startswith("final:"):
            assert stage_instruction == instruction
            assert quality_issues == [details]
            final_reviews.append(key)
            if len(final_reviews) < 3 or not whole_image_passes:
                overall = details.model_copy(update={"task_id": None, "criterion_id": "overall_appearance",
                                                      "verdict": "failed"})
                return result.model_copy(update={"findings": [*result.findings, overall]})
            return result.model_copy(update={"semantic_score": 0.45})
        return result

    monkeypatch.setattr(mock, "edit", edit)
    monkeypatch.setattr(mock, "review", review)
    monkeypatch.setattr(mock, "locate", locate)
    owner, job = create(service, instruction, retries=0)
    service.run(job)
    view = service.job_view(job, owner)
    assert view["status"] == ("succeeded" if whole_image_passes else "partial"), view["note"]
    assert [task["status"] for task in view["tasks"]] == ["succeeded", "succeeded"]
    assert quality_sources == ["v-0-t1-0", "v-0-t1-0-quality-1", "v-0-t1-0-quality-1"]
    assert plant_source == ["v-0-t1-0-quality-3"]
    rejected = service.versions.get(job, "v-0-t1-0-quality-2")
    assert rejected.status == "rejected" and not rejected.evaluation.passed
    assert final_reviews == ["final:0", "final:1", "final:2"]
    assert len(whole_prompts) == 2 and all(instruction in item and details.observation in item for item in whole_prompts)
    assert bool(view["quality_issues"]) != whole_image_passes
    assert view["result_version"]["version_id"] == ("v-2-t1-0" if whole_image_passes else "v-0-t2-0")
