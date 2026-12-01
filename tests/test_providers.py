import base64
import io
import json

import httpx
import numpy as np
import pytest
from PIL import Image

from backend.config import Settings
from backend.demo import DEMO_INSTRUCTION, demo_room
from backend.models import EditTask, Operation, ProviderError, Scene, SemanticReview
from backend.providers.base import EditRequest
from backend.providers.cloud import CloudIntelligence, Wanx27Provider, WanxProvider
from backend.providers.mock import MockProvider
from backend.providers.seedream import SeedreamProvider
from backend.tools.registry import select_tool


class Journal:
    def __init__(self):
        self.entries = {}
        self.calls = []

    def consume(self, purpose, cost, *, key=None):
        self.calls.append(purpose)
        if key:
            self.entries.setdefault(key, {})

    def record(self, key, value):
        self.entries[key] = value

    def lookup(self, key):
        return self.entries.get(key)

    def check(self):
        return 10

    def wait(self, seconds):
        pass


def write_rgb(path, array):
    Image.fromarray(array).save(path)


def test_mock_perception_plan_grounding(tmp_path):
    image = tmp_path / "demo.png"
    write_rgb(image, demo_room())
    mock = MockProvider()
    journal = Journal()
    scene = mock.perceive(image, DEMO_INSTRUCTION, "perception", journal)
    assert len(scene.objects) == 3
    tasks = mock.plan(scene, DEMO_INSTRUCTION, "plan", journal).tasks
    assert [task.operation for task in tasks] == [Operation.RECOLOR, Operation.REMOVE, Operation.ADD]
    found = mock.locate(image, tasks[2], "", "locate", journal)
    assert found.candidates[0].bbox[1] > 300


@pytest.mark.parametrize("host", [
    "dashscope-result-bj.oss-cn-beijing.aliyuncs.com",
    "dashscope-5859.oss-cn-wulanchabu-acdr-1.aliyuncs.com",
])
def test_wanx_native_mask_and_resume_without_resubmit(tmp_path, host):
    source, mask, target = (tmp_path / name for name in ("source.png", "mask.png", "target.png"))
    image = np.zeros((512, 512, 3), np.uint8)
    write_rgb(source, image)
    write_rgb(mask, np.pad(np.full((50, 50), 255, np.uint8), ((0, 462), (0, 462))))
    task = EditTask(task_id="t1", target="object", operation="remove", instruction="remove", acceptance_criteria=["gone"])
    request = EditRequest("job", "edit", task, "remove", source, mask, target, 7)
    seen = []

    def handler(http):
        seen.append(http.method)
        if http.method == "POST":
            assert http.url.path == WanxProvider._submit_path
            assert http.headers["X-DashScope-Async"] == "enable"
            data = json.loads(http.content)
            assert data["input"]["function"] == "description_edit_with_mask"
            mask_data = base64.b64decode(data["input"]["mask_image_url"].split(",")[1])
            with Image.open(io.BytesIO(mask_data)) as encoded:
                assert encoded.mode == "RGB" and encoded.getpixel((0, 0)) == (255, 255, 255)
            return httpx.Response(200, json={"output": {"task_id": "cloud-1", "task_status": "PENDING"}})
        if http.url.path == "/api/v1/tasks/cloud-1":
            return httpx.Response(200, json={"output": {"task_id": "cloud-1", "task_status": "SUCCEEDED",
                                  "results": [{"url": f"https://{host}/x.png"}]}})
        assert http.url.host == host
        assert "authorization" not in http.headers
        return httpx.Response(200, content=source.read_bytes())

    journal = Journal()
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        provider = WanxProvider(Settings(), client)
        provider.edit(request, journal, write_rgb)
        assert target.exists()
        target.unlink()
        provider.edit(request, journal, write_rgb)
        assert seen.count("POST") == 1
        journal.entries["edit"] = {"status": "started"}
        target.unlink()
        with pytest.raises(ProviderError, match="未知"):
            provider.edit(request, journal, write_rgb)
        assert seen.count("POST") == 1


@pytest.mark.parametrize("url", [
    "http://dashscope-5859.oss-cn-wulanchabu-acdr-1.aliyuncs.com/x.png",
    "https://dashscope-5859.oss-cn-wulanchabu-acdr-1.aliyuncs.com.example.org/x.png",
    "https://other.oss-cn-beijing.aliyuncs.com/x.png",
    "https://user@dashscope-result-bj.oss-cn-beijing.aliyuncs.com/x.png",
    "https://dashscope-result-bj.oss-cn-beijing.aliyuncs.com:8080/x.png",
    "https://dashscope-result-bj.oss-cn-beijing.aliyuncs.com:99999/x.png",
])
def test_wanx_rejects_untrusted_download_urls(url):
    def handler(http):
        pytest.fail(f"unexpected download request for {http.url.host}")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        provider = WanxProvider(Settings(), client)
        with pytest.raises(ProviderError, match="HTTPS"):
            provider._download(url, Journal())


def test_wanx_reduces_polling_frequency_during_a_long_queue():
    statuses = iter(["PENDING", "RUNNING", "RUNNING", "RUNNING", "RUNNING", "RUNNING", "SUCCEEDED"])
    result_url = "https://dashscope-result-bj.oss-cn-beijing.aliyuncs.com/x.png"
    waits = []

    class PollJournal(Journal):
        def check(self):
            return 120

        def wait(self, seconds):
            waits.append(seconds)

    def handler(request):
        assert request.method == "GET"
        return httpx.Response(200, json={"output": {"task_id": "existing-1", "task_status": next(statuses),
                                                   "results": [{"url": result_url}]}})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        provider = WanxProvider(Settings(poll_interval=2, poll_timeout=120), client)
        assert provider._poll("existing-1", "edit", PollJournal()) == result_url
    assert waits == pytest.approx([2, 3, 4.5, 6.75, 10.125, 12])


def test_wanx27_uses_bbox_as_a_hint_and_keeps_outlying_effects(tmp_path):
    source, mask, target = (tmp_path / name for name in ("source.png", "mask.png", "target.png"))
    write_rgb(source, np.full((256, 384, 3), 10, dtype=np.uint8))
    region = np.zeros((256, 384), dtype=np.uint8)
    region[23:87, 42:120] = 255
    write_rgb(mask, region)
    generated = tmp_path / "generated.png"
    output = np.full((512, 768, 3), 210, dtype=np.uint8)
    output[85:110, 180:290] = 55  # The generated effect crosses the right edge of the hint.
    write_rgb(generated, output)
    task = EditTask(task_id="apple", target="苹果", operation="add", instruction="放一个苹果",
                    acceptance_criteria=["有一个苹果"])
    edit = EditRequest("job", "edit", task, task.instruction, source, mask, target, 8)
    url = "https://dashscope-f4de.oss-accelerate.aliyuncs.com/wan27.png"

    def handler(request):
        if request.method == "POST":
            assert request.url.path == "/api/v1/services/aigc/image-generation/generation"
            assert request.headers["X-DashScope-Async"] == "enable"
            body = json.loads(request.content)
            assert body["model"] == "wan2.7-image-pro"
            assert body["parameters"] == {"size": "2K", "n": 1, "watermark": False, "seed": 8,
                                          "bbox_list": [[[42, 23, 120, 87]]]}
            content = body["input"]["messages"][0]["content"]
            assert content[0]["image"].startswith("data:image/png;base64,")
            assert content[1]["text"].startswith(task.instruction)
            assert "定位本次编辑的作用点" in content[1]["text"] and "可自然延展" in content[1]["text"]
            return httpx.Response(200, json={"output": {"task_id": "wan27", "task_status": "PENDING"}})
        if request.url.path == "/api/v1/tasks/wan27":
            return httpx.Response(200, json={"output": {"task_id": "wan27", "task_status": "SUCCEEDED",
                                 "choices": [{"message": {"content": [{"image": url, "type": "image"}]}}]}})
        assert str(request.url) == url and "authorization" not in request.headers
        return httpx.Response(200, content=generated.read_bytes())

    journal = Journal()
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        provider = Wanx27Provider(Settings(), client)
        provider.edit(edit, journal, write_rgb)
        provider.edit(edit, journal, write_rgb)
    assert journal.calls == ["wanx.submit", "wanx.poll", "wanx.download"]
    with Image.open(target) as result:
        pixels = np.array(result)
        assert result.size == (384, 256)
    expected = np.asarray(Image.fromarray(output).resize((384, 256), Image.Resampling.LANCZOS))
    assert np.array_equal(pixels, expected)
    assert region[48, 130] == 0 and np.all(pixels[48, 130] == 55)


def test_qwen_multimodal_chat_and_cached_response(tmp_path):
    source = tmp_path / "source.png"
    write_rgb(source, demo_room())
    scene = Scene(scene_type="客厅", objects=[], relationships=[], style="", lighting="", protected_content=[])

    def handler(request):
        assert request.url.path == "/compatible-mode/v1/chat/completions"
        data = json.loads(request.content)
        assert data["model"] == "qwen3-vl-plus"
        assert data["messages"][1]["content"][0]["image_url"]["url"].startswith("data:image/png;base64,")
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": scene.model_dump_json()}}]})

    journal = Journal()
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        service = CloudIntelligence(Settings(), client)
        assert service.perceive(source, "请求", "per", journal) == scene
        assert service.perceive(source, "请求", "per", journal) == scene
        assert journal.calls == ["qwen.perception"]


@pytest.mark.parametrize("recovers", [True, False])
def test_qwen_review_retries_the_same_images_once(tmp_path, recovers):
    source = tmp_path / "source.png"
    write_rgb(source, demo_room())
    answer = SemanticReview(task_completed=True, target_preserved=True, constraint_satisfied=True,
                            semantic_score=1, reason="整图通过", correction_suggestion="")
    bodies = []

    def handler(request):
        bodies.append(request.content)
        if len(bodies) == 1 or not recovers:
            raise httpx.ReadTimeout("simulated read timeout", request=request)
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": answer.model_dump_json()}}]})

    journal = Journal()
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        service = CloudIntelligence(Settings(), client)
        for _ in range(2):
            if recovers:
                assert service.review(source, source, "检查", [], [], "critic:t1", journal) == answer
            else:
                with pytest.raises(ProviderError, match="待复查") as error:
                    service.review(source, source, "检查", [], [], "critic:t1", journal)
                assert error.value.retryable
    assert journal.calls == ["qwen.critic", "qwen.critic"]
    assert len(bodies) == 2 and bodies[0] == bodies[1]


def test_seedream_full_image_contract_and_resize(tmp_path):
    source, target = tmp_path / "source.png", tmp_path / "target.png"
    write_rgb(source, demo_room())
    task = EditTask(task_id="test", target="沙发", operation="recolor",
                    instruction="将沙发改成深蓝色", acceptance_criteria=["深蓝色"])
    seen = []

    def handler(http):
        assert http.url.host == "ark.cn-beijing.volces.com"
        assert http.url.path == "/api/v3/images/generations"
        body = json.loads(http.content)
        seen.append(body)
        assert not any("mask" in key for key in body)
        assert body["image"].startswith("data:image/png;base64,")
        assert body["model"] == "doubao-seedream-5-5-261028"
        assert body["response_format"] == "b64_json"
        w, h = (int(value) for value in body["size"].split("x"))
        assert 921600 <= w*h <= 8294400
        with io.BytesIO() as blob:
            Image.new("RGB", (w, h), "navy").save(blob, format="PNG")
            encoded = base64.b64encode(blob.getvalue()).decode()
        return httpx.Response(200, json={"data": [{"b64_json": encoded, "size": body["size"]}]})

    journal = Journal()
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        provider = SeedreamProvider(Settings(), client)
        tool, scope, reason = select_tool(task, True, provider.capabilities)
        assert tool.name == "modify_object" and scope == "full" and "缺少原生 Mask" in reason
        request = EditRequest("job", "submit", task, task.instruction, source, None, target, 7)
        provider.edit(request, journal, write_rgb)
        provider.edit(request, journal, write_rgb)
        assert len(seen) == 1 and journal.calls == ["seedream.generate"]
        with Image.open(target) as edited:
            assert edited.size == (960, 640)
        target.unlink()
        with pytest.raises(ProviderError, match="未重发"):
            provider.edit(request, journal, write_rgb)


def test_deepseek_json_planner_and_dependency_order():
    scene = Scene(scene_type="客厅", objects=[], relationships=[], style="", lighting="", protected_content=[])
    common = {"target": "沙发", "operation": "recolor", "instruction": "改色", "acceptance_criteria": ["变蓝"]}

    def handler(request):
        assert request.url == httpx.URL("https://api.deepseek.com/chat/completions")
        data = json.loads(request.content)
        assert data["model"] == "deepseek-flash"
        assert data["response_format"] == {"type": "json_object"}
        assert data["thinking"] == {"type": "disabled"}
        assert "instruction 尽量沿用用户原话" in data["messages"][1]["content"]
        assert "generation_instruction 单独写给图像编辑模型" in data["messages"][1]["content"]
        assert "明显的局部补纹和接缝可先作为精修项" in data["messages"][1]["content"]
        content = {"tasks": [{**common, "task_id": "t2", "dependencies": ["t1"]},
                             {**common, "task_id": "t1"}]}
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop",
                              "message": {"content": json.dumps(content)}}]})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        plan = CloudIntelligence(Settings(), client).plan(scene, "改色", "plan", Journal())
        assert [item.task_id for item in plan.tasks] == ["t1", "t2"]


def test_global_critic_does_not_pass_when_the_model_omits_a_protection_criterion(tmp_path):
    from backend.evaluation.critic import combine

    source = tmp_path / "source.png"
    write_rgb(source, demo_room())
    task = EditTask(task_id="sofa", target="沙发", operation="recolor", instruction="沙发改为蓝色",
                    acceptance_criteria=["布面已经变蓝"], constraints=["保留原来的靠背形状"])

    def handler(request):
        user_parts = json.loads(request.content)["messages"][1]["content"]
        assert sum(part["type"] == "image_url" for part in user_parts) == 2
        assert "完整的原始用户指令" in user_parts[-1]["text"]
        assert '"criterion_id": "c2", "requirement": "保留原来的靠背形状"' in user_parts[-1]["text"]
        assert '"task_id": null, "criterion_id": "overall_appearance"' in user_parts[-1]["text"]
        result = {"task_completed": True, "target_preserved": True, "constraint_satisfied": True,
                  "semantic_score": 1, "reason": "已改成蓝色", "correction_suggestion": "",
                  "findings": [{"task_id": "sofa", "criterion_id": "c1", "requirement": "布面已经变蓝",
                                "verdict": "passed", "observation": "沙发布面变成蓝色"}]}
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop",
                              "message": {"content": json.dumps(result)}}]})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        settings = Settings()
        review = CloudIntelligence(settings, client).review(
            source, source, "只把沙发改成蓝色，保留原来的靠背形状", [task], [], "final:0", Journal())
        assert any(item.criterion_id == "c2" and item.verdict == "uncertain" for item in review.findings)
        assert any(item.criterion_id == "overall_appearance" and item.verdict == "uncertain" for item in review.findings)
        assert not combine(review, None, settings).passed


@pytest.mark.parametrize("goal_verdict", ["passed", "deferred", "failed"])
def test_focused_critic_uses_the_same_region_and_requires_the_edit_goal(tmp_path, goal_verdict):
    from backend.evaluation.critic import combine

    before, after = tmp_path / "before.png", tmp_path / "after.png"
    reference = np.full((160, 200, 3), 220, dtype=np.uint8)
    candidate = reference.copy()
    reference[60:100, 80:120] = (210, 5, 5)
    candidate[60:100, 80:120] = (90, 65, 30)
    write_rgb(before, reference)
    write_rgb(after, candidate)
    task = EditTask(task_id="plate", target="红色大盘", operation="remove", instruction="移除红色大盘，用木纹填补",
                    acceptance_criteria=["盘子消失", "填充位置必须有可见木纹"],
                    refinement_criteria=["木纹颗粒感和过渡自然"])

    def handler(request):
        evidence, prompt = json.loads(request.content)["messages"][1]["content"]
        assert "左列 A 是参考，右列 B 是候选" in prompt["text"]
        assert "instruction 只描述当前阶段" in prompt["text"]
        assert '"criterion_id": "edit_goal"' in prompt["text"]
        assert "填充位置必须有可见木纹" not in prompt["text"]
        encoded = evidence["image_url"]["url"].split(",", 1)[1]
        with Image.open(io.BytesIO(base64.b64decode(encoded))) as sheet:
            assert sheet.getpixel((320, 907)) == (210, 5, 5)
            assert sheet.getpixel((960, 907)) == (90, 65, 30)
        result = {"task_completed": False, "target_preserved": True, "constraint_satisfied": False,
                  "semantic_score": 0.55, "error_type": "SEMANTIC_MISMATCH", "failed_task_ids": ["plate"],
                  "reason": "木纹过渡有接缝", "correction_suggestion": "修补接缝",
                  "findings": [{"task_id": "plate", "criterion_id": "c1", "requirement": "盘子消失",
                                "verdict": "passed", "observation": "B 原位置只有连续木纹"},
                               {"task_id": "plate", "criterion_id": "quality_1", "requirement": "木纹颗粒感和过渡自然",
                                "verdict": "failed", "observation": "填充区仍有接缝"},
                               {"task_id": "plate", "criterion_id": "edit_goal", "requirement": "移除红色大盘",
                                "verdict": goal_verdict, "observation": "只对当前要求给出判断"}]}
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop",
                              "message": {"content": json.dumps(result)}}]})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        journal = Journal()
        settings = Settings()
        review = CloudIntelligence(settings, client).review(
            before, after, task.instruction, [task], [], "critic:plate:focus", journal, focus_box=(85, 65, 115, 95))
        assert journal.calls == ["qwen.critic_recheck"]
        assert any(item.criterion_id == "quality_1" and item.verdict == "deferred" for item in review.findings)
        assert combine(review, None, settings, stage=True).passed == (goal_verdict == "passed")
        assert not combine(review, None, settings).passed
