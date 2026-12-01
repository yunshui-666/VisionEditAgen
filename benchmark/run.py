import argparse
import csv
from dataclasses import dataclass, field
import json
from pathlib import Path
from statistics import mean
import time
from uuid import uuid4

import numpy as np
from pydantic import Field

from backend.config import load_settings
from backend.demo import demo_room
from backend.evaluation.critic import combine
from backend.evaluation.visual import protected_metrics
from backend.models import (DEFAULT_TASK_RETRIES, MAX_TASK_RETRIES, Box, EditTask, JobCreate, JobLimit, Mode, Model,
                            ProviderError, Version, VisualReview)
from backend.service import Service
from backend.tools.image_processing import load_rgb
from backend.tools.mask import create_mask_from_bbox, load_mask

MODES: tuple[Mode, ...] = ("baseline", "planner", "mask-control", "full-agent")


class Case(Model):
    id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,80}$")
    image: str
    instruction: str = Field(min_length=2, max_length=4000)
    expected_tasks: list[EditTask] = Field(min_length=1, max_length=12)
    editable_bboxes: list[Box] | None = None
    editable_mask: str | None = None
    human_review: dict | None = None


@dataclass
class JudgeJournal:
    deadline: float
    budget: float
    max_calls: int = 80
    count: int = 0
    estimated_cost: float = 0
    api_calls: int = 0
    data: dict = field(default_factory=dict)

    def check(self) -> float:
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise JobLimit("独立评测达到时间上限")
        return remaining

    def consume(self, purpose, cost, *, key=None):
        self.check()
        if self.count >= self.max_calls or self.estimated_cost + cost > self.budget + 1e-8:
            raise JobLimit("独立评测达到调用或预算上限")
        self.count += 1
        self.api_calls += not purpose.startswith("mock.")
        self.estimated_cost += cost
        if key:
            self.data.setdefault(key, {})

    def lookup(self, key):
        return self.data.get(key)

    def record(self, key, value):
        self.data[key] = value

    def wait(self, seconds):
        time.sleep(min(self.check(), seconds))


def annotated_mask(case: Case, root: Path, source: np.ndarray) -> np.ndarray | None:
    if case.editable_mask and case.editable_bboxes is not None:
        raise ValueError(f"{case.id} 只能使用一种保护区域标注")
    if case.editable_mask:
        mask = load_mask(root / case.editable_mask)
        if mask.shape != source.shape[:2] or not np.all((mask == 0) | (mask == 255)):
            raise ValueError(f"{case.id} 的标注必须为与图像同尺寸的黑白二值 Mask")
        return mask
    if case.editable_bboxes is None:
        return None
    h, w = source.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    for box in case.editable_bboxes:
        mask |= create_mask_from_bbox(w, h, box)
    return mask


def inspect_attempts(service: Service, job: str, case: Case, mode: Mode, versions: list[Version], score) -> dict:
    state = json.loads(service.db.job(job)["state"])
    planned = state.get("tasks", [])
    results = []
    for entry in planned:
        attempts = [version for version in versions if version.task_id == entry["task_id"]]
        if not attempts:
            continue
        task = EditTask.model_validate(entry)
        expected = case.expected_tasks if mode == "baseline" else [task]
        marks: list[bool | None] = []
        for version in attempts:
            parent = service.versions.get(job, version.parent_version_id)
            try:
                result = score(parent, version, expected, f"judge-{version.version_id}")
                marks.append(combine(result, None, service.settings).passed)
            except (ProviderError, JobLimit):
                marks.append(None)
        results.append({"task_id": task.task_id, "versions": [version.version_id for version in attempts],
                        "first_pass": marks[0], "later_passes": marks[1:]})
    first = [result["first_pass"] for result in results if result["first_pass"] is not None]
    repaired = [any(value is True for value in result["later_passes"]) for result in results
                if result["first_pass"] is False and (
                    any(value is True for value in result["later_passes"])
                    or all(value is not None for value in result["later_passes"]))]
    return {"attempts": results, "first_pass_n": len(first), "first_pass_ok": sum(first),
            "repair_n": len(repaired), "repair_ok": sum(repaired)}


def run_case(service: Service, owner: str, source: np.ndarray, case: Case, annotation: np.ndarray | None,
             provider: str, mode: Mode, retry_limit: int, judge: str, judge_budget: float,
             run_budget: float | None) -> dict:
    upload = service.save_upload(owner, source)
    job = service.create_job(owner, JobCreate(image_id=upload["image_id"], instruction=case.instruction,
                                              provider=provider, max_retries=retry_limit), mode=mode,
                             budget_cny=run_budget)
    started = time.monotonic()
    service.run(job)
    row = service.db.job(job)
    elapsed = time.monotonic() - started
    versions = service.versions.list(job)
    original, best = versions[0], service.versions.get(job, row["best_version"])
    outcome: dict = dict(case_id=case.id, mode=mode, provider=provider, status=row["status"], note=row["note"],
                         job_id=job, version_id=best.version_id, output=str(service.images.path(best.image_path)),
                         api_calls=row["api_calls"], model_calls=row["model_calls"], estimated_cost_cny=row["cost"],
                         seconds=elapsed, visual=None, complete_success=None, task_success=None, judge_error=None,
                         human_review=case.human_review, attempts=[], first_pass_n=0, first_pass_ok=0,
                         repair_n=0, repair_ok=0)
    if annotation is not None and best.version_id != "V0":
        modified = load_rgb(service.images.path(best.image_path))
        visual: VisualReview = protected_metrics(source, modified, annotation,
                                                 service.settings.changed_pixel_threshold, frame=best.frame)
        outcome["visual"] = visual.model_dump(mode="json")
    journal = JudgeJournal(time.monotonic() + service.settings.max_seconds, judge_budget)

    def score(reference, candidate, expected, key):
        return service.models[provider][0].review(
            service.images.path(reference.image_path), service.images.path(candidate.image_path),
            case.instruction, expected, [], key, journal)

    if judge == "auto":
        if best.version_id == "V0":
            outcome["complete_success"] = False
            outcome["task_success"] = {task.task_id: False for task in case.expected_tasks}
        else:
            try:
                # Independent ground-truth task list, shared across all four modes.
                # Per-task calls avoid treating omitted failed IDs as successful labels.
                complete = score(original, best, case.expected_tasks, "final-judge")
                outcome["complete_success"] = combine(complete, None, service.settings).passed
                outcome["task_success"] = {}
                for index, task in enumerate(case.expected_tasks):
                    mark = score(original, best, [task], f"judge-subtask-{index}")
                    outcome["task_success"][task.task_id] = combine(mark, None, service.settings).passed
            except (ProviderError, JobLimit) as error:
                outcome["judge_error"] = str(error)
        if outcome["judge_error"] is None:
            outcome.update(inspect_attempts(service, job, case, mode, versions, score))
    outcome.update(judge_api_calls=journal.api_calls, judge_model_calls=journal.count,
                   judge_estimated_cost_cny=round(journal.estimated_cost, 7))
    return outcome


def average(values):
    measured = [value for value in values if value is not None]
    return mean(measured) if measured else None


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def summarize(rows, modes):
    report = {}
    for mode in modes:
        group = [row for row in rows if row["mode"] == mode]
        if not group:
            continue
        tasks = [value for row in group for value in (row["task_success"] or {}).values()]
        stats = [item["visual"] for item in group if item["visual"] is not None]
        report[mode] = {
            "cases": len(group), "complete_judged": sum(row["complete_success"] is not None for row in group),
            "complete_success_rate": average([row["complete_success"] for row in group]),
            "subtask_judged": len(tasks), "subtask_success_rate": average(tasks),
            "mean_protected_ssim": average([metric["ssim"] for metric in stats]),
            "mean_protected_pixel_change_ratio": average([metric["changed_ratio"] for metric in stats]),
            "protected_ssim_measured": sum(metric["ssim"] is not None for metric in stats),
            "first_generation_judged": sum(row["first_pass_n"] for row in group),
            "first_generation_success_rate": ratio(sum(row["first_pass_ok"] for row in group),
                                                   sum(row["first_pass_n"] for row in group)),
            "auto_repair_denominator": sum(row["repair_n"] for row in group),
            "auto_repair_success_rate": ratio(sum(row["repair_ok"] for row in group),
                                              sum(row["repair_n"] for row in group)),
            "mean_api_calls": mean(row["api_calls"] for row in group),
            "mean_model_calls": mean(row["model_calls"] for row in group),
            "mean_seconds": mean(row["seconds"] for row in group),
            "mean_estimated_cost_cny": mean(row["estimated_cost_cny"] for row in group),
            "mean_judge_api_calls": mean(row["judge_api_calls"] for row in group),
            "mean_judge_estimated_cost_cny": mean(row["judge_estimated_cost_cny"] for row in group),
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="VisionEdit 四组对照评测")
    parser.add_argument("--dataset", type=Path, default=Path(__file__).with_name("example.json"))
    parser.add_argument("--output", type=Path, default=Path("benchmark/results/report.json"))
    parser.add_argument("--mode", dest="modes", action="append", choices=MODES)
    parser.add_argument("--provider", choices=["mock", "wanx", "seedream"], default="mock")
    parser.add_argument("--judge", choices=["auto", "none"], default="auto")
    parser.add_argument("--max-retries", type=int, choices=range(MAX_TASK_RETRIES + 1), default=DEFAULT_TASK_RETRIES)
    parser.add_argument("--allow-paid", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-total-cost", type=float)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit 必须至少为 1")
    if args.provider != "mock" and (not args.allow_paid or args.limit is None or
                                     not (0 < (args.max_total_cost or 0) < float("inf"))):
        parser.error("真实付费评测需要显式指定 --allow-paid、--limit 和 --max-total-cost")
    modes = tuple(dict.fromkeys(args.modes or MODES))
    source = json.loads(args.dataset.read_text(encoding="utf-8"))
    cases = [Case.model_validate(item) for item in source["cases"][:args.limit]]
    if not cases or len({case.id for case in cases}) != len(cases):
        parser.error("数据集需要至少一个样例且 ID 唯一")
    settings = load_settings()
    if args.provider == "wanx" and not settings.cloud_available:
        parser.error("真实评测需要 DEEPSEEK_API_KEY 和 DASHSCOPE_API_KEY")
    if args.provider == "seedream" and not settings.seedream_available:
        parser.error("Seedream 评测还需要 ARK_API_KEY")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    run_id = uuid4().hex[:12]
    settings.data_dir = args.output.parent / "runs" / run_id
    service = Service(settings)
    rows = []
    stopped = False
    try:
        owner = service.db.new_session()[1]
        for case in cases:
            image = demo_room() if case.image == "builtin:living-room" else service.images.normalize(
                (args.dataset.parent / case.image).read_bytes())
            annotation = annotated_mask(case, args.dataset.parent, image)
            for mode in modes:
                remaining = None
                if args.provider != "mock":
                    spent = sum(row["estimated_cost_cny"] + row["judge_estimated_cost_cny"] for row in rows)
                    remaining = max(0, args.max_total_cost - spent)
                    image_cost = settings.wanx_image_cny if args.provider == "wanx" else settings.seedream_image_cny
                    if remaining < min(image_cost, settings.deepseek_call_cny, settings.qwen_call_cny):
                        stopped = True
                        break
                work_budget = min(settings.max_budget_cny, remaining) if remaining is not None else None
                # Keep a small, shared envelope for the independent judge. Unspent graph money is
                # returned to the batch; the runner never spends outside the user-supplied estimate.
                judge_budget = 0
                if remaining is not None and args.judge == "auto":
                    judge_budget = min(remaining / 3, settings.qwen_call_cny * (len(case.expected_tasks) + 5))
                    work_budget = min(work_budget, remaining - judge_budget)
                rows.append(run_case(service, owner, image, case, annotation, args.provider, mode,
                                     args.max_retries, args.judge, judge_budget, work_budget))
            if stopped:
                break
    finally:
        service.close()
    capabilities = service.models[args.provider][1].capabilities
    payload = {
        "run_id": run_id, "provider": args.provider, "mock": args.provider == "mock",
        "judge": args.judge, "modes": modes, "budget_stopped": stopped, "native_mask_available": capabilities.mask,
        "models": None if args.provider == "mock" else {
            "image": capabilities.model, "planner": settings.deepseek_model, "vlm": settings.qwen_vl_model,
        },
        "summary": summarize(rows, modes), "runs": rows,
    }
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    output_csv = args.output.with_suffix(".csv")
    with output_csv.open("w", encoding="utf-8-sig", newline="") as csv_file:
        fields = ["mode", *next(iter(payload["summary"].values()), {"cases": 0})]
        writer = csv.DictWriter(csv_file, fieldnames=fields)
        writer.writeheader()
        for mode, metrics in payload["summary"].items():
            writer.writerow({"mode": mode, **metrics})
    print(f"完成 {len(rows)} 个实测运行 · JSON {args.output} · CSV {output_csv}")


if __name__ == "__main__":
    main()
