from concurrent.futures import ThreadPoolExecutor
import json
import logging
import sqlite3
from threading import Lock
import time
from uuid import uuid4

import httpx
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
import numpy as np
from pydantic import ValidationError

from backend.config import Settings
from backend.models import Box, EditTask, JobCreate, JobLimit, Mode, ProviderError, Version
from backend.providers.cloud import CloudIntelligence, Wanx27Provider, WanxProvider
from backend.providers.mock import MockProvider
from backend.providers.seedream import SeedreamProvider
from backend.storage.database import Database, TERMINAL, now
from backend.storage.images import ImageStore
from backend.storage.versions import Versions
from backend.workflow.graph import build_graph
from backend.workflow.nodes import Nodes
from backend.workflow.state import State

LOG = logging.getLogger(__name__)


class Service:
    def __init__(self, settings: Settings, client: httpx.Client | None = None):
        self.settings = settings
        self.db = Database(settings.data_dir / "metadata.sqlite")
        self.images = ImageStore(settings.data_dir, settings.max_pixels)
        self.versions = Versions(self.db)
        self._own_client = client is None
        self.client = client or httpx.Client(follow_redirects=False)
        mock = MockProvider()
        intelligence = CloudIntelligence(settings, self.client)
        self.models = {
            "mock": (mock, mock),
            "wanx": (intelligence, WanxProvider(settings, self.client)),
            "wanx27": (intelligence, Wanx27Provider(settings, self.client)),
            "seedream": (intelligence, SeedreamProvider(settings, self.client)),
        }
        self.checkpoint_db = sqlite3.connect(settings.data_dir / "checkpoints.sqlite", check_same_thread=False,
                                             timeout=20)
        self.graph = build_graph(Nodes(settings, self.db, self.images, self.versions, self.models),
                                 SqliteSaver(self.checkpoint_db))
        self.executor = ThreadPoolExecutor(max_workers=settings.max_concurrent_jobs, thread_name_prefix="visionedit")
        self._scheduled: set[str] = set()
        self._lock = Lock()

    def close(self) -> None:
        self.executor.shutdown()
        self.checkpoint_db.close()
        if self._own_client:
            self.client.close()

    def save_upload(self, owner: str, image: np.ndarray) -> dict:
        image_id = uuid4().hex
        height, width = image.shape[:2]
        path = f"{image_id}/upload.png"
        self.images.save(path, image)
        self.db.add_image(image_id, owner, path, width, height)
        return {"image_id": image_id, "width": width, "height": height,
                "url": f"/api/images/{image_id}", "asset": path}

    def create_job(self, owner: str, data: JobCreate, *, mode: Mode = "full-agent",
                   budget_cny: float | None = None) -> str:
        if data.provider in ("wanx", "wanx27") and not self.settings.cloud_available:
            raise ValueError("真实模式需要配置 DEEPSEEK_API_KEY 和 DASHSCOPE_API_KEY")
        if data.provider == "seedream" and not self.settings.seedream_available:
            raise ValueError("Seedream 需要配置 ARK_API_KEY、DEEPSEEK_API_KEY 和 DASHSCOPE_API_KEY")
        original = self.db.image(data.image_id, owner)
        if original is None:
            raise KeyError("图片不存在")
        job_id = uuid4().hex
        started = time.time()
        state: State = {
            "user_id": owner, "thread_id": job_id, "job_id": job_id,
            "user_instruction": data.instruction, "provider": data.provider, "mode": mode,
            "max_retries": data.max_retries,
            "budget_cny": self.settings.max_budget_cny if budget_cny is None else min(
                self.settings.max_budget_cny, budget_cny),
            "original_image_path": original["path"],
            "current_image_path": original["path"], "current_version_id": "V0", "version_history": ["V0"],
            "tasks": [], "final_retry_count": 0, "retry_count": 0, "status": "queued",
            "total_api_calls": 0, "model_calls": 0, "estimated_cost": 0, "logs": [],
        }
        v0 = Version(version_id="V0", image_path=original["path"],
                     frame=(0, 0, original["width"], original["height"]), status="original", created_at=now())
        self.versions.create_job(state, v0, started + self.settings.max_seconds, started)
        return job_id

    def recover(self) -> None:
        for job in self.db.pending_jobs():
            self.schedule(job)

    def schedule(self, job_id: str) -> None:
        with self._lock:
            if job_id in self._scheduled:
                return
            self._scheduled.add(job_id)
        self.executor.submit(self._run_scheduled, job_id)

    def _run_scheduled(self, job_id: str) -> None:
        try:
            self.run(job_id)
        finally:
            with self._lock:
                self._scheduled.discard(job_id)
            # If confirmation arrived just after the old worker published the pause,
            # its schedule request may have observed this worker's lease.
            if self.db.job(job_id)["status"] == "queued":
                self.schedule(job_id)

    def run(self, job_id: str) -> None:
        row = self.db.job(job_id)
        if row["status"] in (*TERMINAL, "awaiting_confirmation"):
            return
        self.db.begin(job_id)
        config = {"configurable": {"thread_id": job_id}, "recursion_limit": 1200}
        try:
            snapshot = self.graph.get_state(config)
            saved_interrupts = [item for task in snapshot.tasks for item in task.interrupts]
            resume = json.loads(row["config"])
            if not snapshot.values:
                result = self.graph.invoke(json.loads(row["state"]), config, durability="sync")
            elif saved_interrupts and resume.get("resume_bbox") and resume.get("token") == saved_interrupts[0].value["token"]:
                result = self.graph.invoke(Command(resume=resume), config, durability="sync")
            elif saved_interrupts:
                self.db.pause(job_id)
                return
            elif snapshot.next:
                result = self.graph.invoke(None, config, durability="sync")
            else:
                result = snapshot.values
            if result.get("__interrupt__"):
                self.db.pause(job_id)
                return
            final = result.get("final_evaluation") or {}
            self.db.progress(job_id, result)
            self.db.finish(job_id, result.get("status", "failed"), final.get("reason", "执行结束"))
        except (JobLimit, ProviderError, ValidationError) as error:
            message = "结构化参数未通过验证" if isinstance(error, ValidationError) else str(error)
            self._finish_error(job_id, message)
        except Exception:
            LOG.exception("Job %s terminated unexpectedly", job_id)
            self._finish_error(job_id, "执行遇到内部错误，详情见服务端日志")

    def _finish_error(self, job_id: str, message: str) -> None:
        row = self.db.job(job_id)
        best = "partial" if row["best_version"] != "V0" else "failed"
        self.db.finish(job_id, best, message)

    def confirm(self, job_id: str, task_id: str, box: Box) -> None:
        config = {"configurable": {"thread_id": job_id}}
        snapshot = self.graph.get_state(config)
        items = [item.value for task in snapshot.tasks for item in task.interrupts]
        if not items or items[0]["task_id"] != task_id:
            raise ValueError("该任务目前未等待指定子任务的确认")
        x, y, right, bottom = items[0]["frame"]
        a, b, c, d = box
        if not (x <= a < c <= right and y <= b < d <= bottom and c-a >= 2 and d-b >= 2):
            raise ValueError("确认框必须在当前图像范围内且每边至少 2 像素")
        self.db.request_resume(job_id, task_id, box, items[0]["token"])
        self.schedule(job_id)

    def version_view(self, job_id: str, version: Version) -> dict:
        base = f"/api/jobs/{job_id}/versions/{version.version_id}/assets"
        view = version.model_dump(mode="json", exclude={"image_path", "mask_path", "overlay_path",
                                                        "cumulative_mask_path", "validation_mask_path"})
        return {**view, "image_url": f"{base}/image", "mask_url": f"{base}/mask" if version.mask_path else None,
                "overlay_url": f"{base}/overlay" if version.overlay_path else None}

    def job_view(self, job_id: str, owner: str) -> dict:
        row = self.db.job(job_id, owner)
        state = json.loads(row["state"])
        view = {key: state.get(key) for key in ("node", "tasks", "scene_description",
                "current_task_id", "bounding_box", "grounding_candidates", "grounding_reason", "selected_tool",
                "evaluation_result", "final_evaluation", "error_type", "correction_strategy", "version_history",
                "retry_count", "max_retries", "scope", "user_instruction")}
        current = self.versions.get(job_id, row["best_version"])
        current_version = self.version_view(job_id, current)
        result_version = current_version if current.image_path != state["original_image_path"] else None
        view.update(job_id=job_id, status=row["status"], note=row["note"], provider=row["provider"],
                    total_api_calls=row["api_calls"], model_calls=row["model_calls"], estimated_cost=row["cost"],
                    current_version=current_version, result_version=result_version,
                    quality_issues=state.get("quality_issues", {}))
        candidate = state.get("candidate_version_id")
        if candidate:
            view["candidate_version"] = self.version_view(job_id, self.versions.get(job_id, candidate))
        if state.get("overlay_path"):
            leaf = state["overlay_path"].rsplit("/", 1)[-1]
            view["live_overlay_url"] = f"/api/jobs/{job_id}/live-overlay/{leaf}"
        return view
