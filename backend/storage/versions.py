import json
from uuid import uuid4

from backend.models import Evaluation, Version
from backend.storage.database import Database, Journal, TERMINAL, dumps, now
from backend.workflow.state import State


class Versions:
    def __init__(self, database: Database):
        self.database = database

    @staticmethod
    def _load(db, job_id: str, version_id: str) -> Version:
        row = db.execute("SELECT record FROM versions WHERE job=? AND id=?", (job_id, version_id)).fetchone()
        if not row:
            raise KeyError("版本不存在")
        return Version.model_validate_json(row[0])

    @staticmethod
    def _write(db, job_id: str, version: Version) -> None:
        db.execute("INSERT INTO versions VALUES(?,?,?) ON CONFLICT(job,id) DO UPDATE SET record=excluded.record",
                   (job_id, version.version_id, version.model_dump_json()))

    def create_job(self, state: State, original: Version, deadline: float, started: float) -> None:
        with self.database.connect(write=True) as db:
            db.execute("""INSERT INTO jobs (id,owner,status,provider,config,state,best_version,started_at,deadline)
                          VALUES(?,?,'queued',?,'{}',?,?,?,?)""",
                       (state["job_id"], state["user_id"], state["provider"], dumps(state),
                        original.version_id, started, deadline))
            self._write(db, state["job_id"], original)
            self.database.event_in(db, state["job_id"], "job", "任务已排队", status="queued")

    def get(self, job_id: str, version_id: str) -> Version:
        with self.database.connect() as db:
            return self._load(db, job_id, version_id)

    def list(self, job_id: str) -> list[Version]:
        with self.database.connect() as db:
            rows = db.execute("SELECT record FROM versions WHERE job=? ORDER BY rowid", (job_id,)).fetchall()
        return [Version.model_validate_json(row[0]) for row in rows]

    def stage(self, job_id: str, version: Version) -> Version:
        with self.database.connect(write=True) as db:
            try:
                return self._load(db, job_id, version.version_id)
            except KeyError:
                self._load(db, job_id, version.parent_version_id)
                self._write(db, job_id, version)
                self.database.event_in(db, job_id, "version", "已保存候选版本", version_id=version.version_id,
                                       task_id=version.task_id)
        return version

    def assess(self, job_id: str, version_id: str, evaluation: Evaluation) -> None:
        with self.database.connect(write=True) as db:
            version = self._load(db, job_id, version_id)
            if version.status != "candidate" or version.evaluation is not None:
                return
            status = "candidate" if evaluation.passed or evaluation.review_pending else "rejected"
            self._write(db, job_id, version.model_copy(update={"status": status, "evaluation": evaluation}))
            self.database.event_in(db, job_id, "evaluation", evaluation.reason, version_id=version_id,
                                   task_id=version.task_id, passed=evaluation.passed,
                                   error_type=evaluation.error_type)

    def accept(self, job_id: str, version_id: str) -> Version:
        with self.database.connect(write=True) as db:
            row = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            Journal._remaining(row)
            version = self._load(db, job_id, version_id)
            if row["best_version"] == version_id and version.status == "accepted":
                return version
            if version.status != "candidate" or row["best_version"] != version.parent_version_id:
                raise RuntimeError("候选父版本与当前版本冲突")
            if version.evaluation is None or not version.evaluation.passed:
                raise RuntimeError("候选尚未通过评估")
            version = version.model_copy(update={"status": "accepted"})
            self._write(db, job_id, version)
            db.execute("UPDATE jobs SET best_version=? WHERE id=?", (version_id, job_id))
            self.database.event_in(db, job_id, "version", "验收通过，提交新版本",
                                   version_id=version_id, task_id=version.task_id)
            return version

    def restore(self, job_id: str, to_version: str) -> Version:
        with self.database.connect(write=True) as db:
            row = db.execute("SELECT status,best_version,state FROM jobs WHERE id=?", (job_id,)).fetchone()
            if row["status"] not in TERMINAL:
                raise ValueError("仅可回滚已结束的任务")
            target = self._load(db, job_id, to_version)
            if target.status not in ("original", "accepted", "restored", "rolled_back"):
                raise ValueError("仅可恢复原图或曾验收通过的版本")
            prior = row["best_version"]
            if prior == to_version:
                return target
            restored = target.model_copy(update={
                "version_id": f"restore-{uuid4().hex}", "parent_version_id": to_version,
                "task_id": None, "tool_name": "restore_version", "status": "restored", "created_at": now(),
            })
            self._write(db, job_id, restored)
            state = json.loads(row["state"])
            ancestors = [restored.version_id]
            completed = set()
            version = target
            while True:
                ancestors.append(version.version_id)
                if version.task_id:
                    completed.add(version.task_id)
                if version.parent_version_id is None:
                    break
                version = self._load(db, job_id, version.parent_version_id)
            tasks = [{**task, "status": "succeeded" if task["task_id"] in completed else "pending"}
                     for task in state.get("tasks", [])]
            state.update(current_version_id=restored.version_id, current_image_path=restored.image_path,
                         current_task_id=None, tasks=tasks, final_evaluation=None,
                         evaluation_result=target.evaluation.model_dump(mode="json") if target.evaluation else None,
                         candidate_version_id=None, candidate_image_path=None, overlay_path=None, mask_path=None,
                         bounding_box=None, error_type=None, correction_strategy=None, selected_tool="restore_version",
                         status="partial", version_history=list(reversed(ancestors)), quality_issues={})
            note = f"已恢复至 {to_version}，当前结果未重新全局验收"
            db.execute("UPDATE jobs SET best_version=?,state=?,status='partial',note=? WHERE id=?",
                       (restored.version_id, dumps(state), note, job_id))
            self.database.event_in(db, job_id, "version", note, tool="restore_version",
                                   version_id=restored.version_id, previous_version_id=prior, status="partial")
            return restored
