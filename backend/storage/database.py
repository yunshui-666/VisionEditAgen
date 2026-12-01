from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import secrets
import sqlite3
import time
from typing import Iterator

from backend.config import Settings
from backend.models import JobLimit
from backend.workflow.state import State

ACTIVE = ("queued", "running", "awaiting_confirmation")
TERMINAL = ("succeeded", "partial", "failed", "canceled")
SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    token_hash TEXT PRIMARY KEY, user_id TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS images (
    id TEXT PRIMARY KEY, owner TEXT NOT NULL, path TEXT NOT NULL, width INTEGER, height INTEGER
);
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY, owner TEXT NOT NULL, status TEXT NOT NULL, provider TEXT NOT NULL,
    config TEXT NOT NULL, state TEXT NOT NULL, best_version TEXT NOT NULL,
    started_at REAL NOT NULL, deadline REAL NOT NULL, remaining REAL,
    canceled INTEGER NOT NULL DEFAULT 0, model_calls INTEGER NOT NULL DEFAULT 0,
    api_calls INTEGER NOT NULL DEFAULT 0, cost REAL NOT NULL DEFAULT 0, note TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS jobs_status ON jobs(status, started_at);
CREATE TABLE IF NOT EXISTS versions (
    job TEXT NOT NULL REFERENCES jobs(id), id TEXT NOT NULL, record TEXT NOT NULL,
    PRIMARY KEY (job, id)
);
CREATE TABLE IF NOT EXISTS events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT, job TEXT NOT NULL REFERENCES jobs(id),
    payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS events_job ON events(job, seq);
CREATE TABLE IF NOT EXISTS calls (
    job TEXT NOT NULL REFERENCES jobs(id), key TEXT NOT NULL, payload TEXT NOT NULL,
    PRIMARY KEY (job, key)
);
"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def dumps(data) -> str:
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


class Database:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)

    @contextmanager
    def connect(self, write: bool = False) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, isolation_level=None, timeout=12)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            if write:
                db.execute("BEGIN IMMEDIATE")
            yield db
            if write:
                db.commit()
        except BaseException:
            if write:
                db.rollback()
            raise
        finally:
            db.close()

    @staticmethod
    def _hash(token: str) -> str:
        return hashlib.sha256(token.encode()).hexdigest()

    def session(self, token: str | None) -> str | None:
        if not token or len(token) > 128:
            return None
        with self.connect() as db:
            row = db.execute("SELECT user_id FROM sessions WHERE token_hash=?", (self._hash(token),)).fetchone()
        return row[0] if row else None

    def new_session(self) -> tuple[str, str]:
        token, user = secrets.token_urlsafe(32), secrets.token_hex(16)
        with self.connect(write=True) as db:
            db.execute("INSERT INTO sessions VALUES (?, ?)", (self._hash(token), user))
        return token, user

    def add_image(self, image_id: str, owner: str, path: str, width: int, height: int) -> None:
        with self.connect(write=True) as db:
            db.execute("INSERT INTO images VALUES (?, ?, ?, ?, ?)", (image_id, owner, path, width, height))

    def image(self, image_id: str, owner: str) -> sqlite3.Row | None:
        with self.connect() as db:
            return db.execute("SELECT * FROM images WHERE id=? AND owner=?", (image_id, owner)).fetchone()

    def job(self, job_id: str, owner: str | None = None) -> sqlite3.Row:
        with self.connect() as db:
            if owner is None:
                row = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            else:
                row = db.execute("SELECT * FROM jobs WHERE id=? AND owner=?", (job_id, owner)).fetchone()
        if row is None:
            raise KeyError("任务不存在")
        return row

    def pending_jobs(self) -> list[str]:
        with self.connect() as db:
            return [row[0] for row in db.execute(
                "SELECT id FROM jobs WHERE status IN ('queued','running') ORDER BY started_at"
            )]

    @staticmethod
    def event_in(db: sqlite3.Connection, job_id: str, kind: str, message: str, **details) -> None:
        payload = {"kind": kind, "message": message, "at": now(), **details}
        db.execute("INSERT INTO events(job,payload) VALUES(?,?)", (job_id, dumps(payload)))

    def event(self, job_id: str, kind: str, message: str, **details) -> None:
        with self.connect(write=True) as db:
            self.event_in(db, job_id, kind, message, **details)

    def events(self, job_id: str, after: int = 0, limit: int = 250) -> list[dict]:
        with self.connect() as db:
            rows = db.execute("SELECT seq,payload FROM events WHERE job=? AND seq>? ORDER BY seq LIMIT ?",
                              (job_id, after, limit)).fetchall()
        return [{"id": row["seq"], **json.loads(row["payload"])} for row in rows]

    def progress(self, job_id: str, state: State) -> None:
        with self.connect(write=True) as db:
            row = db.execute("SELECT canceled,state FROM jobs WHERE id=?", (job_id,)).fetchone()
            if row["canceled"]:
                return
            prior = json.loads(row["state"])
            if prior.get("node") != state.get("node") or prior.get("status") != state.get("status"):
                self.event_in(db, job_id, "state", "执行状态已更新", node=state.get("node", ""),
                              status=state.get("status", ""))
            db.execute("UPDATE jobs SET state=? WHERE id=?", (dumps(state), job_id))

    def begin(self, job_id: str) -> None:
        with self.connect(write=True) as db:
            db.execute("UPDATE jobs SET status='running' WHERE id=? AND status='queued' AND canceled=0",
                       (job_id,))

    def pause(self, job_id: str) -> None:
        with self.connect(write=True) as db:
            row = db.execute("SELECT canceled,status,deadline FROM jobs WHERE id=?", (job_id,)).fetchone()
            if not row["canceled"] and row["status"] == "running":
                db.execute("UPDATE jobs SET status='awaiting_confirmation',remaining=? WHERE id=?",
                           (max(0, row["deadline"] - time.time()), job_id))
                self.event_in(db, job_id, "confirmation", "已保存检查点，等待用户框选目标")

    def request_resume(self, job_id: str, task_id: str, box: tuple[int, int, int, int], token: str) -> None:
        with self.connect(write=True) as db:
            row = db.execute("SELECT status,state,remaining FROM jobs WHERE id=?", (job_id,)).fetchone()
            state = json.loads(row["state"])
            if row["status"] != "awaiting_confirmation" or state.get("current_task_id") != task_id:
                raise ValueError("该任务目前不在此子任务的确认阶段")
            db.execute("UPDATE jobs SET status='queued',config=?,deadline=?,remaining=NULL WHERE id=?",
                       (dumps({"resume_bbox": box, "task_id": task_id, "token": token}),
                        time.time() + row["remaining"], job_id))
            self.event_in(db, job_id, "confirmation", "收到用户确认的区域", task_id=task_id, bbox=box)

    def cancel(self, job_id: str) -> None:
        with self.connect(write=True) as db:
            row = db.execute("SELECT status FROM jobs WHERE id=?", (job_id,)).fetchone()
            if row["status"] not in ACTIVE:
                raise ValueError("任务已结束")
            db.execute("UPDATE jobs SET status='canceled',canceled=1,note=? WHERE id=?",
                       ("已取消，保留当前已验收版本", job_id))
            self.event_in(db, job_id, "job", "任务已取消", status="canceled")

    def finish(self, job_id: str, status: str, note: str = "") -> None:
        with self.connect(write=True) as db:
            row = db.execute("SELECT status,canceled FROM jobs WHERE id=?", (job_id,)).fetchone()
            if row["canceled"] or row["status"] in TERMINAL:
                return
            db.execute("UPDATE jobs SET status=?,note=? WHERE id=?", (status, note, job_id))
            self.event_in(db, job_id, "job", note or "执行结束", status=status)


class Journal:
    def __init__(self, database: Database, job_id: str, settings: Settings):
        self.database, self.job_id, self.settings = database, job_id, settings

    @staticmethod
    def _remaining(row: sqlite3.Row) -> float:
        if row["canceled"]:
            raise JobLimit("任务已取消")
        remaining = row["deadline"] - time.time()
        if remaining <= 0:
            raise JobLimit("达到任务时间上限")
        return remaining

    def check(self) -> float:
        return self._remaining(self.database.job(self.job_id))

    def consume(self, purpose: str, cost: float, *, key: str | None = None) -> None:
        with self.database.connect(write=True) as db:
            row = db.execute("SELECT * FROM jobs WHERE id=?", (self.job_id,)).fetchone()
            self._remaining(row)
            simulated = purpose.startswith("mock.")
            if key is not None:
                prior = db.execute("SELECT 1 FROM calls WHERE job=? AND key=?", (self.job_id, key)).fetchone()
                if prior:
                    if simulated:
                        return
                    raise RuntimeError("尝试重复提交已登记的云端调用")
            if row["model_calls"] >= self.settings.max_api_calls:
                raise JobLimit("达到模型服务调用次数上限")
            new_cost = round(row["cost"] + cost, 7)
            budget = json.loads(row["state"]).get("budget_cny", self.settings.max_budget_cny)
            if new_cost > min(budget, self.settings.max_budget_cny) + 1e-8:
                raise JobLimit("达到配置的预计费用上限")
            if key is not None:
                db.execute("INSERT INTO calls VALUES(?,?,?)", (self.job_id, key, '{"stage":"started"}'))
            db.execute("UPDATE jobs SET model_calls=model_calls+1,api_calls=api_calls+?,cost=? WHERE id=?",
                       (0 if simulated else 1, new_cost, self.job_id))
            self.database.event_in(db, self.job_id, "tool_call", purpose, simulated=simulated,
                                   total_api_calls=row["api_calls"] + (not simulated),
                                   model_calls=row["model_calls"] + 1, estimated_cost=new_cost)

    def lookup(self, key: str) -> dict | None:
        with self.database.connect() as db:
            row = db.execute("SELECT payload FROM calls WHERE job=? AND key=?", (self.job_id, key)).fetchone()
        return json.loads(row[0]) if row else None

    def record(self, key: str, value: dict) -> None:
        with self.database.connect(write=True) as db:
            result = db.execute("UPDATE calls SET payload=? WHERE job=? AND key=?",
                                (dumps(value), self.job_id, key))
            if result.rowcount != 1:
                raise RuntimeError("无法定位已登记的云端调用")

    def wait(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while (left := end - time.monotonic()) > 0:
            time.sleep(min(left, 0.25, self.check()))
