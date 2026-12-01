from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Protocol

import numpy as np

from backend.models import Box, EditTask, Grounding, Plan, ReviewFinding, Scene, SemanticReview


@dataclass(frozen=True)
class Capabilities:
    name: str
    model: str
    mask: bool
    full_image: bool
    simulated: bool = False
    region_description: str = "服务支持原生 Mask 局部重绘"
    region_is_hint: bool = False


class CallJournal(Protocol):
    def check(self) -> float: ...
    def consume(self, purpose: str, cost: float, *, key: Optional[str] = None) -> None: ...
    def lookup(self, key: str) -> Optional[dict]: ...
    def record(self, key: str, value: dict) -> None: ...
    def wait(self, seconds: float) -> None: ...


@dataclass(frozen=True)
class EditRequest:
    job_id: str
    key: str
    task: EditTask
    prompt: str
    image: Path
    mask: Optional[Path]
    target_path: Path
    seed: int


class ImageEditProvider(Protocol):
    capabilities: Capabilities

    def edit(self, request: EditRequest, journal: CallJournal,
             save: Callable[[Path, np.ndarray], None]) -> None: ...


class Intelligence(Protocol):
    def perceive(self, image: Path, instruction: str, key: str, journal: CallJournal) -> Scene: ...
    def plan(self, scene: Scene, instruction: str, key: str, journal: CallJournal) -> Plan: ...
    def locate(self, image: Path, task: EditTask, hint: str, key: str, journal: CallJournal) -> Grounding: ...
    def review(self, before: Path, after: Path, instruction: str, tasks: list[EditTask],
               previous: list[EditTask], key: str, journal: CallJournal, *,
               focus_box: Box | None = None, quality_issues: list[ReviewFinding] | None = None) -> SemanticReview: ...
