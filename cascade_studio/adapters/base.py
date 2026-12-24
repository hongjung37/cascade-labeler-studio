from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

from cascade_studio.config import StageModel

JobState = Literal["pending", "done", "failed"]


@dataclass(frozen=True)
class LabelRequest:
    custom_id: str
    image_path: Path
    hints: dict[str, str]


@dataclass(frozen=True)
class LabelResponse:
    """응답 한 줄. error가 있으면 text는 쓰지 않는다. 실패해도 토큰은 과금될 수 있다."""

    custom_id: str
    text: str = ""
    error: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0


class Codec(Protocol):
    provider: str
    max_file_bytes: int
    max_requests: int

    def encode(
        self, request: LabelRequest, stage: StageModel, system: str, schema: dict[str, Any]
    ) -> dict[str, Any]: ...

    def decode(self, line: dict[str, Any]) -> LabelResponse: ...


class Transport(Protocol):
    """배치 파일을 보내고 결과 파일을 받는다."""

    is_mock: bool

    def submit(self, input_path: Path, provider: str, model: str) -> str: ...

    def poll(self, remote_id: str, provider: str) -> tuple[JobState, str | None]: ...

    def fetch(self, remote_id: str, provider: str, output_path: Path) -> None: ...
