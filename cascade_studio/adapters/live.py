"""실제 Batch API 전송. 공식 SDK를 필요할 때만 불러온다."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from cascade_studio.adapters.base import JobState
from cascade_studio.config import REPO_ROOT
from cascade_studio.errors import StudioError

_KEYS = {"openai": ("OPENAI_API_KEY",), "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY")}


def find_key(provider: str) -> str | None:
    """환경 변수 다음에 레포 .env를 본다. 값은 로그나 DB에 남기지 않는다."""
    for name in _KEYS.get(provider, ()):
        if os.environ.get(name):
            return os.environ[name]
    try:
        from dotenv import dotenv_values
    except ImportError:
        return None
    values = dotenv_values(REPO_ROOT / ".env")
    return next((str(values[n]) for n in _KEYS.get(provider, ()) if values.get(n)), None)


class LiveTransport:
    is_mock = False

    def __init__(self, clients: dict[str, Any] | None = None) -> None:
        self._clients: dict[str, Any] = dict(clients or {})

    def _client(self, provider: str) -> Any:
        if provider in self._clients:
            return self._clients[provider]
        key = find_key(provider)
        if not key:
            raise StudioError(f"{_KEYS[provider][0]}가 없습니다. .env에 넣거나 목 모드(--mock)로 실행해 주세요.")
        try:
            if provider == "openai":
                from openai import OpenAI

                client: Any = OpenAI(api_key=key)
            else:
                from google import genai

                client = genai.Client(api_key=key)
        except ImportError as exc:
            raise StudioError(f"{provider} SDK가 없습니다. requirements.txt를 설치해 주세요.") from exc
        self._clients[provider] = client
        return client

    def submit(self, input_path: Path, provider: str, model: str) -> str:
        client = self._client(provider)
        if provider == "openai":
            with input_path.open("rb") as fh:
                uploaded = client.files.create(file=fh, purpose="batch")
            job = client.batches.create(input_file_id=uploaded.id, endpoint="/v1/responses", completion_window="24h")
            return str(job.id)
        uploaded = client.files.upload(
            file=str(input_path), config={"display_name": input_path.stem, "mime_type": "jsonl"}
        )
        job = client.batches.create(model=model, src=uploaded.name, config={"display_name": input_path.stem})
        return str(job.name)

    def poll(self, remote_id: str, provider: str) -> tuple[JobState, str | None]:
        client = self._client(provider)
        if provider == "openai":
            job = client.batches.retrieve(remote_id)
            if job.status in ("completed", "expired", "cancelled"):  # 만료·취소도 부분 결과가 있고 과금된다
                return "done", None if job.status == "completed" else f"배치가 {job.status} 상태로 끝남"
            return ("failed", str(getattr(job, "errors", "") or "배치 실패")[:300]) if job.status == "failed" else (
                "pending", None)  # fmt: skip
        job = client.batches.get(name=remote_id)
        state = getattr(job.state, "name", str(job.state))
        if state == "JOB_STATE_SUCCEEDED":
            return "done", None
        if state in ("JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED"):
            return "failed", f"{state}: {getattr(job, 'error', '') or ''}"[:300]
        return "pending", None

    def fetch(self, remote_id: str, provider: str, output_path: Path) -> None:
        client = self._client(provider)
        chunks: list[str] = []
        if provider == "openai":
            job = client.batches.retrieve(remote_id)
            for file_id in (job.output_file_id, job.error_file_id):
                if file_id:
                    chunks.append(client.files.content(file_id).text)
        else:
            job = client.batches.get(name=remote_id)
            data = client.files.download(file=job.dest.file_name)
            chunks.append(data.decode("utf-8") if isinstance(data, bytes) else str(data))
        output_path.write_text("\n".join(c.rstrip("\n") for c in chunks if c) + "\n", encoding="utf-8", newline="\n")


def read_jsonl(path: Path) -> tuple[list[dict[str, Any]], int]:
    """깨진 줄은 세기만 하고 넘어간다. 빠진 요청은 호출자가 custom_id로 찾아낸다."""
    rows: list[dict[str, Any]] = []
    broken = 0
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                broken += 1
                continue
            if isinstance(value, dict):
                rows.append(value)
            else:
                broken += 1
    return rows, broken
