"""API 키 없이 전 구간을 돌리는 목 배치 서버.

실제와 같은 입력 JSONL을 읽고 같은 형식의 결과 JSONL을 쓴다(순서 섞기, 누락, 오류, 잘린 JSON 포함).
정답은 합성 데이터의 truth 파일에서 가져와 모델별 오류율로 흐린다. 따라서 목 모드의 정확도는
시뮬레이션 가정이며 실제 모델의 성능이 아니다.
"""

from __future__ import annotations

import base64
import io
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from cascade_studio.adapters.base import JobState
from cascade_studio.cost import image_tokens, text_tokens


@dataclass(frozen=True)
class MockProfile:
    """난이도 d(0~1)인 사진의 오류 확률은 floor + slope * d^2."""

    floor: float
    slope: float
    reasoning: int


PROFILES = {
    "gpt-6-luna": MockProfile(0.015, 0.50, 220),
    "gemini-3.5-flash-lite": MockProfile(0.02, 0.45, 40),
    "gemini-3.1-flash-lite": MockProfile(0.03, 0.55, 40),
    "gpt-6.2-sol": MockProfile(0.005, 0.14, 260),
}
DEFAULT_PROFILE = MockProfile(0.01, 0.20, 250)

CONFUSED_WITH = {
    "피규어": "코스프레", "코스프레": "인물", "인물": "코스프레", "풍경": "기타", "음식": "기타",
    "동물": "피규어", "문서": "스크린샷", "스크린샷": "문서", "기타": "풍경",
}  # fmt: skip


class MockTransport:
    is_mock = True

    def __init__(self, truth_file: Path, *, fault_rate: float = 0.015) -> None:
        self.fault_rate = fault_rate
        self.truth: dict[str, dict[str, Any]] = {}
        self._results: dict[str, list[str]] = {}
        if truth_file.exists():
            for line in truth_file.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    self.truth[row["sha256"][:12]] = row

    def submit(self, input_path: Path, provider: str, model: str) -> str:
        lines: list[str] = []
        with input_path.open(encoding="utf-8") as fh:
            for raw in fh:
                answer = self._answer(json.loads(raw), provider, model)
                if answer is not None:
                    lines.append(answer)
        random.Random(input_path.name).shuffle(lines)  # 실제 배치처럼 순서를 보장하지 않는다
        remote_id = f"mock-{input_path.stem}"
        self._results[remote_id] = lines
        input_path.with_suffix(".mock-result").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        return remote_id

    def poll(self, remote_id: str, provider: str) -> tuple[JobState, str | None]:
        return "done", None

    def fetch(self, remote_id: str, provider: str, output_path: Path) -> None:
        lines = self._results.get(remote_id)
        if lines is None:  # 프로세스가 재시작된 경우
            saved = output_path.with_name(remote_id.removeprefix("mock-") + ".mock-result")
            output_path.write_bytes(saved.read_bytes())
            return
        output_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    # --- 응답 만들기 ---------------------------------------------------------------

    def _answer(self, line: dict[str, Any], provider: str, model: str) -> str | None:
        if provider == "openai":
            custom_id, body = line["custom_id"], line["body"]
            image_b64 = body["input"][0]["content"][1]["image_url"].split(",", 1)[1]
            prompt, resolution = body["instructions"], body["input"][0]["content"][1]["detail"]
            schema = body["text"]["format"]["schema"]
        else:
            custom_id, body = line["key"], line["request"]
            image_b64 = body["contents"][0]["parts"][1]["inlineData"]["data"]
            prompt = body["systemInstruction"]["parts"][0]["text"]
            resolution = body["generationConfig"]["mediaResolution"].rsplit("_", 1)[1].lower()
            schema = body["generationConfig"]["responseJsonSchema"]
        with Image.open(io.BytesIO(base64.b64decode(image_b64))) as img:
            width, height = img.size

        _, _, sha12, attempt = custom_id.split("-")
        rng = random.Random(f"{sha12}|{model}")
        profile = PROFILES.get(model, DEFAULT_PROFILE)
        payload = json.dumps(self._label(self.truth.get(sha12), schema, profile, rng), ensure_ascii=False)
        tokens_in = text_tokens(prompt + json.dumps(schema, ensure_ascii=False)) + image_tokens(
            model, width, height, resolution
        )
        tokens_out = round(text_tokens(payload) + profile.reasoning * rng.uniform(0.6, 1.4))

        fault = random.Random(f"{custom_id}|{model}|fault")
        roll = fault.random()
        kind = fault.choice(["missing", "error", "truncated", "refusal"]) if roll < self.fault_rate else None
        if kind == "missing":
            return None
        if kind == "truncated":
            payload = payload[: len(payload) // 2]
        encode = self._openai_line if provider == "openai" else self._gemini_line
        return json.dumps(encode(custom_id, payload, tokens_in, tokens_out, kind), ensure_ascii=False)

    @staticmethod
    def _label(
        truth: dict[str, Any] | None, schema: dict[str, Any], profile: MockProfile, rng: random.Random
    ) -> dict[str, Any]:
        categories: list[str] = schema["properties"]["category"]["enum"]
        folders: list[str] = schema["properties"]["folder"]["enum"]
        if truth is None:
            return {
                "category": categories[-1], "subjects": [], "grade": "B", "folder": folders[-1],
                "confidence": 0.2, "reason": "목 모드 자리표시자입니다. 실제 모델이 본 결과가 아닙니다.",
            }  # fmt: skip
        difficulty = float(truth["difficulty"])
        wrong = rng.random() < profile.floor + profile.slope * difficulty**2
        category, folder, grade = truth["category"], truth["folder"], truth["grade"]
        options = truth["folder_options"]
        if wrong:
            siblings = [f for f in options[category] if f != folder]
            if siblings and rng.random() < 0.35:
                folder = rng.choice(siblings)
            else:
                likely = CONFUSED_WITH.get(category, categories[-1])
                others = [c for c in categories if c != category]
                category = likely if rng.random() < 0.7 and likely in others else rng.choice(others)
                folder = rng.choice(options[category])
        if rng.random() < 0.10 + 0.25 * difficulty:
            grade = {"A": "B", "B": rng.choice("AC"), "C": "B"}[grade]
        # 실제 LLM처럼 대체로 과신한다: 어려운 사진에서도 신뢰도는 완만하게만 내려간다
        confidence = 0.97 - 0.28 * difficulty**2 - (0.05 if wrong else 0.0) + rng.gauss(0, 0.05)
        return {
            "category": category, "subjects": truth["subjects"] if not wrong else [category], "grade": grade,
            "folder": folder, "confidence": round(min(0.99, max(0.05, confidence)), 2),
            "reason": f"{category} 피사체가 화면 중심에 보임(합성)",
        }  # fmt: skip

    @staticmethod
    def _openai_line(custom_id: str, text: str, tin: int, tout: int, kind: str | None) -> dict[str, Any]:
        if kind == "error":
            return {"id": f"r-{custom_id}", "custom_id": custom_id, "response": None,
                    "error": {"code": "batch_expired", "message": "This request could not be executed."}}  # fmt: skip
        part: dict[str, Any] = {"type": "output_text", "text": text, "annotations": []}
        if kind == "refusal":
            part = {"type": "refusal", "refusal": "I can't help with that."}
        output = [{"type": "reasoning", "summary": []}, {"type": "message", "role": "assistant", "content": [part]}]
        body = {"object": "response", "status": "completed", "output": output,
                "usage": {"input_tokens": tin, "output_tokens": tout}}  # fmt: skip
        return {"id": f"r-{custom_id}", "custom_id": custom_id,
                "response": {"status_code": 200, "request_id": "mock", "body": body}, "error": None}  # fmt: skip

    @staticmethod
    def _gemini_line(key: str, text: str, tin: int, tout: int, kind: str | None) -> dict[str, Any]:
        if kind == "error":
            return {"key": key, "error": {"code": 13, "message": "internal"}}
        usage = {"promptTokenCount": tin, "candidatesTokenCount": tout, "thoughtsTokenCount": 0}
        if kind == "refusal":
            return {"key": key, "response": {"promptFeedback": {"blockReason": "SAFETY"}, "usageMetadata": usage}}
        content = {"role": "model", "parts": [{"text": text}]}
        return {"key": key, "response": {"candidates": [{"content": content, "finishReason": "STOP"}],
                                         "usageMetadata": usage}}  # fmt: skip
