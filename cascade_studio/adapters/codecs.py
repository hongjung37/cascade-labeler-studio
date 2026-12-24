"""제공사별 Batch JSONL 인코딩과 디코딩.

OpenAI: https://developers.openai.com/api/docs/guides/batch (POST /v1/responses)
Gemini: https://ai.google.dev/gemini-api/docs/batch-api (key + GenerateContentRequest)
결과 순서는 보장되지 않으므로 항상 custom_id/key로 맞춘다.
"""

from __future__ import annotations

import base64
from typing import Any

from cascade_studio.adapters.base import Codec, LabelRequest, LabelResponse
from cascade_studio.config import StageModel
from cascade_studio.errors import ParseError, StudioError
from cascade_studio.prompts import user_prompt


def _b64(request: LabelRequest) -> str:
    return base64.b64encode(request.image_path.read_bytes()).decode("ascii")


def _int(value: Any) -> int:
    return value if isinstance(value, int) and value > 0 else 0


class OpenAICodec:
    provider = "openai"
    max_file_bytes = 190_000_000  # 공식 상한 200MB에 여유를 둔다
    max_requests = 50_000

    def encode(self, request: LabelRequest, stage: StageModel, system: str, schema: dict[str, Any]) -> dict[str, Any]:
        effort = "low" if stage.effort == "minimal" else stage.effort
        return {
            "custom_id": request.custom_id,
            "method": "POST",
            "url": "/v1/responses",
            "body": {
                "model": stage.model,
                "store": False,
                "instructions": system,
                "input": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": user_prompt(request.hints)},
                            {
                                "type": "input_image",
                                "image_url": f"data:image/jpeg;base64,{_b64(request)}",
                                "detail": "low" if stage.resolution == "low" else "high",
                            },
                        ],
                    }
                ],
                "reasoning": {"effort": effort},
                "max_output_tokens": stage.max_output_tokens,
                "text": {"format": {"type": "json_schema", "name": "photo_label", "strict": True, "schema": schema}},
            },
        }

    def decode(self, line: dict[str, Any]) -> LabelResponse:
        custom_id = line.get("custom_id")
        if not isinstance(custom_id, str):
            raise ParseError("custom_id가 없는 줄")
        if line.get("error"):
            error = line["error"]
            return LabelResponse(custom_id, error=f"{error.get('code', 'error')}: {error.get('message', '')}"[:300])
        response = line.get("response") or {}
        body = response.get("body") or {}
        usage = body.get("usage") or {}
        tokens = (_int(usage.get("input_tokens")), _int(usage.get("output_tokens")))
        if response.get("status_code") != 200:
            message = (body.get("error") or {}).get("message", "")
            return LabelResponse(custom_id, "", f"HTTP {response.get('status_code')}: {message}"[:300], *tokens)
        if body.get("status") == "incomplete":
            why = (body.get("incomplete_details") or {}).get("reason", "unknown")
            return LabelResponse(custom_id, "", f"응답이 중간에 끊김({why})", *tokens)
        texts: list[str] = []
        for item in body.get("output") or []:
            for part in item.get("content") or [] if item.get("type") == "message" else []:
                if part.get("type") == "refusal":
                    return LabelResponse(custom_id, "", f"모델이 거절함: {part.get('refusal', '')}"[:300], *tokens)
                if part.get("type") == "output_text":
                    texts.append(part.get("text", ""))
        if not texts:
            return LabelResponse(custom_id, "", "응답에 텍스트가 없음", *tokens)
        return LabelResponse(custom_id, "".join(texts), None, *tokens)


class GeminiCodec:
    provider = "gemini"
    max_file_bytes = 1_900_000_000  # 공식 상한 2GB
    max_requests = 100_000

    def encode(self, request: LabelRequest, stage: StageModel, system: str, schema: dict[str, Any]) -> dict[str, Any]:
        level = "minimal" if stage.effort == "none" else stage.effort
        return {
            "key": request.custom_id,
            "request": {
                "systemInstruction": {"parts": [{"text": system}]},
                "contents": [
                    {
                        "role": "user",
                        "parts": [
                            {"text": user_prompt(request.hints)},
                            {"inlineData": {"mimeType": "image/jpeg", "data": _b64(request)}},
                        ],
                    }
                ],
                "generationConfig": {
                    "responseMimeType": "application/json",
                    "responseJsonSchema": schema,
                    "maxOutputTokens": stage.max_output_tokens,
                    "mediaResolution": f"MEDIA_RESOLUTION_{stage.resolution.upper()}",
                    "thinkingConfig": {"thinkingLevel": level.upper()},
                },
            },
        }

    def decode(self, line: dict[str, Any]) -> LabelResponse:
        key = line.get("key")
        if not isinstance(key, str):
            raise ParseError("key가 없는 줄")
        if line.get("error"):
            error = line["error"]
            message = error.get("message", "") if isinstance(error, dict) else str(error)
            return LabelResponse(key, error=f"Gemini 오류: {message}"[:300])
        body = line.get("response") or {}
        usage = body.get("usageMetadata") or {}
        output = _int(usage.get("candidatesTokenCount")) + _int(usage.get("thoughtsTokenCount"))
        tokens = (_int(usage.get("promptTokenCount")), output)
        candidates = body.get("candidates") or []
        if not candidates:
            why = (body.get("promptFeedback") or {}).get("blockReason", "후보 없음")
            return LabelResponse(key, "", f"응답이 차단됨: {why}", *tokens)
        finish = candidates[0].get("finishReason", "STOP")
        parts = (candidates[0].get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        if finish != "STOP" or not text:
            return LabelResponse(key, "", f"응답이 끝나지 않음: {finish}", *tokens)
        return LabelResponse(key, text, None, *tokens)


_CODECS: dict[str, Codec] = {"openai": OpenAICodec(), "gemini": GeminiCodec()}


def codec_for(provider: str) -> Codec:
    if provider not in _CODECS:
        raise StudioError(f"{provider}용 Batch 어댑터는 아직 없습니다. openai 또는 gemini 모델을 골라 주세요.")
    return _CODECS[provider]
