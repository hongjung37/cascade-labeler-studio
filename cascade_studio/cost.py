"""토큰·비용 추산과 단독 플래그십 대비 절감 시뮬레이터."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import date
from functools import lru_cache
from typing import Any

from cascade_studio.config import DATA_DIR, StageModel, StudioConfig
from cascade_studio.errors import StudioError
from cascade_studio.imaging import thumb_size
from cascade_studio.prompts import system_prompt, user_prompt
from cascade_studio.schema import Taxonomy, label_json_schema

ANSWER_TOKENS = 130  # 라벨 JSON 한 건(한국어 근거 포함)
# 추론 토큰은 공개된 고정값이 없다. 첫 실제 배치 뒤에는 실측 평균으로 대체된다.
REASONING_TOKENS = {"none": 0, "minimal": 40, "low": 250, "medium": 900, "high": 2500}


@lru_cache(maxsize=1)
def price_book() -> dict[str, Any]:
    book: dict[str, Any] = json.loads((DATA_DIR / "model_prices.json").read_text(encoding="utf-8"))
    return book


def model_info(model: str) -> dict[str, Any]:
    info = price_book()["models"].get(model)
    if info is None:
        raise StudioError(f"단가표에 없는 모델입니다: {model}. data/model_prices.json에 추가해 주세요.")
    return dict(info)


def unit_price(model: str, *, batch: bool, on: date | None = None) -> tuple[float, float]:
    """해당 날짜에 적용되는 (입력, 출력) 단가. 예정된 인상도 반영한다."""
    today = (on or date.today()).isoformat()
    active = [p for p in model_info(model)["prices"] if p["from"] <= today]
    if not active:
        raise StudioError(f"{model}: {today} 기준으로 적용되는 단가가 없습니다")
    row = max(active, key=lambda p: p["from"])
    prefix = "batch_" if batch else ""
    return float(row[f"{prefix}input"]), float(row[f"{prefix}output"])


def token_cost(model: str, tokens_in: float, tokens_out: float, *, batch: bool, on: date | None = None) -> float:
    price_in, price_out = unit_price(model, batch=batch, on=on)
    return (tokens_in * price_in + tokens_out * price_out) / 1_000_000


def image_tokens(model: str, width: int, height: int, resolution: str = "high") -> int:
    spec = model_info(model)["image"]
    if spec["kind"] == "gemini":
        return int(spec[resolution])
    if spec["kind"] == "patch32":
        if resolution == "low":
            width, height = thumb_size(width, height, spec["low_edge"])
        patches = math.ceil(width / 32) * math.ceil(height / 32)
        return math.ceil(min(patches, spec["max_patches"]) * spec["multiplier"])
    if spec["kind"] == "patch28":
        width, height = thumb_size(width, height, spec["max_edge"])
        return int(min(math.ceil(width / 28) * math.ceil(height / 28), spec["max_tokens"]))
    raise StudioError(f"알 수 없는 이미지 토큰 방식: {spec['kind']}")


def text_tokens(text: str) -> int:
    """토크나이저 없이 쓰는 근사. ASCII 4자당 1, 그 밖의 문자는 0.9."""
    ascii_count = sum(ch.isascii() for ch in text)
    return math.ceil(ascii_count / 4 + (len(text) - ascii_count) * 0.9)


@dataclass(frozen=True)
class TokenEstimate:
    input: float
    output: float
    basis: str  # estimated | measured


def request_tokens(stage: StageModel, taxonomy: Taxonomy, width: int = 6000, height: int = 4000) -> TokenEstimate:
    w, h = thumb_size(width, height, stage.edge)
    text = system_prompt(taxonomy) + user_prompt({"sharpness": "sharp"})
    text += json.dumps(label_json_schema(taxonomy), ensure_ascii=False)
    return TokenEstimate(
        text_tokens(text) + image_tokens(stage.model, w, h, stage.resolution),
        ANSWER_TOKENS + REASONING_TOKENS[stage.effort],
        "estimated",
    )


@dataclass(frozen=True)
class SimInput:
    photos: int = 10_000
    dedupe_rate: float = 0.25
    second_rate: float = 1.0
    escalation_rate: float = 0.25
    batch: bool = True
    on: str | None = None

    def checked(self) -> SimInput:
        if not 1 <= self.photos <= 10_000_000:
            raise StudioError("사진 수는 1~1,000만 사이여야 합니다")
        for name in ("dedupe_rate", "second_rate", "escalation_rate"):
            if not 0 <= getattr(self, name) <= 1:
                raise StudioError(f"{name}는 0~1 사이여야 합니다")
        if self.on:
            try:
                date.fromisoformat(self.on)
            except ValueError as exc:
                raise StudioError("날짜는 YYYY-MM-DD 형식이어야 합니다") from exc
        return self


def simulate(
    sim: SimInput, config: StudioConfig, taxonomy: Taxonomy, measured: dict[str, TokenEstimate] | None = None
) -> dict[str, Any]:
    """단계별 비용과 기준선을 같은 토큰 가정으로 비교한다."""
    sim = sim.checked()
    measured = measured or {}
    on = date.fromisoformat(sim.on) if sim.on else None
    reps = sim.photos * (1 - sim.dedupe_rate)
    second_rate = 0.0 if config.second_policy == "none" else sim.second_rate

    def line(key: str, label: str, stage: StageModel, count: float, batch: bool) -> dict[str, Any]:
        tokens = measured.get(stage.model) or request_tokens(stage, taxonomy)
        unit = token_cost(stage.model, tokens.input, tokens.output, batch=batch, on=on)
        return {
            "key": key, "label": label, "model": stage.model, "model_label": model_info(stage.model)["label"],
            "requests": round(count), "tokens_in": round(tokens.input), "tokens_out": round(tokens.output),
            "token_basis": tokens.basis, "unit_cost": unit, "cost": unit * count,
        }  # fmt: skip

    stages = [
        line("s1a", "1차 라벨", config.stage1, reps, sim.batch),
        line("s1b", "2차 의견", config.second, reps * second_rate, sim.batch),
        line("s2", "재심사", config.stage2, reps * sim.escalation_rate, sim.batch),
    ]
    total = sum(s["cost"] for s in stages)
    flagship = config.flagship
    baselines = [
        line("flag_batch", "단독, Batch", flagship, sim.photos, True),
        line("flag_live", "단독, 실시간", flagship, sim.photos, False),
        line("flag_dedupe", "중복 제거 후 단독, Batch", flagship, reps, True),
    ]
    for base in baselines:
        base["saving"] = 1 - total / base["cost"] if base["cost"] else 0.0
    return {
        "input": asdict(sim), "representatives": round(reps), "stages": stages, "total": total,
        "per_photo": total / sim.photos, "baselines": baselines,
        "prices_checked_at": price_book()["checked_at"],
        "image_basis": {s["model"]: model_info(s["model"])["image"]["basis"] for s in stages},
    }  # fmt: skip
