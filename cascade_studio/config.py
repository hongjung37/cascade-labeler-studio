"""설정과 작업 공간 경로. 작업 공간은 사진 폴더 밖에 둔다."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from cascade_studio.errors import StudioError

PACKAGE_DIR = Path(__file__).resolve().parent
DATA_DIR = PACKAGE_DIR / "data"
REPO_ROOT = PACKAGE_DIR.parent
DEFAULT_WORKSPACE = REPO_ROOT / "outputs" / "cascade"  # outputs/ 는 이미 .gitignore 대상

Effort = Literal["none", "minimal", "low", "medium", "high"]
Resolution = Literal["low", "medium", "high"]


class StageModel(BaseModel):
    """한 단계에서 쓰는 모델과 입력 크기."""

    model_config = ConfigDict(extra="forbid")

    model: str
    edge: int = Field(default=768, ge=256, le=2560, description="썸네일 긴 변(px)")
    effort: Effort = "low"
    resolution: Resolution = "medium"
    max_output_tokens: int = Field(default=2048, ge=256, le=16384)


class StudioConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stage1: StageModel = StageModel(model="gpt-6-luna", edge=768, effort="low", resolution="high")
    second: StageModel = StageModel(model="gemini-3.5-flash-lite", edge=768, effort="minimal", resolution="medium")
    second_policy: Literal["all", "uncertain", "none"] = "all"
    stage2: StageModel = StageModel(model="gpt-6.2-sol", edge=1280, effort="low", resolution="high")
    flagship: StageModel = StageModel(model="gpt-6.2-sol", edge=1280, effort="low", resolution="high")

    conf_threshold: float = Field(default=0.75, ge=0, le=1, description="이 미만이면 Stage 2로 올린다")
    stage2_accept: float = Field(default=0.75, ge=0, le=1, description="Stage 2 결과를 자동 확정하는 최소 신뢰도")
    max_escalation: float = Field(default=0.5, ge=0, le=1, description="Stage 2로 보낼 최대 비율. 초과분은 사람이 검수")
    audit_rate: float = Field(default=0.04, ge=0, le=1, description="자동 확정분 중 무작위 점검 비율")
    max_attempts: int = Field(default=2, ge=1, le=5)
    budget_usd: float = Field(default=5.0, ge=0)

    near_phash: int = Field(default=6, ge=0, le=20)
    near_fine: int = Field(default=30, ge=0, le=80, description="256비트 해시 허용 거리")
    burst_phash: int = Field(default=14, ge=0, le=24)
    burst_seconds: float = Field(default=4.0, ge=0)
    max_cluster: int = Field(default=60, ge=2)
    # 실제 사진 135장으로 맞춘 값: 원본의 하위 2%가 약 53, 1.5px 흐림을 준 사본의 최댓값이 약 48
    blur_soft: float = Field(default=55.0, ge=0, le=100)
    blur_bad: float = Field(default=42.0, ge=0, le=100)

    date_subfolder: Literal["none", "year", "month"] = "year"
    route_c_grade: bool = False
    c_folder: str = "_정리대기/C컷"
    duplicate_folder: str = "_정리대기/중복"
    file_mode: Literal["move", "copy"] = "move"

    workers: int = Field(default_factory=lambda: max(2, min(8, os.cpu_count() or 2)))
    skip_cloud_only: bool = True


class Workspace:
    """DB, 썸네일, 배치 파일, 매니페스트가 모이는 폴더."""

    def __init__(self, path: Path | str = DEFAULT_WORKSPACE) -> None:
        self.path = Path(path).expanduser().resolve()

    @property
    def db(self) -> Path:
        return self.path / "studio.sqlite3"

    @property
    def config_file(self) -> Path:
        return self.path / "config.json"

    @property
    def taxonomy_file(self) -> Path:
        return self.path / "taxonomy.json"

    @property
    def thumbs(self) -> Path:
        return self.path / "thumbs"

    @property
    def batches(self) -> Path:
        return self.path / "batches"

    @property
    def manifests(self) -> Path:
        return self.path / "manifests"

    @property
    def exports(self) -> Path:
        return self.path / "exports"

    @property
    def truth_file(self) -> Path:
        """합성 데이터의 정답. 목 어댑터와 평가에서만 읽는다."""
        return self.path / "synthetic_truth.jsonl"

    def ensure(self) -> Workspace:
        for folder in (self.path, self.thumbs, self.batches, self.manifests, self.exports):
            folder.mkdir(parents=True, exist_ok=True)
        return self

    def load_config(self) -> StudioConfig:
        if not self.config_file.exists():
            return StudioConfig()
        try:
            return StudioConfig.model_validate_json(self.config_file.read_text(encoding="utf-8"))
        except ValidationError as exc:
            first = exc.errors()[0]
            where = ".".join(str(p) for p in first["loc"]) or "파일 전체"
            raise StudioError(f"{self.config_file} 의 '{where}' 값이 올바르지 않습니다: {first['msg']}") from exc

    def save_config(self, config: StudioConfig) -> None:
        self.ensure()
        write_atomic(self.config_file, json.dumps(config.model_dump(), ensure_ascii=False, indent=2))


def write_atomic(path: Path, text: str) -> None:
    """중간에 끊겨도 반쪽 파일이 남지 않게 쓴다."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)
