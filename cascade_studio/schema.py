"""분류 체계, 모델 출력 스키마, 관대한 파서."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from cascade_studio.config import DATA_DIR, Workspace
from cascade_studio.errors import ParseError, StudioError

Grade = Literal["A", "B", "C"]
GRADES: tuple[Grade, ...] = ("A", "B", "C")
_BAD_PATH = re.compile(r'[<>:"|?*\\\x00-\x1f]')
_RESERVED = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}


def check_folder_path(path: str) -> str:
    """Windows에서도 안전한 상대 폴더 경로인지 확인한다."""
    parts = path.split("/")
    for part in parts:
        if not part or part in {".", ".."} or part != part.strip() or part.endswith("."):
            raise ValueError(f"폴더 경로가 올바르지 않습니다: {path!r}")
        if _BAD_PATH.search(part) or part.split(".")[0].casefold() in _RESERVED:
            raise ValueError(f"Windows에서 쓸 수 없는 폴더 이름입니다: {part!r}")
    return path


class Category(BaseModel):
    model_config = ConfigDict(extra="forbid")
    key: str = Field(min_length=1)
    hint: str = ""


class Folder(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str
    category: str
    hint: str = ""


class Taxonomy(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: str
    categories: list[Category] = Field(min_length=2)
    folders: list[Folder] = Field(min_length=1)

    @model_validator(mode="after")
    def _consistent(self) -> Taxonomy:
        keys = [c.key for c in self.categories]
        if len(set(keys)) != len(keys):
            raise ValueError("카테고리 이름이 중복됩니다")
        paths = [f.path for f in self.folders]
        if len({p.casefold() for p in paths}) != len(paths):
            raise ValueError("폴더 경로가 중복됩니다(대소문자 무시)")
        for folder in self.folders:
            check_folder_path(folder.path)
            if folder.category not in keys:
                raise ValueError(f"폴더 {folder.path}의 카테고리 {folder.category}가 목록에 없습니다")
        missing = set(keys) - {f.category for f in self.folders}
        if missing:
            raise ValueError(f"폴더가 없는 카테고리: {', '.join(sorted(missing))}")
        return self

    @property
    def category_keys(self) -> list[str]:
        return [c.key for c in self.categories]

    @property
    def folder_paths(self) -> list[str]:
        return [f.path for f in self.folders]

    def folders_of(self, category: str) -> list[str]:
        return [f.path for f in self.folders if f.category == category]

    def category_of(self, folder: str) -> str | None:
        return next((f.category for f in self.folders if f.path == folder), None)


def load_taxonomy(workspace: Workspace | None = None) -> Taxonomy:
    path: Path = DATA_DIR / "taxonomy.json"
    if workspace is not None and workspace.taxonomy_file.exists():
        path = workspace.taxonomy_file
    try:
        return Taxonomy.model_validate_json(path.read_text(encoding="utf-8"))
    except ValidationError as exc:
        raise StudioError(f"분류 체계 {path} 오류: {exc.errors()[0]['msg']}") from exc


@dataclass(frozen=True)
class Label:
    """정규화된 라벨 한 건."""

    category: str
    folder: str
    grade: Grade
    subjects: tuple[str, ...]
    confidence: float
    reason: str
    warnings: tuple[str, ...] = field(default=())


def label_json_schema(taxonomy: Taxonomy) -> dict[str, Any]:
    """OpenAI strict 모드와 Gemini responseJsonSchema가 함께 받는 부분집합만 쓴다."""
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["category", "subjects", "grade", "folder", "confidence", "reason"],
        "properties": {
            "category": {"type": "string", "enum": taxonomy.category_keys},
            "subjects": {"type": "array", "items": {"type": "string"}, "description": "1-3 short Korean nouns"},
            "grade": {"type": "string", "enum": list(GRADES)},
            "folder": {"type": "string", "enum": taxonomy.folder_paths},
            "confidence": {"type": "number", "description": "0.0-1.0, probability that category AND folder are right"},
            "reason": {"type": "string", "description": "Korean, one short sentence, max 60 characters"},
        },
    }


def _match(value: Any, options: list[str]) -> str | None:
    """공백, 대소문자, 가운뎃점 차이만 흡수한다. 뜻을 추측해서 바꾸지는 않는다."""
    if not isinstance(value, str):
        return None

    def norm(text: str) -> str:
        return re.sub(r"[\s·・_-]+", "", text).casefold()

    target = norm(value)
    return next((o for o in options if norm(o) == target), None)


def _extract_json(text: str) -> dict[str, Any]:
    body = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", body, re.S)
    if fenced:
        body = fenced.group(1)
    elif not body.startswith("{") and "{" in body and "}" in body:
        body = body[body.index("{") : body.rindex("}") + 1]
    try:
        data = json.loads(body)
    except json.JSONDecodeError as exc:
        raise ParseError(f"JSON이 아니거나 잘린 응답입니다: {exc.msg}") from exc
    if not isinstance(data, dict):
        raise ParseError("JSON 객체가 아닌 응답입니다")
    return data


def parse_label(text: str, taxonomy: Taxonomy) -> Label:
    """모델 텍스트를 라벨로 바꾼다. 고친 부분은 warnings로 남겨 재심사 근거로 쓴다."""
    data = _extract_json(text)
    warnings: list[str] = []

    category = _match(data.get("category"), taxonomy.category_keys)
    if category is None:
        raise ParseError(f"목록에 없는 카테고리: {data.get('category')!r}")

    grade_raw = str(data.get("grade", "")).strip().upper()[:1]
    if grade_raw not in GRADES:
        raise ParseError(f"컷 등급을 읽을 수 없습니다: {data.get('grade')!r}")
    grade: Grade = grade_raw  # type: ignore[assignment]

    conf_raw = data.get("confidence")
    if isinstance(conf_raw, bool) or not isinstance(conf_raw, (int, float)) or conf_raw != conf_raw:
        raise ParseError(f"confidence가 숫자가 아닙니다: {conf_raw!r}")
    confidence = float(conf_raw)
    if 1.0 < confidence <= 100.0:
        confidence /= 100.0
        warnings.append("confidence_scaled")
    confidence = min(1.0, max(0.0, confidence))

    folder = _match(data.get("folder"), taxonomy.folder_paths)
    if folder is None:
        folder = taxonomy.folders_of(category)[0]
        warnings.append("folder_unknown")
    elif taxonomy.category_of(folder) != category:
        folder = taxonomy.folders_of(category)[0]
        warnings.append("folder_mismatch")

    subjects_raw = data.get("subjects")
    if isinstance(subjects_raw, str):
        subjects_raw = [subjects_raw]
    subjects = tuple(str(s).strip()[:40] for s in (subjects_raw or []) if str(s).strip())[:3]
    reason = re.sub(r"\s+", " ", str(data.get("reason") or "")).strip()[:160]
    return Label(category, folder, grade, subjects, confidence, reason, tuple(warnings))
