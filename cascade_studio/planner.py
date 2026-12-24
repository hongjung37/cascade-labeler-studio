"""정리 계획(dry-run). 파일 시스템을 읽기만 한다."""

from __future__ import annotations

import hashlib
import json
import secrets
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from cascade_studio.config import StudioConfig
from cascade_studio.schema import check_folder_path
from cascade_studio.stage0 import library_root, walk_tree
from cascade_studio.store import Store, loads

WINDOWS_PATH_LIMIT = 259
PART_SUFFIX = ".cascade-part"
SYNTHETIC_MARKER = ".cascade_synthetic"
PART_NAME_LENGTH = 16 + len(PART_SUFFIX)  # 복사하는 동안 대상 폴더에 두는 임시 파일. part_name() 참고
_CLOUD_HINTS = ("google drive", "googledrive", "my drive", "내 드라이브", "onedrive", "dropbox", "icloud")


@dataclass(frozen=True)
class FileOp:
    src: str
    dst: str
    size: int
    mtime_ns: int
    sha256: str | None  # 동반 파일은 실행 직전에 계산한다


@dataclass(frozen=True)
class PlanGroup:
    """함께 옮겨야 하는 사진과 동반 파일(RAW, XMP)."""

    photo_id: int
    files: tuple[FileOp, ...]
    grade: str
    is_mock: bool
    renamed: bool


@dataclass
class Plan:
    root: str
    mode: str
    groups: list[PlanGroup] = field(default_factory=list)
    held: dict[str, int] = field(default_factory=dict)
    already: int = 0
    warnings: list[str] = field(default_factory=list)
    blockers: list[str] = field(default_factory=list)
    before: dict[str, int] = field(default_factory=dict)
    after: dict[str, int] = field(default_factory=dict)

    @property
    def file_count(self) -> int:
        return sum(len(g.files) for g in self.groups)

    @property
    def digest(self) -> str:
        """계획이 한 글자라도 바뀌면 달라지는 승인 코드."""
        payload = [self.root, self.mode, [[asdict(f) for f in g.files] for g in self.groups]]
        return hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode("utf-8")).hexdigest()[:8]

    def summary(self) -> dict[str, Any]:
        return {
            "root": self.root, "mode": self.mode, "digest": self.digest, "photos": len(self.groups),
            "files": self.file_count, "bytes": sum(f.size for g in self.groups for f in g.files),
            "renamed": sum(g.renamed for g in self.groups), "already": self.already, "held": self.held,
            "warnings": self.warnings, "blockers": self.blockers,
        }  # fmt: skip


def target_folder(row: Any, config: StudioConfig) -> str:
    if row["duplicate_of"]:
        return config.duplicate_folder
    if config.route_c_grade and row["grade"] == "C":
        return config.c_folder
    folder = str(row["folder"])
    if config.date_subfolder != "none":
        stamp = row["captured_at"]
        folder += "/" + ((stamp[:4] if config.date_subfolder == "year" else stamp[:7]) if stamp else "날짜 미상")
    return folder


def part_name() -> str:
    """원래 이름과 무관한 짧은 임시 이름. 실행마다 달라서 기록에 있는 것은 우리가 만든 파일이다."""
    return secrets.token_hex(8) + PART_SUFFIX


def _real_folder(root: Path, folder: str, links: set[str]) -> str | None:
    """대상 폴더가 링크를 거치면 실제 위치로 바꾼다. 사진 폴더 밖이거나 알 수 없으면 None.

    링크 경로를 그대로 쓰면 이름이 겹치는지, 이미 제자리인지 알 수 없다. 스캔도 실제 위치로만 기록한다.
    """

    def crosses_link(path: PurePosixPath) -> bool:
        return any(p.as_posix().casefold() in links for p in (path, *path.parents))

    if not crosses_link(PurePosixPath(folder)):
        return folder
    try:
        real = PurePosixPath((root / folder).resolve().relative_to(root.resolve()).as_posix())
    except (OSError, RuntimeError, ValueError):  # 읽을 수 없음, 자기 자신을 도는 링크, 사진 폴더 밖
        return None
    if crosses_link(real):
        return None
    return "" if real == PurePosixPath(".") else real.as_posix()


def build_plan(store: Store, config: StudioConfig) -> Plan:
    root = library_root(store)
    plan = Plan(str(root), config.file_mode)
    check_folder_path(config.duplicate_folder)
    check_folder_path(config.c_folder)
    rows = store.rows(
        """SELECT p.*, d.category, d.folder, d.grade, d.needs_review, d.source, d.is_mock
           FROM photos p LEFT JOIN decisions d ON d.photo_id = p.id ORDER BY p.rel_path"""
    )
    found = [(Path(entry.path).relative_to(root).as_posix().casefold(), kind) for entry, kind in walk_tree(root)]
    taken = {name for name, _ in found}
    links = {name for name, kind in found if kind == "link"}
    real_folders: dict[str, str | None] = {}
    has_catalog = any(name.endswith(".lrcat") for name in taken)
    part_length = PART_NAME_LENGTH if plan.mode == "copy" else 0  # 이름이 짧아도 임시 파일이 들어갈 자리는 있어야 한다
    held: Counter[str] = Counter()
    before: Counter[str] = Counter()
    after: Counter[str] = Counter()
    long_paths = 0

    for row in rows:
        rel = PurePosixPath(row["rel_path"])
        here = "" if rel.parent == PurePosixPath(".") else rel.parent.as_posix()
        before[here] += 1
        reason = None
        if row["status"] == "error":
            reason = "읽을 수 없는 파일"
        elif row["status"] == "cloud_only":
            reason = "클라우드에만 있음"
        elif row["status"] == "linked":
            reason = "링크로 연결된 위치에 있음"
        elif row["category"] is None:
            reason = "아직 라벨 없음"
        elif row["needs_review"]:
            reason = "검수 대기"
        if reason:
            held[reason] += 1
            after[here] += 1
            continue
        wanted_folder = target_folder(row, config)
        if wanted_folder not in real_folders:
            real_folders[wanted_folder] = _real_folder(root, wanted_folder, links)
        folder = real_folders[wanted_folder]
        if folder is None:
            held["옮길 폴더가 쓸 수 없는 링크(사진 폴더 밖 등)"] += 1
            after[here] += 1
            continue
        if here.casefold() == folder.casefold():
            plan.already += 1
            after[here] += 1
            continue
        try:
            names = [rel.name, *(PurePosixPath(c).name for c in loads(row["companions"], []))]
            sources = [rel, *(PurePosixPath(c) for c in loads(row["companions"], []))]
            stats = [(root / s).stat() for s in sources]
        except OSError:
            held["스캔 뒤 사라지거나 바뀐 파일"] += 1
            after[here] += 1
            continue
        if (stats[0].st_size, stats[0].st_mtime_ns) != (row["size"], row["mtime_ns"]):
            held["스캔 뒤 사라지거나 바뀐 파일"] += 1
            after[here] += 1
            continue

        stem = rel.stem
        suffix = ""
        for number in range(2, 10_000):  # 이름이 겹치면 덮어쓰지 않고 묶음 전체에 같은 번호를 붙인다
            wanted = [(PurePosixPath(folder) / f"{stem}{suffix}{name[len(stem) :]}").as_posix() for name in names]
            if not any(w.casefold() in taken for w in wanted):
                break
            suffix = f" ({number})"
        taken.update(w.casefold() for w in wanted)
        room = WINDOWS_PATH_LIMIT - len(str(root / folder)) - 1
        long_paths += sum(max(len(PurePosixPath(w).name), part_length) > room for w in wanted)
        files = tuple(
            FileOp(s.as_posix(), w, st.st_size, st.st_mtime_ns, row["sha256"] if i == 0 else None)
            for i, (s, w, st) in enumerate(zip(sources, wanted, stats, strict=True))
        )
        plan.groups.append(PlanGroup(row["id"], files, row["grade"], bool(row["is_mock"]), bool(suffix)))
        after[folder] += 1

    plan.held, plan.before, plan.after = dict(held), dict(before), dict(after)
    _add_warnings(plan, root, has_catalog, long_paths)
    return plan


def _add_warnings(plan: Plan, root: Path, has_catalog: bool, long_paths: int) -> None:
    moving = plan.mode == "move"
    if moving and has_catalog:
        plan.warnings.append("Lightroom 카탈로그가 이 폴더에 있습니다. 옮기면 카탈로그에서 사진 연결이 끊깁니다.")
    elif moving and any(f.src.lower().endswith(".xmp") for g in plan.groups for f in g.files):
        plan.warnings.append(
            "XMP가 있는 사진이 포함됩니다. Lightroom 카탈로그에 등록된 사진이면 옮긴 뒤 폴더를 다시 연결해야 합니다."
        )
    if any(hint in str(root).casefold() for hint in _CLOUD_HINTS):
        plan.warnings.append(
            "클라우드 동기화 폴더입니다. 이동 결과가 다른 기기에도 반영됩니다. 동기화가 끝난 뒤 실행해 주세요."
        )
    if long_paths:
        plan.blockers.append(
            f"경로가 Windows 한도(260자)를 넘는 파일이 {long_paths}개 있습니다. 폴더 이름을 줄여 주세요."
        )
    if any(g.is_mock for g in plan.groups) and not (root / SYNTHETIC_MARKER).exists():
        plan.blockers.append(
            "목 모드 라벨이 섞여 있습니다. 실제 모델로 다시 라벨링하거나 직접 확정한 사진만 옮길 수 있습니다."
        )


def tree(counts: dict[str, int]) -> dict[str, Any]:
    """폴더별 장수를 중첩 트리로 바꾼다. total은 하위 폴더를 포함한다."""
    top: dict[str, Any] = {"name": "", "own": 0, "total": 0, "children": {}}
    for path, count in counts.items():
        node = top
        node["total"] += count
        for part in [p for p in path.split("/") if p]:
            node = node["children"].setdefault(part, {"name": part, "own": 0, "total": 0, "children": {}})
            node["total"] += count
        node["own"] += count

    def finish(node: dict[str, Any]) -> dict[str, Any]:
        kids = sorted(node["children"].values(), key=lambda n: (-n["total"], n["name"]))
        return {**node, "children": [finish(k) for k in kids]}

    return finish(top)
