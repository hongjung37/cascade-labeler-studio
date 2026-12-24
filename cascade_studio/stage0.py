"""Stage 0: 스캔, 메타데이터 추출, 중복·연사 묶기. API를 쓰지 않는다."""

from __future__ import annotations

import json
import os
from collections import defaultdict
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

from cascade_studio.config import StudioConfig, Workspace
from cascade_studio.errors import StudioError
from cascade_studio.imaging import HEIF_AVAILABLE, ImageFacts, analyze_image, hamming, make_thumbnail, sha256_file
from cascade_studio.store import Store

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp", ".mpo"} | (
    {".heic", ".heif"} if HEIF_AVAILABLE else set()
)
RAW_EXT = {".arw", ".cr2", ".cr3", ".nef", ".raf", ".dng", ".orf", ".rw2"}
SIDECAR_EXT = {".xmp", ".aae", ".pp3", ".dop"}
# Windows 클라우드 자리표시자(OneDrive, Drive 스트리밍): 읽는 순간 내려받는다
_CLOUD_ATTRS = 0x1000 | 0x40000 | 0x400000
_JUNCTION_TAG = 0xA0000003  # IO_REPARSE_TAG_MOUNT_POINT
Progress = Callable[[int, int], None]


@dataclass
class ScanReport:
    found: int = 0
    analyzed: int = 0
    unchanged: int = 0
    failed: int = 0
    removed: int = 0
    relocated: int = 0
    raw_only: int = 0
    companions: int = 0
    unsupported: dict[str, int] = field(default_factory=dict)
    cloud_only: int = 0
    unreadable_dirs: int = 0
    skipped_links: list[str] = field(default_factory=list)
    duplicates: int = 0
    clusters: int = 0
    representatives: int = 0
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class _Found:
    rel: str
    path: Path
    size: int
    mtime_ns: int
    cloud: bool
    unchecked: bool = False  # 크기와 시각을 확인하지 못함


def is_link(item: os.DirEntry[str] | Path) -> bool:
    """심볼릭 링크와 Windows 정션. 정션은 is_symlink()가 False라서 따로 본다(is_junction은 3.12부터).

    OneDrive 같은 클라우드 폴더도 reparse point이므로 정션 태그만 골라낸다.
    """
    if item.is_symlink():
        return True
    return os.name == "nt" and item.stat(follow_symlinks=False).st_reparse_tag == _JUNCTION_TAG  # type: ignore[attr-defined]


def walk_tree(
    root: Path, wanted: Callable[[os.DirEntry[str]], bool] | None = None, unreadable: Callable[[], None] | None = None
) -> Iterator[tuple[os.DirEntry[str], str]]:
    """root 아래의 모든 항목을 (항목, 종류)로 내준다. 종류는 dir, file, link, other(특수 파일과 확인하지 못한 항목).

    링크는 이름만 내주고 들어가지 않는다. Path.rglob은 정션을 따라가 폴더 밖으로 나가거나 제자리를 맴돈다.
    wanted가 거른 항목은 내주지도, 들어가지도 않는다. 읽지 못한 폴더는 unreadable로 알리고 계속한다.
    """
    stack = [str(root)]
    while stack:
        try:
            entries = sorted(os.scandir(stack.pop()), key=lambda e: e.name)
        except OSError:
            if unreadable:
                unreadable()
            continue
        for entry in entries:
            if wanted and not wanted(entry):
                continue
            kind = "other"
            try:
                if is_link(entry):
                    kind = "link"
                elif entry.is_dir(follow_symlinks=False):
                    kind = "dir"
                elif entry.is_file(follow_symlinks=False):
                    kind = "file"
            except OSError:  # 폴더인지조차 알 수 없으므로 읽지 못한 폴더로 친다
                if unreadable:
                    unreadable()
            if kind == "dir":
                stack.append(entry.path)
            yield entry, kind


def _walk(root: Path, skip: Path, report: ScanReport) -> Iterator[_Found]:
    def wanted(entry: os.DirEntry[str]) -> bool:
        return not entry.name.startswith((".", "$", "~")) and Path(entry.path) != skip

    def unreadable() -> None:
        report.unreadable_dirs += 1

    for entry, kind in walk_tree(root, wanted, unreadable):
        path = Path(entry.path)
        rel = path.relative_to(root).as_posix()
        if kind == "link":
            report.skipped_links.append(rel)
        if kind != "file":
            continue
        try:
            stat = path.stat()  # Windows의 DirEntry.stat은 크기·시각이 낡을 수 있다
        except OSError:  # 빼 버리면 사라진 사진으로 보고 라벨까지 지운다. 읽기 실패로 세도록 표시해서 넘긴다
            yield _Found(rel, path, 0, 0, False, unchecked=True)
            continue
        attrs = getattr(stat, "st_file_attributes", 0)
        yield _Found(rel, path, stat.st_size, stat.st_mtime_ns, bool(attrs & _CLOUD_ATTRS))


def resolve_root(root: Path | str, workspace: Workspace) -> Path:
    path = Path(root).expanduser().resolve()
    if not path.is_dir():
        raise StudioError(f"사진 폴더를 찾을 수 없습니다: {path}")
    if path == Path(path.anchor):
        raise StudioError("드라이브 전체는 지정할 수 없습니다. 사진이 든 하위 폴더를 지정해 주세요.")
    if workspace.path == path or path in workspace.path.parents:
        raise StudioError("작업 공간은 사진 폴더 밖에 두어야 합니다. --workspace로 다른 위치를 지정해 주세요.")
    return path


def bind_root(store: Store, root: Path) -> None:
    """작업 공간 하나는 사진 폴더 하나만 다룬다. 다른 폴더의 결정이 섞이는 것을 막는다."""
    known = store.get_meta("root")
    if known and Path(known) != root:
        raise StudioError(f"이 작업 공간은 {known} 용입니다. 다른 폴더는 --workspace를 새로 지정해 주세요.")
    store.set_meta("root", str(root))


def library_root(store: Store) -> Path:
    known = store.get_meta("root")
    if not known:
        raise StudioError("아직 스캔한 폴더가 없습니다. 먼저 scan <폴더>를 실행해 주세요.")
    return Path(known)


def scan(
    store: Store, workspace: Workspace, root: Path | str, config: StudioConfig, progress: Progress | None = None
) -> ScanReport:
    root = resolve_root(root, workspace)
    bind_root(store, root)
    store.set_meta("scan_state", "running")  # 끝나야 라벨링을 허용한다
    report = ScanReport()

    by_stem: dict[tuple[str, str], list[_Found]] = defaultdict(list)
    images: list[_Found] = []
    for item in _walk(root, workspace.path, report):
        ext = item.path.suffix.lower()
        parent = item.rel.rpartition("/")[0]
        if ext in IMAGE_EXT:
            images.append(item)
            by_stem[(parent, item.path.stem.casefold())].append(item)
        elif ext in RAW_EXT or ext in SIDECAR_EXT:
            stem = item.path.stem
            if Path(stem).suffix.lower() in IMAGE_EXT | RAW_EXT:  # IMG.jpg.xmp 형식
                stem = Path(stem).stem
            by_stem[(parent, stem.casefold())].append(item)
        else:
            report.unsupported[ext or "(확장자 없음)"] = report.unsupported.get(ext or "(확장자 없음)", 0) + 1
    report.found = len(images)

    companions: dict[str, list[str]] = {}
    for group in by_stem.values():
        owners = sorted(
            (g for g in group if g.path.suffix.lower() in IMAGE_EXT),
            key=lambda g: (g.path.suffix.lower() not in {".jpg", ".jpeg"}, g.rel),
        )
        extras = [g for g in group if g.path.suffix.lower() not in IMAGE_EXT]
        if owners:
            companions[owners[0].rel] = sorted(e.rel for e in extras)
            report.companions += len(extras)
        else:
            report.raw_only += len([e for e in extras if e.path.suffix.lower() in RAW_EXT])

    known = {r["rel_path"]: r for r in store.rows("SELECT id, rel_path, sha256, size, mtime_ns, status FROM photos")}
    present = {i.rel for i in images}
    # 사용자가 탐색기에서 옮긴 사진은 내용이 같다. 라벨을 이어 붙여 다시 과금되지 않게 한다
    vanished: dict[str, list[int]] = defaultdict(list)
    if not report.unreadable_dirs:
        for rel, row in known.items():
            if rel not in present and row["sha256"]:
                vanished[row["sha256"]].append(row["id"])
    todo: list[_Found] = []
    for item in images:
        old = known.get(item.rel)
        if item.unchecked and old and old["status"] == "ok":
            report.failed += 1  # 잠깐 못 읽은 것일 수 있다. 상태를 바꾸면 묶음 대표가 바뀌어 다시 과금된다
        elif item.cloud and config.skip_cloud_only:
            report.cloud_only += 1
            _save_status(store, item, "cloud_only", "클라우드에만 있는 파일이라 내려받지 않고 건너뜀")
        elif old and (old["size"], old["mtime_ns"]) == (item.size, item.mtime_ns) and old["status"] == "ok":
            report.unchanged += 1
        else:
            todo.append(item)

    def work(item: _Found) -> tuple[_Found, str | None, ImageFacts | None, str | None]:
        try:
            return item, sha256_file(item.path), analyze_image(item.path), None
        except Exception as exc:  # 손상 파일 하나가 전체 스캔을 멈추면 안 된다
            return item, None, None, f"{type(exc).__name__}: {exc}"[:200]

    done = 0
    with ThreadPoolExecutor(config.workers) as pool:
        for start in range(0, len(todo), 256):
            batch = list(pool.map(work, todo[start : start + 256]))
            with store.tx():
                for item, sha, facts, error in batch:
                    if facts is None or sha is None:
                        report.failed += 1
                        _save_status(store, item, "error", error or "읽기 실패")
                    else:
                        report.analyzed += 1
                        if item.rel not in known and vanished.get(sha):
                            store.db.execute("UPDATE photos SET rel_path=? WHERE id=?", (item.rel, vanished[sha].pop()))
                            report.relocated += 1
                        _save_photo(store, item, sha, facts, config)
            done += len(batch)
            if progress:
                progress(done, len(todo))

    gone = [r["rel_path"] for r in store.rows("SELECT rel_path FROM photos") if r["rel_path"] not in present]
    links = set(report.skipped_links)
    linked = [rel for rel in gone if links.intersection((rel, *(p.as_posix() for p in PurePosixPath(rel).parents)))]
    if linked:  # 사라진 것이 아니라 이제 링크 너머에 있다. 다루지는 않되 사람이 붙인 라벨은 남긴다
        with store.tx() as db:
            db.executemany(
                """UPDATE photos SET status='linked', error='링크로 연결된 위치라 다루지 않음', is_rep=0, cluster_id=NULL,
                   duplicate_of=NULL WHERE rel_path=?""",
                [(rel,) for rel in linked],
            )
        gone = sorted(set(gone) - set(linked))
    if links:
        shown = ", ".join(report.skipped_links[:3]) + (" 등" if len(links) > 3 else "")
        report.warnings.append(
            f"링크(심볼릭 링크, 정션) {len(links):,}개는 따라가지 않았습니다: {shown}. 링크 너머의 사진은 스캔하지 않습니다."
            + (f" 전에 스캔한 {len(linked):,}장은 라벨을 남겨 두고 정리 대상에서 뺐습니다." if linked else "")
        )
    if gone and report.unreadable_dirs:
        report.warnings.append("읽지 못한 폴더가 있어 사라진 파일을 목록에서 지우지 않았습니다.")
    else:
        with store.tx() as db:
            db.executemany("DELETE FROM photos WHERE rel_path = ?", [(rel,) for rel in gone])
        report.removed = len(gone)
    with store.tx() as db:
        db.execute("UPDATE photos SET companions = '[]'")
        db.executemany(
            "UPDATE photos SET companions = ? WHERE rel_path = ?",
            [(json.dumps(v, ensure_ascii=False), k) for k, v in companions.items() if v],
        )

    cluster_photos(store, config)
    store.set_meta("scan_state", "complete")
    report.duplicates = store.scalar("SELECT count(*) FROM photos WHERE duplicate_of IS NOT NULL")
    report.representatives = store.scalar("SELECT count(*) FROM photos WHERE status = 'ok' AND is_rep = 1")
    report.clusters = store.scalar(
        "SELECT count(*) FROM (SELECT 1 FROM photos WHERE status='ok' GROUP BY cluster_id HAVING count(*) > 1)"
    )
    if any(entry.name.lower().endswith(".lrcat") for entry, _ in walk_tree(root)):
        report.warnings.append(
            "Lightroom 카탈로그(.lrcat)가 있습니다. 여기서 파일을 옮기면 카탈로그의 연결이 끊깁니다."
        )
    if not HEIF_AVAILABLE and report.unsupported.keys() & {".heic", ".heif"}:
        report.warnings.append("HEIC 파일은 건너뛰었습니다. pip install pillow-heif 후 다시 스캔하면 포함됩니다.")
    return report


def _save_status(store: Store, item: _Found, status: str, error: str) -> None:
    with store.tx() as db:
        db.execute(
            """INSERT INTO photos (rel_path, size, mtime_ns, status, error, is_rep) VALUES (?,?,?,?,?,0)
               ON CONFLICT(rel_path) DO UPDATE SET size=excluded.size, mtime_ns=excluded.mtime_ns,
               status=excluded.status, error=excluded.error, is_rep=0, cluster_id=NULL, duplicate_of=NULL""",
            (item.rel, item.size, item.mtime_ns, status, error),
        )


def blur_level(score: float, config: StudioConfig) -> str:
    return "blurred" if score < config.blur_bad else "soft" if score < config.blur_soft else "sharp"


def _save_photo(store: Store, item: _Found, sha: str, f: ImageFacts, config: StudioConfig) -> None:
    values: dict[str, Any] = {
        "size": item.size, "mtime_ns": item.mtime_ns, "sha256": sha, "width": f.width, "height": f.height,
        "format": f.format, "captured_at": f.captured_at, "camera": f.camera, "lens": f.lens, "focal": f.focal,
        "fnumber": f.fnumber, "iso": f.iso, "exposure": f.exposure, "has_gps": int(f.has_gps),
        "phash": f"{f.phash:016x}", "dhash": f"{f.dhash:016x}",
        "fine_hash": f"{f.fine:064x}", "mean_rgb": json.dumps(f.mean_rgb),
        "texture": f.texture, "sharpness": f.sharpness, "blur_level": blur_level(f.sharpness, config),
        "clipped": f.clipped, "status": "ok", "error": None,
    }  # fmt: skip
    cols = ", ".join(values)
    marks = ", ".join("?" for _ in values)
    updates = ", ".join(f"{c}=excluded.{c}" for c in values)
    with store.tx() as db:
        old = db.execute("SELECT id, sha256 FROM photos WHERE rel_path = ?", (item.rel,)).fetchone()
        db.execute(
            f"INSERT INTO photos (rel_path, {cols}) VALUES (?, {marks}) ON CONFLICT(rel_path) DO UPDATE SET {updates}",
            (item.rel, *values.values()),
        )
        if old and old["sha256"] and old["sha256"] != sha:  # 내용이 바뀌면 예전 라벨은 무효
            for table in ("labels", "failures", "decisions", "gold"):
                db.execute(f"DELETE FROM {table} WHERE photo_id = ?", (old["id"],))


# --- 묶기 -----------------------------------------------------------------------------


def _popcount(values: np.ndarray) -> np.ndarray:
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(values)
    raw = values.view(np.uint8).reshape(*values.shape, 8)
    return _POP8[raw].sum(axis=-1)


_POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _seconds(text: str | None) -> float:
    if not text:
        return float("nan")
    try:
        return datetime.fromisoformat(text).timestamp()
    except ValueError:
        return float("nan")


def find_clusters(
    phash: np.ndarray, dhash: np.ndarray, fine: np.ndarray, times: np.ndarray, rgb: np.ndarray, aspect: np.ndarray,
    texture: np.ndarray, config: StudioConfig,
) -> list[list[int]]:  # fmt: skip
    """완전 연결(complete linkage) 묶기. 모든 구성원이 서로 비슷할 때만 합쳐 연쇄 확장을 막는다."""
    n = len(phash)
    usable = texture >= 4.0  # 단색에 가까운 이미지는 해시가 무의미하다

    widest = max(config.near_phash, config.burst_phash)

    def linked(i: int, others: np.ndarray) -> np.ndarray:
        dp = _popcount(phash[others] ^ phash[i])
        dd = _popcount(dhash[others] ^ dhash[i])
        same_shape = np.abs(aspect[others] - aspect[i]) / np.maximum(aspect[others], aspect[i]) < 0.05
        close_color = np.abs(rgb[others] - rgb[i]).max(axis=1) <= 24
        df = _popcount(fine[others] ^ fine[i]).sum(axis=1, dtype=np.int32)
        near = (dp <= config.near_phash) & (dd <= config.near_phash + 4) & (df <= config.near_fine)
        with np.errstate(invalid="ignore"):
            burst = (np.abs(times[others] - times[i]) <= config.burst_seconds) & (dp <= config.burst_phash)
        return (near | burst) & same_shape & close_color & usable[others] & usable[i]

    pairs: list[tuple[int, int, int]] = []
    for i in range(n - 1):
        others = np.flatnonzero(_popcount(phash[i + 1 :] ^ phash[i]) <= widest) + i + 1  # 싼 조건으로 먼저 거른다
        if not len(others):
            continue
        for j in others[linked(i, others)]:
            pairs.append((hamming(int(phash[i]), int(phash[j])), i, int(j)))
    pairs.sort()

    owner = list(range(n))
    groups: dict[int, list[int]] = {i: [i] for i in range(n)}
    for _, i, j in pairs:
        a, b = owner[i], owner[j]
        if a == b or len(groups[a]) + len(groups[b]) > config.max_cluster:
            continue
        members_b = np.array(groups[b])
        if all(bool(linked(u, members_b).all()) for u in groups[a]):
            for v in groups[b]:
                owner[v] = a
            groups[a].extend(groups.pop(b))
    return [sorted(g) for g in groups.values()]


def _primary_key(row: Any) -> tuple[bool, int, str]:
    name = row["rel_path"].rpartition("/")[2].casefold()
    looks_copied = any(mark in name for mark in ("(1)", "(2)", "복사본", " copy", "중복"))
    return looks_copied, len(row["rel_path"]), row["rel_path"]


def cluster_photos(store: Store, config: StudioConfig) -> None:
    rows = store.rows("SELECT * FROM photos WHERE status = 'ok' ORDER BY id")
    # 이미 라벨을 산 사진이 대표로 남아야 새 컷이 끼어들어도 다시 과금되지 않는다
    paid = {r[0] for r in store.rows("SELECT DISTINCT photo_id FROM labels")}
    by_sha: dict[str, list[Any]] = defaultdict(list)
    for row in rows:
        by_sha[row["sha256"]].append(row)
    duplicate_of: dict[int, int] = {}
    for group in by_sha.values():
        group.sort(key=lambda r: (r["id"] not in paid, *_primary_key(r)))
        for extra in group[1:]:
            duplicate_of[extra["id"]] = group[0]["id"]

    unique = [r for r in rows if r["id"] not in duplicate_of]
    assign: dict[int, tuple[int, int]] = {}
    if unique:
        clusters = find_clusters(
            np.array([int(r["phash"], 16) for r in unique], dtype=np.uint64),
            np.array([int(r["dhash"], 16) for r in unique], dtype=np.uint64),
            np.array(
                [[int(r["fine_hash"][k : k + 16], 16) for k in range(0, 64, 16)] for r in unique], dtype=np.uint64
            ),
            np.array([_seconds(r["captured_at"]) for r in unique]),
            np.array([json.loads(r["mean_rgb"]) for r in unique], dtype=np.int16),
            np.array([r["width"] / max(1, r["height"]) for r in unique]),
            np.array([r["texture"] for r in unique]),
            config,
        )
        for members in clusters:
            people = [unique[i] for i in members]
            rep = max(people, key=lambda r: (r["id"] in paid, r["sharpness"], r["width"] * r["height"], -r["id"]))
            for row in people:
                assign[row["id"]] = (rep["id"], int(row["id"] == rep["id"]))
    for extra, primary in duplicate_of.items():
        assign[extra] = (assign[primary][0], 0)
    with store.tx() as db:
        db.executemany(
            "UPDATE photos SET cluster_id=?, is_rep=?, duplicate_of=?, blur_level=? WHERE id=?",
            [(*assign[r["id"]], duplicate_of.get(r["id"]), blur_level(r["sharpness"], config), r["id"]) for r in rows],
        )


def thumb_path(workspace: Workspace, sha: str, edge: int) -> Path:
    return workspace.thumbs / sha[:2] / f"{sha}_{edge}.jpg"


def ensure_thumb(workspace: Workspace, root: Path, row: Any, edge: int) -> Path:
    return make_thumbnail(root / row["rel_path"], thumb_path(workspace, row["sha256"], edge), edge)
