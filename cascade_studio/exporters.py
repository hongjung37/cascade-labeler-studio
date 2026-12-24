"""CSV, JSONL, Hugging Face ImageFolder 내보내기."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from cascade_studio.config import Workspace
from cascade_studio.errors import StudioError
from cascade_studio.schema import Taxonomy
from cascade_studio.stage0 import ensure_thumb, library_root
from cascade_studio.store import Store, loads

FIELDS = (
    "path", "sha256", "category", "folder", "grade", "subjects", "confidence", "source", "needs_review", "is_mock",
    "captured_at", "camera", "lens", "focal", "fnumber", "exposure", "iso", "sharpness", "blur_level", "cluster_id",
    "duplicate",
)  # fmt: skip


def records(store: Store, *, reviewed_only: bool = False) -> list[dict[str, Any]]:
    extra = "AND d.source IN ('human','human_cluster')" if reviewed_only else ""
    return [
        {
            "path": r["rel_path"],
            "sha256": r["sha256"],
            "category": r["category"],
            "folder": r["folder"],
            "grade": r["grade"],
            "subjects": loads(r["subjects"], []),
            "confidence": r["confidence"],
            "source": r["source"],
            "needs_review": bool(r["needs_review"]),
            "is_mock": bool(r["is_mock"]),
            "captured_at": r["captured_at"],
            "camera": r["camera"],
            "lens": r["lens"],
            "focal": r["focal"],
            "fnumber": r["fnumber"],
            "exposure": r["exposure"],
            "iso": r["iso"],
            "sharpness": r["sharpness"],
            "blur_level": r["blur_level"],
            "cluster_id": r["cluster_id"],
            "duplicate": r["duplicate_of"] is not None,
        }  # fmt: skip
        for r in store.rows(
            f"""SELECT p.*, d.category, d.folder, d.grade, d.subjects, d.confidence, d.source, d.needs_review, d.is_mock
                FROM photos p JOIN decisions d ON d.photo_id = p.id WHERE p.status='ok' {extra} ORDER BY p.rel_path"""
        )
    ]


def _cell(value: Any) -> Any:
    """스프레드시트가 파일 이름을 수식으로 실행하지 않게 막는다."""
    if isinstance(value, list):
        value = "; ".join(value)
    if isinstance(value, str) and value[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + value
    return value


def export_csv(store: Store, workspace: Workspace) -> Path:
    path = workspace.ensure().exports / "labels.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as fh:  # BOM: Excel이 한글을 바로 읽는다
        writer = csv.writer(fh)
        writer.writerow(FIELDS)
        writer.writerows([_cell(r[f]) for f in FIELDS] for r in records(store))
    return path


def export_jsonl(store: Store, workspace: Workspace) -> Path:
    path = workspace.ensure().exports / "labels.jsonl"
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for record in records(store):
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return path


def split_of(cluster_sha: str, test_share: float = 0.1) -> str:
    """연사 묶음을 통째로 한쪽에 넣는다. 비슷한 컷이 train과 test에 갈리면 점수가 부풀려진다."""
    digest = hashlib.sha256(cluster_sha.encode()).digest()
    return "test" if int.from_bytes(digest[:4], "big") / 2**32 < test_share else "train"


def export_huggingface(
    store: Store, workspace: Workspace, taxonomy: Taxonomy, *, edge: int = 768, reviewed_only: bool = False
) -> Path:
    """`load_dataset("imagefolder", data_dir=...)`로 바로 읽히는 폴더를 만든다."""
    rows = [r for r in records(store, reviewed_only=reviewed_only) if not r["needs_review"] and not r["duplicate"]]
    if not rows:
        raise StudioError("내보낼 확정 라벨이 없습니다.")
    root = library_root(store)
    out = workspace.ensure().exports / "huggingface"
    building = out.with_name("huggingface.building")
    if building.exists():
        shutil.rmtree(building)  # 작업 공간 안의 임시 산출물
    cluster_sha = {r["id"]: r["sha256"] for r in store.rows("SELECT id, sha256 FROM photos WHERE is_rep=1")}
    meta: dict[str, list[dict[str, Any]]] = {"train": [], "test": []}
    for r in rows:
        split = split_of(cluster_sha[r["cluster_id"]])
        folder = building / split
        folder.mkdir(parents=True, exist_ok=True)
        name = f"{r['sha256'][:20]}.jpg"
        shutil.copyfile(
            ensure_thumb(workspace, root, {"rel_path": r["path"], "sha256": r["sha256"]}, edge), folder / name
        )
        meta[split].append({
            "file_name": name, "label": r["category"], "folder": r["folder"], "grade": r["grade"],
            "subjects": r["subjects"], "confidence": r["confidence"], "source": r["source"],
        })  # fmt: skip
    for split, items in meta.items():
        if items:
            with (building / split / "metadata.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
                fh.writelines(json.dumps(i, ensure_ascii=False) + "\n" for i in items)
    mock = any(r["is_mock"] for r in rows)
    (building / "README.md").write_text(
        "---\nlanguage: ko\ntask_categories:\n- image-classification\n---\n\n# 사진 라벨 데이터셋\n\n"
        f"- 이미지: 긴 변 {edge}px JPEG, EXIF 없음\n- 분할: train {len(meta['train'])}장, test {len(meta['test'])}장"
        "(같은 연사 묶음은 한쪽에만)\n"
        f"- 카테고리: {', '.join(taxonomy.category_keys)}\n- 원본 경로와 파일 이름은 넣지 않았습니다.\n"
        + ("- 주의: 목 모드로 만든 합성 라벨이 섞여 있습니다. 학습에 쓰지 마세요.\n" if mock else ""),
        encoding="utf-8", newline="\n",
    )  # fmt: skip
    if out.exists():
        shutil.rmtree(out)
    building.rename(out)
    return out
