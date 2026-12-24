"""사람 검수: 우선순위 큐, 결정 저장, 되돌리기, 골드셋 라벨링."""

from __future__ import annotations

import json
from typing import Any, Literal

from cascade_studio.errors import StudioError
from cascade_studio.schema import GRADES, Taxonomy
from cascade_studio.store import Store, loads, now_iso

QueueMode = Literal["review", "audit", "gold", "done"]
_COLS = ("photo_id", "category", "folder", "grade", "subjects", "confidence", "source", "needs_review", "is_audit",
         "reasons", "priority", "is_mock", "updated_at")  # fmt: skip


def queue(store: Store, mode: QueueMode = "review", limit: int = 60) -> list[dict[str, Any]]:
    where = {
        "review": "d.needs_review = 1",
        "audit": "d.is_audit = 1 AND d.needs_review = 0 AND d.source NOT IN ('human','human_cluster')",
        "gold": "g.photo_id IS NOT NULL AND g.category IS NULL",
        "done": "d.source = 'human'",
    }[mode]
    order = "d.updated_at DESC, d.photo_id" if mode == "done" else "coalesce(d.priority,0) DESC, p.id"
    if mode == "gold":
        order = "g.rowid"
    rows = store.rows(
        f"""SELECT p.*, d.category, d.folder, d.grade, d.subjects, d.confidence, d.source, d.needs_review,
                   d.is_audit, d.reasons, d.priority, d.is_mock,
                   (SELECT count(*) FROM photos m WHERE m.cluster_id = p.cluster_id) AS cluster_size
            FROM photos p LEFT JOIN decisions d ON d.photo_id = p.id LEFT JOIN gold g ON g.photo_id = p.id
            WHERE p.status = 'ok' AND p.is_rep = 1 AND {where} ORDER BY {order} LIMIT ?""",
        (max(1, min(500, limit)),),
    )
    return [_item(store, row, blind=mode == "gold") for row in rows]


def _item(store: Store, row: Any, *, blind: bool) -> dict[str, Any]:
    shot = [(row["captured_at"] or "")[:19].replace("T", " "), row["camera"], row["lens"]]
    numbers = [
        f"{row['focal']:g}mm" if row["focal"] else None, f"F{row['fnumber']:g}" if row["fnumber"] else None,
        f"{row['exposure']}초" if row["exposure"] else None, f"ISO {row['iso']}" if row["iso"] else None,
    ]  # fmt: skip
    item: dict[str, Any] = {
        "id": row["id"], "path": row["rel_path"], "width": row["width"], "height": row["height"],
        "shot": [x for x in shot if x], "exposure": [x for x in numbers if x],
        "sharpness": row["sharpness"], "blur": row["blur_level"], "cluster_size": row["cluster_size"],
        "members": [r[0] for r in store.rows(
            "SELECT id FROM photos WHERE cluster_id=? AND id<>? ORDER BY captured_at, id LIMIT 12",
            (row["cluster_id"], row["id"]))],
        "blind": blind, "decision": None, "opinions": [],
    }  # fmt: skip
    if blind:  # 모델 의견을 먼저 보면 정답이 그쪽으로 끌린다
        return item
    if row["category"]:
        item["decision"] = {
            "category": row["category"], "folder": row["folder"], "grade": row["grade"],
            "subjects": loads(row["subjects"], []), "confidence": row["confidence"], "source": row["source"],
            "reasons": loads(row["reasons"], []), "priority": row["priority"], "is_mock": bool(row["is_mock"]),
        }  # fmt: skip
    item["opinions"] = [
        {"stage": r["stage"], "model": r["model"], "category": r["category"], "folder": r["folder"],
         "grade": r["grade"], "confidence": r["confidence"], "reason": r["reason"],
         "subjects": loads(r["subjects"], [])}
        for r in store.rows(
            """SELECT * FROM labels WHERE photo_id=? AND stage IN ('s1a','s1b','s2')
               ORDER BY CASE stage WHEN 's2' THEN 0 WHEN 's1a' THEN 1 ELSE 2 END""", (row["id"],))
    ]  # fmt: skip
    return item


def _snapshot(store: Store, photo_id: int) -> dict[str, Any] | None:
    row = store.one("SELECT * FROM decisions WHERE photo_id=?", (photo_id,))
    return dict(row) if row else None


def _validate(taxonomy: Taxonomy, category: Any, folder: Any, grade: Any) -> None:
    if category not in taxonomy.category_keys:
        raise StudioError(f"목록에 없는 카테고리입니다: {category}")
    if folder not in taxonomy.folders_of(category):
        raise StudioError(f"'{category}'에 속하지 않는 폴더입니다: {folder}")
    if grade not in GRADES:
        raise StudioError(f"컷 등급은 A, B, C 중 하나여야 합니다: {grade}")


def confirm(
    store: Store, taxonomy: Taxonomy, photo_id: int, category: str, folder: str, grade: str, *,
    apply_to_cluster: bool = True, mode: QueueMode = "review",
) -> int:  # fmt: skip
    """결정을 확정하고 되돌리기 번호를 돌려준다."""
    _validate(taxonomy, category, folder, grade)
    photo = store.one("SELECT * FROM photos WHERE id=? AND status='ok'", (photo_id,))
    if photo is None:
        raise StudioError("사진을 찾을 수 없습니다. 다시 스캔해 주세요.")
    with store.tx() as db:
        before: dict[str, Any] = {"decisions": {}, "gold": None}
        after: dict[str, Any] = {"category": category, "folder": folder, "grade": grade}
        current = _snapshot(store, photo_id)
        if mode == "gold":
            gold = store.one("SELECT * FROM gold WHERE photo_id=?", (photo_id,))
            if gold is None:
                raise StudioError("골드셋에 없는 사진입니다")
            before["gold"] = dict(gold)
            db.execute("UPDATE gold SET category=?, folder=?, grade=?, source='human', created_at=? WHERE photo_id=?",
                       (category, folder, grade, now_iso(), photo_id))  # fmt: skip
        else:
            subjects = (current or {}).get("subjects") or "[]"
            targets = [(photo_id, grade, "human")]
            if apply_to_cluster:
                rank = {"A": 0, "B": 1, "C": 2}
                for m in store.rows(
                    """SELECT p.id, p.blur_level, d.grade, d.source FROM photos p
                       LEFT JOIN decisions d ON d.photo_id=p.id WHERE p.cluster_id=? AND p.id<>?""",
                    (photo["cluster_id"], photo_id),
                ):
                    if m["source"] == "human":
                        continue  # 이미 따로 확정한 컷은 건드리지 않는다
                    own = "C" if m["blur_level"] == "blurred" else grade
                    if m["grade"] and rank[m["grade"]] > rank[own]:
                        own = m["grade"]
                    targets.append((m["id"], own, "human_cluster"))
            for target, own, source in targets:
                before["decisions"][str(target)] = _snapshot(store, target)
                db.execute(
                    "INSERT OR REPLACE INTO decisions VALUES (?,?,?,?,?,?,?,0,0,?,0,0,?)",
                    (target, category, folder, own, subjects, 1.0, source,
                     json.dumps(["직접 확정"] if source == "human" else ["대표 사진과 함께 확정"], ensure_ascii=False),
                     now_iso()),
                )  # fmt: skip
        agreed = bool(current and current["category"] == category and current["folder"] == folder)
        cursor = db.execute(
            """INSERT INTO reviews (photo_id, action, mode, before_json, after_json, model_agreed, was_audit, created_at)
               VALUES (?,?,?,?,?,?,?,?)""",
            (photo_id, "confirm", mode, json.dumps(before, ensure_ascii=False), json.dumps(after, ensure_ascii=False),
             int(agreed), int(bool(mode == "audit" and current and current["is_audit"])), now_iso()),
        )  # fmt: skip
    return int(cursor.lastrowid or 0)


def undo_last(store: Store) -> dict[str, Any] | None:
    """가장 최근 확정 하나를 되돌린다. 묶음에 함께 적용한 것도 같이 되돌린다."""
    with store.tx() as db:
        row = store.one("SELECT * FROM reviews WHERE undone_at IS NULL ORDER BY id DESC LIMIT 1")
        if row is None:
            return None
        before = json.loads(row["before_json"])
        for photo_id, snapshot in before["decisions"].items():
            db.execute("DELETE FROM decisions WHERE photo_id=?", (int(photo_id),))
            exists = db.execute("SELECT 1 FROM photos WHERE id=?", (int(photo_id),)).fetchone()
            if snapshot and exists:
                db.execute(f"INSERT INTO decisions VALUES ({','.join('?' * len(_COLS))})",
                           tuple(snapshot[c] for c in _COLS))  # fmt: skip
        if before["gold"]:
            gold = before["gold"]
            db.execute("UPDATE gold SET category=?, folder=?, grade=?, source=?, created_at=? WHERE photo_id=?",
                       (gold["category"], gold["folder"], gold["grade"], gold["source"], gold["created_at"],
                        gold["photo_id"]))  # fmt: skip
        db.execute("UPDATE reviews SET undone_at=? WHERE id=?", (now_iso(), row["id"]))
    return {"photo_id": row["photo_id"], "mode": row["mode"]}


def counts(store: Store) -> dict[str, int]:
    def n(sql: str) -> int:
        return int(store.scalar(sql) or 0)

    rep = "JOIN photos p ON p.id = d.photo_id WHERE p.status='ok' AND p.is_rep=1"
    return {
        "photos": n("SELECT count(*) FROM photos"),
        "ok": n("SELECT count(*) FROM photos WHERE status='ok'"),
        "errors": n("SELECT count(*) FROM photos WHERE status='error'"),
        "cloud_only": n("SELECT count(*) FROM photos WHERE status='cloud_only'"),
        "representatives": n("SELECT count(*) FROM photos WHERE status='ok' AND is_rep=1"),
        "duplicates": n("SELECT count(*) FROM photos WHERE duplicate_of IS NOT NULL"),
        "decided": n("SELECT count(*) FROM decisions"),
        "review": n(f"SELECT count(*) FROM decisions d {rep} AND d.needs_review=1"),
        "review_photos": n("SELECT count(*) FROM decisions WHERE needs_review=1"),
        "audit": n(f"SELECT count(*) FROM decisions d {rep} AND d.is_audit=1 AND d.needs_review=0 "
                   "AND d.source NOT IN ('human','human_cluster')"),
        "human": n("SELECT count(*) FROM decisions WHERE source='human'"),
        "gold_left": n("SELECT count(*) FROM gold WHERE category IS NULL"),
        "gold_done": n("SELECT count(*) FROM gold WHERE category IS NOT NULL"),
        "escalated": n("SELECT count(*) FROM labels WHERE stage='s2'"),
    }  # fmt: skip
