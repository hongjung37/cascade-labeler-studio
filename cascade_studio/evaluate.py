"""골드셋 평가: Macro-F1, 혼동 행렬, ECE, 위험-커버리지, 장당 비용, 신뢰도 보정."""

from __future__ import annotations

import json
import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from cascade_studio.cascade import Cascade, decide
from cascade_studio.config import StudioConfig
from cascade_studio.errors import StudioError
from cascade_studio.schema import Taxonomy
from cascade_studio.store import Store, now_iso


@dataclass(frozen=True)
class Metrics:
    n: int
    accuracy: float
    macro_f1: float
    macro_f1_ci: tuple[float, float]
    per_class: list[dict[str, Any]]
    labels: list[str]
    confusion: list[list[int]]


def confusion_matrix(truth: Sequence[str], pred: Sequence[str], labels: Sequence[str]) -> list[list[int]]:
    index = {label: i for i, label in enumerate(labels)}
    matrix = [[0] * len(labels) for _ in labels]
    for t, p in zip(truth, pred, strict=True):
        matrix[index[t]][index[p]] += 1
    return matrix


def _per_class(matrix: list[list[int]], labels: Sequence[str]) -> list[dict[str, Any]]:
    rows = []
    for i, label in enumerate(labels):
        tp = matrix[i][i]
        support = sum(matrix[i])
        predicted = sum(row[i] for row in matrix)
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append({"label": label, "precision": precision, "recall": recall, "f1": f1, "support": support,
                     "predicted": predicted})  # fmt: skip
    return rows


def macro_f1(truth: Sequence[str], pred: Sequence[str]) -> float:
    """정답이나 예측에 한 번이라도 나온 클래스의 평균(sklearn 기본값과 같은 정의)."""
    labels = sorted(set(truth) | set(pred))
    if not labels:
        return 0.0
    return sum(r["f1"] for r in _per_class(confusion_matrix(truth, pred, labels), labels)) / len(labels)


def score(truth: Sequence[str], pred: Sequence[str], order: Sequence[str]) -> Metrics:
    if not truth:
        raise StudioError("평가할 골드 라벨이 없습니다. 골드셋 모드에서 먼저 라벨을 달아 주세요.")
    seen = set(truth) | set(pred)
    labels = [x for x in order if x in seen] + sorted(seen - set(order))
    matrix = confusion_matrix(truth, pred, labels)
    rng = random.Random(7)
    n = len(truth)
    draws = []
    for _ in range(400):
        pick = [rng.randrange(n) for _ in range(n)]
        draws.append(macro_f1([truth[i] for i in pick], [pred[i] for i in pick]))
    draws.sort()
    return Metrics(
        n, sum(t == p for t, p in zip(truth, pred, strict=True)) / n, macro_f1(truth, pred),
        (draws[int(0.025 * 400)], draws[int(0.975 * 400) - 1]), _per_class(matrix, labels), labels, matrix,
    )  # fmt: skip


def calibration(conf: Sequence[float], hit: Sequence[bool], bins: int = 10) -> dict[str, Any]:
    """ECE: 구간별 |정확도 - 평균 신뢰도|의 표본 가중 평균."""
    buckets: list[list[tuple[float, bool]]] = [[] for _ in range(bins)]
    for c, h in zip(conf, hit, strict=True):
        buckets[min(bins - 1, int(c * bins))].append((c, h))
    n = len(conf)
    rows, ece = [], 0.0
    for i, bucket in enumerate(buckets):
        if not bucket:
            continue
        mean_conf = sum(c for c, _ in bucket) / len(bucket)
        accuracy = sum(h for _, h in bucket) / len(bucket)
        ece += len(bucket) / n * abs(accuracy - mean_conf)
        rows.append({"low": i / bins, "high": (i + 1) / bins, "n": len(bucket), "confidence": mean_conf,
                     "accuracy": accuracy})  # fmt: skip
    brier = sum((c - h) ** 2 for c, h in zip(conf, hit, strict=True)) / n if n else 0.0
    return {"ece": ece, "brier": brier, "bins": rows}


def wilson(hits: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = hits / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def fit_calibrator(conf: Sequence[float], hit: Sequence[bool]) -> tuple[float, float]:
    """로짓에 a*x+b를 맞추는 Platt 보정. 표본이 적을 때 튀지 않도록 (1, 0) 쪽으로 약하게 당긴다."""
    xs = [_logit(c) for c in conf]
    a, b, ridge = 1.0, 0.0, 1.0
    for _ in range(50):
        ga, gb = ridge * (a - 1), ridge * b * 0.1
        haa, hab, hbb = ridge, 0.0, ridge * 0.1
        for x, h in zip(xs, hit, strict=True):
            p = _sigmoid(a * x + b)
            w = p * (1 - p)
            ga += (p - h) * x
            gb += p - h
            haa, hab, hbb = haa + w * x * x, hab + w * x, hbb + w
        det = haa * hbb - hab * hab
        if det < 1e-12:
            break
        da, db = (hbb * ga - hab * gb) / det, (haa * gb - hab * ga) / det
        a, b = a - da, b - db
        if abs(da) + abs(db) < 1e-9:
            break
    return max(0.05, a), b


def _logit(c: float) -> float:
    c = min(0.995, max(0.005, c))
    return math.log(c / (1 - c))


def _sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-max(-40.0, min(40.0, x))))


def load_calibrator(store: Store) -> Callable[[float], float]:
    raw = store.get_meta("calibrator")
    if not raw:
        return lambda c: c
    data = json.loads(raw)
    a, b = float(data["a"]), float(data["b"])
    return lambda c: _sigmoid(a * _logit(c) + b)


# --- 저장소와 연결 ---------------------------------------------------------------------


def draw_gold_sample(store: Store, count: int, seed: int = 11) -> int:
    """모델 결과와 무관하게 무작위로 뽑는다. 검수 큐로 평가하면 어려운 사진만 모여 왜곡된다."""
    ids = [r[0] for r in store.rows("SELECT id FROM photos WHERE status='ok' AND is_rep=1 ORDER BY id")]
    random.Random(seed).shuffle(ids)
    with store.tx() as db:
        have = {r[0] for r in db.execute("SELECT photo_id FROM gold")}
        picked = [i for i in ids if i not in have][: max(0, count - len(have))]
        db.executemany(
            "INSERT INTO gold (photo_id, category, folder, grade, source, created_at) VALUES (?,NULL,NULL,NULL,'human',?)",
            [(i, now_iso()) for i in picked],
        )
    return len(picked)


def _policies(store: Store, config: StudioConfig) -> list[dict[str, Any]]:
    """골드 사진마다 정책별 예측을 다시 계산한다. 사람 검수 결과는 섞지 않는다."""
    labels: dict[int, dict[str, Any]] = {}
    engine_rows = store.rows("SELECT * FROM labels")
    from cascade_studio.cascade import _label_from_row

    for row in engine_rows:
        labels.setdefault(row["photo_id"], {})[row["stage"]] = _label_from_row(row)
    calibrate = load_calibrator(store)
    out = []
    for gold in store.rows(
        """SELECT g.*, p.cluster_id, r.blur_level FROM gold g JOIN photos p ON p.id = g.photo_id
           JOIN photos r ON r.id = p.cluster_id WHERE g.category IS NOT NULL ORDER BY g.photo_id"""
    ):
        mine = labels.get(gold["cluster_id"], {})
        if not ({"s1a", "s1b", "s2"} & set(mine)):
            continue
        args = (mine.get("s1a"), mine.get("s1b"), mine.get("s2"), config)
        raw = decide(*args, blur=gold["blur_level"])
        out.append({"gold": gold, "labels": mine, "cascade": raw,
                    "calibrated": calibrate(raw.confidence)})  # fmt: skip
    return out


def evaluate(store: Store, config: StudioConfig, taxonomy: Taxonomy) -> dict[str, Any]:
    rows = _policies(store, config)
    if not rows:
        raise StudioError("평가할 골드 라벨이 없습니다. 골드셋 모드에서 먼저 라벨을 달아 주세요.")
    truth = [r["gold"]["category"] for r in rows]
    folders = [r["gold"]["folder"] for r in rows]
    grades = [r["gold"]["grade"] for r in rows]
    order = taxonomy.category_keys
    photos = int(store.scalar("SELECT count(*) FROM photos WHERE status='ok'"))
    reps = int(store.scalar("SELECT count(*) FROM photos WHERE status='ok' AND is_rep=1"))
    spend = {r["stage"]: r["c"] for r in store.rows("SELECT stage, sum(cost_usd) c FROM spend GROUP BY stage")}
    used = {r["stage"]: r["n"] for r in store.rows("SELECT stage, count(*) n FROM spend GROUP BY stage")}

    policies = []

    def add(key: str, name: str, subset: list[dict[str, Any]], pick: Callable[[dict[str, Any]], Any],
            cost_per_photo: float) -> None:  # fmt: skip
        if not subset:
            return
        chosen = [pick(r) for r in subset]
        t = [r["gold"]["category"] for r in subset]
        m = score(t, [c.category for c in chosen], order)
        hit = [c.folder == r["gold"]["folder"] for c, r in zip(chosen, subset, strict=True)]
        folder_accuracy = sum(hit) / len(hit)
        policies.append({
            "key": key, "name": name, "n": m.n, "accuracy": m.accuracy, "macro_f1": m.macro_f1,
            "macro_f1_ci": m.macro_f1_ci, "folder_accuracy": folder_accuracy,
            "grade_accuracy": sum(c.grade == r["gold"]["grade"] for c, r in zip(chosen, subset, strict=True)) / len(hit),
            "ece": calibration([c.confidence for c in chosen], hit)["ece"], "cost_per_photo": cost_per_photo,
            "cost_per_correct": cost_per_photo / folder_accuracy if folder_accuracy else None,
        })  # fmt: skip

    def unit(stage: str) -> float:
        return spend.get(stage, 0.0) / used[stage] if used.get(stage) else 0.0

    share = reps / photos if photos else 1.0
    add("s1a", f"1차만 ({config.stage1.model})", [r for r in rows if "s1a" in r["labels"]],
        lambda r: r["labels"]["s1a"], unit("s1a") * share)  # fmt: skip
    cascade_cost = sum(spend.get(s, 0.0) for s in ("s1a", "s1b", "s2")) / photos if photos else 0.0
    add("cascade", "Cascade 전체", rows, lambda r: r["cascade"], cascade_cost)
    add("flagship", f"단독 플래그십 ({config.flagship.model})", [r for r in rows if "flagship" in r["labels"]],
        lambda r: r["labels"]["flagship"], unit("flagship"))  # fmt: skip

    pred = [r["cascade"].category for r in rows]
    main = score(truth, pred, order)
    hit = [
        r["cascade"].folder == f and r["cascade"].category == t for r, f, t in zip(rows, folders, truth, strict=True)
    ]
    raw_conf = [r["cascade"].confidence for r in rows]
    auto = [h for r, h in zip(rows, hit, strict=True) if not r["cascade"].needs_review]
    return {
        "n": len(rows), "is_mock": bool(store.scalar("SELECT max(is_mock) FROM labels")),
        "gold_source": store.scalar("SELECT group_concat(DISTINCT source) FROM gold WHERE category IS NOT NULL"),
        "accuracy": main.accuracy, "macro_f1": main.macro_f1, "macro_f1_ci": main.macro_f1_ci,
        "per_class": main.per_class, "labels": main.labels, "confusion": main.confusion,
        "folder_accuracy": sum(hit) / len(hit),
        "grade_accuracy": sum(r["cascade"].grade == g for r, g in zip(rows, grades, strict=True)) / len(rows),
        "calibration": calibration(raw_conf, hit), "cv_ece": cross_validated_ece(raw_conf, hit),
        "auto_rate": len(auto) / len(rows), "auto_accuracy": sum(auto) / len(auto) if auto else None,
        "auto_accuracy_ci": wilson(sum(auto), len(auto)) if auto else None,
        "risk_coverage": risk_coverage(raw_conf, hit), "policies": policies,
        "cost": {"total": sum(spend.get(s, 0.0) for s in ("s1a", "s1b", "s2")), "per_photo": cascade_cost,
                 "photos": photos, "representatives": reps},
        "audit": audit_summary(store), "calibrator": json.loads(store.get_meta("calibrator") or "null"),
    }  # fmt: skip


def cross_validated_ece(conf: Sequence[float], hit: Sequence[bool], folds: int = 5) -> float | None:
    """보정에 쓴 표본으로 다시 재면 과하게 좋아 보인다. 접어서 남긴 표본으로만 잰다."""
    if len(conf) < 40:
        return None
    order = list(range(len(conf)))
    random.Random(3).shuffle(order)
    adjusted = [0.0] * len(conf)
    for k in range(folds):
        held = set(order[k::folds])
        rest = [i for i in order if i not in held]
        a, b = fit_calibrator([conf[i] for i in rest], [hit[i] for i in rest])
        for i in held:
            adjusted[i] = _sigmoid(a * _logit(conf[i]) + b)
    return float(calibration(adjusted, hit)["ece"])


def risk_coverage(conf: Sequence[float], hit: Sequence[bool]) -> list[dict[str, float]]:
    ranked = sorted(zip(conf, hit, strict=True), key=lambda x: -x[0])
    out: list[dict[str, float]] = []
    wrong = 0
    for i, (c, h) in enumerate(ranked, 1):
        wrong += not h
        if i == len(ranked) or ranked[i][0] != c:
            out.append({"coverage": i / len(ranked), "risk": wrong / i, "threshold": c})
    return out


def audit_summary(store: Store) -> dict[str, Any]:
    """자동 확정분에서 무작위로 뽑아 사람이 본 결과. 라이브러리 전체 정확도의 추정치다."""
    row = store.one(
        "SELECT count(*) n, coalesce(sum(model_agreed),0) ok FROM reviews WHERE was_audit=1 AND undone_at IS NULL"
    )
    n, ok = (row["n"], row["ok"]) if row else (0, 0)
    return {"n": n, "agreed": ok, "rate": ok / n if n else None, "ci": wilson(ok, n) if n else None}


def calibrate_from_gold(store: Store, config: StudioConfig, minimum: int = 40) -> dict[str, Any]:
    rows = _policies(store, config)
    if len(rows) < minimum:
        raise StudioError(f"신뢰도 보정에는 골드 라벨이 {minimum}장 이상 필요합니다(현재 {len(rows)}장).")
    conf = [r["cascade"].confidence for r in rows]
    hit = [r["cascade"].folder == r["gold"]["folder"] for r in rows]
    a, b = fit_calibrator(conf, hit)
    result = {"a": a, "b": b, "n": len(rows), "ece_before": calibration(conf, hit)["ece"],
              "ece_cv": cross_validated_ece(conf, hit), "created_at": now_iso()}  # fmt: skip
    store.set_meta("calibrator", json.dumps(result))
    return result


def benchmark(cascade: Cascade) -> dict[str, Any]:
    """골드셋에 플래그십 기준선을 돌린 뒤 정책을 비교한다."""
    cascade.run_flagship_on_gold()
    return evaluate(cascade.store, cascade.config, cascade.taxonomy)
