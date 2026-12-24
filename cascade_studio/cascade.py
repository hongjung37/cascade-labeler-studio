"""Cascade 오케스트레이션: 준비 → 전송 → 수집 → 에스컬레이션 → 결정."""

from __future__ import annotations

import json
import math
import random
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cascade_studio.adapters import LabelRequest, Transport, codec_for
from cascade_studio.adapters.live import read_jsonl
from cascade_studio.config import StageModel, StudioConfig, Workspace
from cascade_studio.cost import TokenEstimate, model_info, request_tokens, token_cost
from cascade_studio.errors import BudgetExceeded, ParseError, StudioError
from cascade_studio.prompts import system_prompt
from cascade_studio.schema import Label, Taxonomy, label_json_schema, parse_label
from cascade_studio.stage0 import ensure_thumb, library_root
from cascade_studio.store import Store, loads, now_iso

STAGES = ("s1a", "s1b", "s2", "flagship")
Log = Callable[[str], None]
_GRADE_RANK = {"A": 0, "B": 1, "C": 2}


@dataclass(frozen=True)
class Decision:
    category: str
    folder: str
    grade: str
    subjects: tuple[str, ...]
    confidence: float
    source: str
    needs_review: bool
    reasons: tuple[str, ...]
    priority: float


@dataclass
class RunReport:
    jobs: int = 0
    labeled: dict[str, int] = field(default_factory=dict)
    failed: dict[str, int] = field(default_factory=dict)
    spent: float = 0.0
    waiting_jobs: int = 0


def escalation_reasons(first: Label | None, second: Label | None, config: StudioConfig) -> list[str]:
    """Stage 2로 올릴 이유. 비어 있으면 1차 결과로 확정한다."""
    if first is None and second is None:
        return ["1차 응답 실패"]
    reasons: list[str] = []
    labels = [x for x in (first, second) if x is not None]
    if first is None:
        reasons.append("1차 응답 실패")
    if first and second:
        if first.category != second.category:
            reasons.append("카테고리 불일치")
        elif first.folder != second.folder:
            reasons.append("폴더 불일치")
        if abs(_GRADE_RANK[first.grade] - _GRADE_RANK[second.grade]) == 2:
            reasons.append("A컷·C컷 의견 충돌")
    if min(x.confidence for x in labels) < config.conf_threshold:
        reasons.append("낮은 신뢰도")
    if any(w.startswith("folder_") for x in labels for w in x.warnings):
        reasons.append("폴더와 카테고리가 맞지 않음")
    return reasons


def decide(
    first: Label | None, second: Label | None, final: Label | None, config: StudioConfig, *,
    blur: str = "sharp", cluster_size: int = 1, calibrate: Callable[[float], float] = lambda c: c,
) -> Decision:  # fmt: skip
    """모델 의견을 하나의 결정으로 합친다. 부수 효과가 없어 평가에서도 그대로 다시 쓴다."""
    raised = escalation_reasons(first, second, config)
    votes = [x for x in (first, second, final) if x is not None]
    if not votes:
        return Decision("기타", "미분류", "B", (), 0.0, "none", True, ("모든 모델이 응답하지 못함",), 100.0)

    review: list[str] = []
    if final is not None:
        chosen, source = final, "auto_s2"
        confidence = calibrate(final.confidence)
        earlier = [x for x in (first, second) if x is not None]
        supported = any((x.category, x.folder) == (final.category, final.folder) for x in earlier)
        if earlier and not supported:
            review.append("재심사 결과가 앞선 의견과 모두 다름")
            if first and second and first.category == second.category != final.category:
                # 기본값은 상위 모델에 둔다. 약한 두 모델은 같은 이유로 함께 틀리기 쉬워 다수결이 더 나빴다(REPORT.md 참고)
                review.append(f"1차 의견 둘은 {first.category}")
        if confidence < config.stage2_accept:
            review.append("재심사 후에도 낮은 신뢰도")
    else:
        chosen = max((x for x in (first, second) if x is not None), key=lambda x: x.confidence)
        source = "auto_s1"
        confidence = calibrate(min(x.confidence for x in votes))
        if raised:
            review.extend(raised)
            review.append("재심사를 받지 못함")

    grade: str = chosen.grade
    notes: list[str] = []
    floor = {"blurred": "C", "soft": "B"}.get(blur)
    if floor and _GRADE_RANK[grade] < _GRADE_RANK[floor]:
        grade = floor
        notes.append(f"로컬 선명도 측정으로 {chosen.grade}→{floor}")

    distinct = len({(x.category, x.folder) for x in votes})
    disagreement = (distinct - 1) / 2
    priority = 0.0
    if review:
        impact = min(1.0, math.log2(max(1, cluster_size)) / 5)
        priority = round(50 * disagreement + 40 * (1 - confidence) + 10 * impact, 2)
    reasons = tuple(dict.fromkeys([*review, *notes] if review else [*raised, *notes]))
    return Decision(
        chosen.category, chosen.folder, grade, chosen.subjects, round(confidence, 4), source, bool(review), reasons,
        priority,
    )  # fmt: skip


class Cascade:
    def __init__(
        self, store: Store, workspace: Workspace, config: StudioConfig, taxonomy: Taxonomy, transport: Transport,
        log: Log = lambda _msg: None,
    ) -> None:  # fmt: skip
        self.store, self.ws, self.config = store, workspace, config
        self.taxonomy, self.transport, self.log = taxonomy, transport, log

    # --- 준비 ----------------------------------------------------------------------

    def stage_model(self, stage: str) -> StageModel:
        models = {"s1a": self.config.stage1, "s1b": self.config.second, "s2": self.config.stage2,
                  "flagship": self.config.flagship}  # fmt: skip
        return models[stage]

    def pending_ids(self, stage: str) -> list[int]:
        """이 단계의 라벨이 필요하고, 진행 중인 작업이 없고, 재시도 한도를 넘지 않은 대표 사진."""
        rows = self.store.rows(
            """SELECT p.id FROM photos p
               LEFT JOIN labels l ON l.photo_id = p.id AND l.stage = :stage
               LEFT JOIN failures f ON f.photo_id = p.id AND f.stage = :stage
               WHERE p.status = 'ok' AND p.is_rep = 1 AND l.photo_id IS NULL
                 AND coalesce(f.attempts, 0) < :limit
                 AND NOT EXISTS (SELECT 1 FROM job_items i JOIN jobs j ON j.id = i.job_id
                                 WHERE i.photo_id = p.id AND j.stage = :stage
                                   AND j.status IN ('ready','submitting','submitted','unknown'))
               ORDER BY p.id""".replace(":stage", "?").replace(":limit", "?"),
            (stage, stage, self.config.max_attempts, stage),
        )
        ids = [r["id"] for r in rows]
        if stage == "s1b":
            if self.config.second_policy == "none":
                return []
            if self.config.second_policy == "uncertain":
                sure = {r[0] for r in self.store.rows(
                    "SELECT photo_id FROM labels WHERE stage='s1a' AND confidence >= ?", (0.9,))}  # fmt: skip
                ids = [i for i in ids if i not in sure]
        elif stage == "s2":
            wanted = set(self.escalation_ids())
            ids = [i for i in ids if i in wanted]
        elif stage == "flagship":  # 비교용이라 골드셋에만 쓴다
            gold = {r[0] for r in self.store.rows(
                """SELECT DISTINCT p.cluster_id FROM gold g JOIN photos p ON p.id = g.photo_id
                   WHERE g.category IS NOT NULL""")}  # fmt: skip
            ids = [i for i in ids if i in gold]
        return ids

    def labels_of(self, photo_id: int) -> dict[str, Label]:
        return {
            r["stage"]: _label_from_row(r)
            for r in self.store.rows("SELECT * FROM labels WHERE photo_id=?", (photo_id,))
        }

    def all_labels(self) -> dict[int, dict[str, Label]]:
        found: dict[int, dict[str, Label]] = {}
        for row in self.store.rows("SELECT * FROM labels"):
            found.setdefault(row["photo_id"], {})[row["stage"]] = _label_from_row(row)
        return found

    def escalation_ids(self) -> list[int]:
        """급한 순서로 자르고, 상한을 넘는 분은 사람 검수로 넘긴다."""
        labels = self.all_labels()
        reps = self.store.rows("SELECT id FROM photos WHERE status='ok' AND is_rep=1 ORDER BY id")
        ranked: list[tuple[float, int]] = []
        for row in reps:
            mine = labels.get(row["id"], {})
            first, second = mine.get("s1a"), mine.get("s1b")
            reasons = escalation_reasons(first, second, self.config)
            if reasons:
                low = min((x.confidence for x in (first, second) if x), default=0.0)
                ranked.append((len(reasons) + 1 - low, row["id"]))
        ranked.sort(key=lambda item: (-item[0], item[1]))
        return [i for _, i in ranked[: math.ceil(self.config.max_escalation * len(reps))]]

    def spent(self) -> float:
        return float(self.store.scalar("SELECT coalesce(sum(cost_usd),0) FROM spend WHERE is_mock=?",
                                       (int(self.transport.is_mock),)))  # fmt: skip

    def committed(self) -> float:
        """아직 정산되지 않은 작업의 예상 비용. 접수 여부가 불확실한 작업도 과금됐을 수 있어 포함한다."""
        return float(self.store.scalar(
            """SELECT coalesce(sum(est_cost),0) FROM jobs
               WHERE status IN ('ready','submitting','submitted','unknown') AND is_mock=?""",
            (int(self.transport.is_mock),)))  # fmt: skip

    def measured_tokens(self) -> dict[str, TokenEstimate]:
        """실제 배치가 20건 이상 돌아온 모델은 가정 대신 실측 평균을 쓴다."""
        rows = self.store.rows(
            """SELECT model, avg(input_tokens) i, avg(output_tokens) o, count(*) n FROM spend
               WHERE is_mock = 0 AND input_tokens > 0 GROUP BY model HAVING n >= 20"""
        )
        return {r["model"]: TokenEstimate(r["i"], r["o"], "measured") for r in rows}

    def estimate(self, stage: str, count: int) -> float:
        model = self.stage_model(stage)
        tokens = self.measured_tokens().get(model.model) or request_tokens(model, self.taxonomy)
        return count * token_cost(model.model, tokens.input, tokens.output, batch=True)

    def outlook(self) -> list[tuple[str, str, int, float]]:
        """앞으로 보낼 수 있는 최대량: (단계, 모델, 건수, 비용). 동의를 받을 때 전부 보여 준다."""
        reps = int(self.store.scalar("SELECT count(*) FROM photos WHERE status='ok' AND is_rep=1"))
        done = int(self.store.scalar("SELECT count(*) FROM labels WHERE stage='s2'"))
        first = len(self.pending_ids("s1a"))
        if self.config.second_policy == "none":
            second = 0
        elif self.config.second_policy == "uncertain" and first:
            second = reps
        else:
            second = len(self.pending_ids("s1b"))
        cap = max(0, math.ceil(self.config.max_escalation * reps) - done)
        settled = (
            not first
            and not second
            and not self.store.scalar(
                "SELECT count(*) FROM jobs WHERE stage IN ('s1a','s1b') AND status NOT IN ('done','failed','discarded')"
            )
        )
        third = len(self.pending_ids("s2")) if settled else cap
        return [
            (stage, self.stage_model(stage).model, n, self.estimate(stage, n))
            for stage, n in (("s1a", first), ("s1b", second), ("s2", third)) if n
        ]  # fmt: skip

    def prepare(self, stage: str) -> list[int]:
        """JSONL 배치 파일을 만든다. 용량·건수 상한에 맞춰 나누고 예산을 먼저 확인한다."""
        if self.store.get_meta("scan_state") != "complete":
            raise StudioError(
                "스캔이 끝나지 않았습니다. 묶음을 정하기 전에 보내면 비용이 늘어나니 scan을 다시 실행해 주세요."
            )
        ids = self.pending_ids(stage)
        if not ids:
            return []
        model = self.stage_model(stage)
        provider = model_info(model.model)["provider"]
        codec = codec_for(provider)
        expected = self.estimate(stage, len(ids))
        total = self.spent() + self.committed() + expected
        if total > self.config.budget_usd:
            raise BudgetExceeded(
                f"{stage} {len(ids):,}건을 보내면 누적 예상 비용이 ${total:.2f}로 상한 ${self.config.budget_usd:.2f}를 "
                "넘습니다. config.json의 budget_usd를 올리거나 대상을 줄여 주세요."
            )
        self.ws.ensure()
        root = library_root(self.store)
        rows = {r["id"]: r for r in self.store.rows("SELECT * FROM photos WHERE status='ok' AND is_rep=1")}
        attempts = {r["photo_id"]: r["attempts"] for r in self.store.rows(
            "SELECT photo_id, attempts FROM failures WHERE stage=?", (stage,))}  # fmt: skip
        system, schema = system_prompt(self.taxonomy), label_json_schema(self.taxonomy)

        def thumb(photo_id: int) -> tuple[int, Path | None, str]:
            try:
                return photo_id, ensure_thumb(self.ws, root, rows[photo_id], model.edge), ""
            except Exception as exc:
                return photo_id, None, f"썸네일 실패: {type(exc).__name__}"

        job_ids: list[int] = []
        serial = int(self.store.scalar("SELECT coalesce(max(id),0) FROM jobs"))
        items: list[tuple[str, int]] = []
        handle = None
        path = Path()
        size = 0

        def close_job() -> None:
            nonlocal handle, items, size
            if handle is None:
                return
            handle.close()
            handle = None
            with self.store.tx() as db:
                cursor = db.execute(
                    """INSERT INTO jobs (stage, provider, model, status, input_path, requests, est_cost, is_mock,
                       created_at, updated_at) VALUES (?,?,?,'ready',?,?,?,?,?,?)""",
                    (stage, provider, model.model, path.name, len(items), self.estimate(stage, len(items)),
                     int(self.transport.is_mock), now_iso(), now_iso()),
                )  # fmt: skip
                job_id = int(cursor.lastrowid or 0)
                db.executemany(
                    "INSERT INTO job_items (job_id, custom_id, photo_id) VALUES (?,?,?)",
                    [(job_id, cid, pid) for cid, pid in items],
                )
            job_ids.append(job_id)
            items, size = [], 0

        with ThreadPoolExecutor(self.config.workers) as pool:
            for start in range(0, len(ids), 128):  # 한꺼번에 메모리에 올리지 않는다
                for photo_id, image, error in pool.map(thumb, ids[start : start + 128]):
                    if image is None:
                        self._fail(photo_id, stage, error)
                        continue
                    row = rows[photo_id]
                    custom_id = f"{stage}-{photo_id}-{row['sha256'][:12]}-{attempts.get(photo_id, 0)}"
                    request = LabelRequest(custom_id, image, {"sharpness": row["blur_level"]})
                    line = json.dumps(codec.encode(request, model, system, schema), ensure_ascii=False) + "\n"
                    weight = len(line.encode("utf-8"))
                    if handle and (size + weight > codec.max_file_bytes or len(items) >= codec.max_requests):
                        close_job()
                    if handle is None:
                        serial += 1
                        path = self.ws.batches / f"{stage}_{serial:05d}.jsonl"
                        handle = path.open("w", encoding="utf-8", newline="\n")
                    handle.write(line)
                    items.append((custom_id, photo_id))
                    size += weight
        close_job()
        return job_ids

    # --- 전송과 수집 ---------------------------------------------------------------

    def submit(self, job_id: int) -> None:
        job = self.store.one("SELECT * FROM jobs WHERE id=?", (job_id,))
        if job is None or job["status"] != "ready":
            return
        with self.store.tx() as db:  # 전송 직전에 표시해 두어 중단 후 재실행해도 두 번 과금되지 않게 한다
            db.execute("UPDATE jobs SET status='submitting', updated_at=? WHERE id=?", (now_iso(), job_id))
        try:
            remote = self.transport.submit(self.ws.batches / job["input_path"], job["provider"], job["model"])
        except StudioError:
            self._set_job(job_id, "ready", None)
            raise
        except Exception as exc:
            self._set_job(job_id, "unknown", f"{type(exc).__name__}: {exc}"[:300])
            raise StudioError(
                f"작업 {job_id} 전송 중 오류가 났습니다({type(exc).__name__}). 이미 접수됐을 수 있어 자동으로 다시 보내지 "
                "않습니다. 제공사 콘솔에서 확인한 뒤 jobs --retry 또는 --discard로 정리해 주세요."
            ) from exc
        with self.store.tx() as db:
            db.execute("UPDATE jobs SET status='submitted', remote_id=?, updated_at=? WHERE id=?",
                       (remote, now_iso(), job_id))  # fmt: skip

    def settle_job(self, job_id: int, *, retry: bool) -> None:
        """접수 여부를 알 수 없는 작업을 사용자가 확인한 뒤 정리한다."""
        job = self.store.one("SELECT status FROM jobs WHERE id=?", (job_id,))
        if job is None or job["status"] not in ("submitting", "unknown", "ready"):
            raise StudioError(f"작업 {job_id}는 정리할 수 있는 상태가 아닙니다")
        self._set_job(job_id, "ready" if retry else "discarded", None)

    def _set_job(self, job_id: int, status: str, error: str | None) -> None:
        with self.store.tx() as db:
            db.execute("UPDATE jobs SET status=?, error=?, updated_at=? WHERE id=?", (status, error, now_iso(), job_id))

    def collect(self) -> RunReport:
        """끝난 작업을 모두 내려받아 반영한다. 여러 번 불러도 결과가 같다."""
        report = RunReport()
        for job in self.store.rows("SELECT * FROM jobs WHERE status='submitted' AND is_mock=? ORDER BY id",
                                   (int(self.transport.is_mock),)):  # fmt: skip
            state, note = self.transport.poll(job["remote_id"], job["provider"])
            if state == "pending":
                report.waiting_jobs += 1
                continue
            if state == "failed":
                self._set_job(job["id"], "failed", note)
                with self.store.tx():
                    for item in self.store.rows("SELECT photo_id FROM job_items WHERE job_id=?", (job["id"],)):
                        self._fail(item["photo_id"], job["stage"], note or "배치 실패")
                report.failed[job["stage"]] = report.failed.get(job["stage"], 0) + job["requests"]
                continue
            output = self.ws.batches / (Path(job["input_path"]).stem + ".out.jsonl")
            self.transport.fetch(job["remote_id"], job["provider"], output)
            self.ingest(job["id"], output, report)
            if note:
                self.log(f"작업 {job['id']}: {note}")
        report.spent = self.spent()
        return report

    def ingest(self, job_id: int, output: Path, report: RunReport | None = None) -> RunReport:
        report = report or RunReport()
        job = self.store.one("SELECT * FROM jobs WHERE id=?", (job_id,))
        if job is None:
            raise StudioError(f"작업 {job_id}를 찾을 수 없습니다")
        codec = codec_for(job["provider"])
        lines, broken = read_jsonl(output)
        waiting = {r["custom_id"]: r["photo_id"] for r in self.store.rows(
            "SELECT custom_id, photo_id FROM job_items WHERE job_id=? AND state='pending'", (job_id,))}  # fmt: skip
        shas = {r["id"]: r["sha256"] for r in self.store.rows("SELECT id, sha256 FROM photos")}
        good = bad = 0
        with self.store.tx() as db:
            for line in lines:
                try:
                    answer = codec.decode(line)
                except ParseError:
                    broken += 1
                    continue
                photo_id = waiting.pop(answer.custom_id, None)
                if photo_id is None:
                    continue  # 이 작업의 요청이 아니거나 이미 처리한 줄
                cost = token_cost(job["model"], answer.input_tokens, answer.output_tokens, batch=True)
                label: Label | None = None
                error = answer.error
                if error is None:
                    try:
                        label = parse_label(answer.text, self.taxonomy)
                    except ParseError as exc:
                        error = str(exc)
                db.execute(
                    """INSERT INTO spend (stage, model, input_tokens, output_tokens, cost_usd, is_mock, ok, created_at)
                       VALUES (?,?,?,?,?,?,?,?)""",
                    (job["stage"], job["model"], answer.input_tokens, answer.output_tokens, cost, job["is_mock"],
                     int(label is not None), now_iso()),
                )  # fmt: skip
                sha12 = answer.custom_id.split("-")[2]
                if not (shas.get(photo_id) or "").startswith(sha12):
                    state = "stale"  # 보낸 뒤 사진이 바뀌었으면 라벨을 버린다
                elif label is None:
                    self._fail(photo_id, job["stage"], error or "알 수 없는 오류")
                    state, bad = "failed", bad + 1
                else:
                    db.execute(
                        """INSERT OR REPLACE INTO labels VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (photo_id, job["stage"], job["model"], shas[photo_id], label.category, label.folder,
                         label.grade, json.dumps(label.subjects, ensure_ascii=False), label.confidence, label.reason,
                         json.dumps(label.warnings), answer.input_tokens, answer.output_tokens, cost, job["is_mock"],
                         now_iso()),
                    )  # fmt: skip
                    db.execute("DELETE FROM failures WHERE photo_id=? AND stage=?", (photo_id, job["stage"]))
                    state, good = "done", good + 1
                db.execute("UPDATE job_items SET state=? WHERE job_id=? AND custom_id=?",
                           (state, job_id, answer.custom_id))  # fmt: skip
            for custom_id, photo_id in waiting.items():
                self._fail(photo_id, job["stage"], "결과 파일에 응답이 없음")
                db.execute("UPDATE job_items SET state='missing' WHERE job_id=? AND custom_id=?", (job_id, custom_id))
                bad += 1
            db.execute("UPDATE jobs SET status='done', output_path=?, updated_at=? WHERE id=?",
                       (output.name, now_iso(), job_id))  # fmt: skip
        stage = job["stage"]
        report.jobs += 1
        report.labeled[stage] = report.labeled.get(stage, 0) + good
        report.failed[stage] = report.failed.get(stage, 0) + bad
        if broken:
            self.log(f"작업 {job_id}: 읽을 수 없는 줄 {broken}개. 해당 요청은 재시도 대상입니다.")
        return report

    def _fail(self, photo_id: int, stage: str, error: str) -> None:
        with self.store.tx() as db:
            if db.execute("SELECT 1 FROM photos WHERE id=?", (photo_id,)).fetchone():
                db.execute(
                    """INSERT INTO failures VALUES (?,?,1,?) ON CONFLICT(photo_id, stage)
                       DO UPDATE SET attempts = attempts + 1, error = excluded.error""",
                    (photo_id, stage, error),
                )

    # --- 진행 ----------------------------------------------------------------------

    def next_stage(self) -> str | None:
        """지금 보낼 수 있는 단계. 앞 단계가 진행 중이면 기다린다."""
        busy = {r[0] for r in self.store.rows(
            "SELECT DISTINCT stage FROM jobs WHERE status IN ('ready','submitting','submitted','unknown')")}  # fmt: skip
        if self.pending_ids("s1a"):
            return "s1a"
        if self.config.second_policy != "uncertain" or "s1a" not in busy:
            if self.pending_ids("s1b"):
                return "s1b"
        if busy & {"s1a", "s1b"}:
            return None
        return "s2" if self.pending_ids("s2") else None

    def advance(self) -> RunReport:
        """수집 → 다음 단계 전송 → 결정 갱신을 한 번 진행한다."""
        for row in self.store.rows("SELECT id FROM jobs WHERE status='ready' AND is_mock=? ORDER BY id",
                                   (int(self.transport.is_mock),)):  # fmt: skip
            self.submit(row["id"])  # 지난 실행에서 만들어 두고 보내지 못한 작업
        report = self.collect()
        while (stage := self.next_stage()) is not None:
            jobs = self.prepare(stage)
            for job_id in jobs:
                self.submit(job_id)
            self.log(f"{stage}: 배치 {len(jobs)}개 전송")
            if not jobs:
                break
        report.waiting_jobs = int(self.store.scalar("SELECT count(*) FROM jobs WHERE status='submitted'"))
        self.resolve()
        return report

    def run(self, max_rounds: int = 20) -> RunReport:
        """목 모드처럼 결과가 즉시 나오는 전송에서 끝까지 진행한다."""
        total = RunReport()
        for _ in range(max_rounds):
            step = self.advance()
            total.jobs += step.jobs
            for name in ("labeled", "failed"):
                for key, value in getattr(step, name).items():
                    getattr(total, name)[key] = getattr(total, name).get(key, 0) + value
            if not self.transport.is_mock or (step.waiting_jobs == 0 and self.next_stage() is None):
                total.waiting_jobs = step.waiting_jobs
                break
        total.spent = self.spent()
        return total

    def run_flagship_on_gold(self) -> int:
        """비교용 기준선. 골드셋만 단독 플래그십으로 라벨링한다."""
        done = 0
        for _ in range(self.config.max_attempts):
            for job_id in self.prepare("flagship"):
                self.submit(job_id)
            done += self.collect().labeled.get("flagship", 0)
            if not self.transport.is_mock:
                break
        return done

    # --- 결정 ----------------------------------------------------------------------

    def resolve(self) -> None:
        """모델 결과로 결정을 다시 계산한다. 사람이 확정한 결정은 절대 덮어쓰지 않는다."""
        from cascade_studio.evaluate import load_calibrator

        calibrate = load_calibrator(self.store)
        labels = self.all_labels()
        mock = {r[0] for r in self.store.rows("SELECT DISTINCT photo_id FROM labels WHERE is_mock=1")}
        photos = self.store.rows("SELECT * FROM photos WHERE status='ok' AND cluster_id IS NOT NULL")
        clusters: dict[int, list[Any]] = {}
        for row in photos:
            clusters.setdefault(row["cluster_id"], []).append(row)
        human = {r["photo_id"]: r for r in self.store.rows("SELECT * FROM decisions WHERE source='human'")}
        inherited = {
            r["photo_id"] for r in self.store.rows("SELECT photo_id FROM decisions WHERE source='human_cluster'")
        }
        out: list[tuple[Any, ...]] = []
        for rep_id, members in clusters.items():
            mine = labels.get(rep_id, {})
            if not ({"s1a", "s1b", "s2"} & set(mine)) and not self._gave_up(rep_id):
                continue
            rep = next(m for m in members if m["id"] == rep_id)
            base = decide(mine.get("s1a"), mine.get("s1b"), mine.get("s2"), self.config, blur=rep["blur_level"],
                          cluster_size=len(members), calibrate=calibrate)  # fmt: skip
            for row in members:
                if row["id"] in human or row["id"] in inherited:
                    continue
                item = base if row["id"] == rep_id else propagate(base, rep, row)
                audit = (
                    not item.needs_review and row["id"] == rep_id
                    and random.Random(f"audit|{row['sha256']}").random() < self.config.audit_rate
                )  # fmt: skip
                out.append(
                    (row["id"], item.category, item.folder, item.grade, json.dumps(item.subjects, ensure_ascii=False),
                     item.confidence, item.source, int(item.needs_review), int(audit),
                     json.dumps(item.reasons, ensure_ascii=False), item.priority, int(rep_id in mock), now_iso())
                )  # fmt: skip
        with self.store.tx() as db:
            db.execute("DELETE FROM decisions WHERE source NOT IN ('human','human_cluster')")
            db.executemany("INSERT OR REPLACE INTO decisions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", out)

    def _gave_up(self, photo_id: int) -> bool:
        row = self.store.one("SELECT max(attempts) n FROM failures WHERE photo_id=?", (photo_id,))
        return bool(row and row["n"] and row["n"] >= self.config.max_attempts)


def propagate(base: Decision, rep: Any, row: Any) -> Decision:
    """대표의 라벨을 묶음에 전파한다. 등급은 그대로 베끼지 않고 자기 선명도로 다시 낮춘다."""
    grade = base.grade
    notes: list[str] = ["중복 파일"] if row["duplicate_of"] else ["묶음 대표의 라벨을 적용"]
    if not row["duplicate_of"]:
        if row["blur_level"] == "blurred":
            grade = "C"
        elif row["sharpness"] < rep["sharpness"] - 8 and grade == "A":
            grade = "B"
            notes.append("대표보다 덜 선명함")
    return Decision(
        base.category, base.folder, grade, base.subjects, base.confidence, "propagated", base.needs_review,
        tuple(notes), 0.0,
    )  # fmt: skip


def _label_from_row(row: Any) -> Label:
    return Label(
        row["category"], row["folder"], row["grade"], tuple(loads(row["subjects"], [])), row["confidence"],
        row["reason"], tuple(loads(row["warnings"], [])),
    )  # fmt: skip
