"""로컬 전용 대시보드 서버. 표준 라이브러리만 쓴다."""

from __future__ import annotations

import json
import mimetypes
import secrets
import shutil
import threading
import traceback
from dataclasses import asdict, replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

from pydantic import ValidationError

from cascade_studio import review
from cascade_studio.cascade import Cascade
from cascade_studio.config import PACKAGE_DIR, StudioConfig, Workspace
from cascade_studio.cost import SimInput, price_book, simulate
from cascade_studio.errors import StudioError
from cascade_studio.evaluate import calibrate_from_gold, draw_gold_sample, evaluate
from cascade_studio.executor import execute, list_manifests, undo
from cascade_studio.exporters import export_csv, export_huggingface, export_jsonl
from cascade_studio.planner import build_plan, tree
from cascade_studio.report import cost_fragment, eval_fragment
from cascade_studio.schema import Taxonomy
from cascade_studio.stage0 import ensure_thumb, library_root
from cascade_studio.store import Store

STATIC = PACKAGE_DIR / "web" / "static"
EDITABLE = {"date_subfolder", "route_c_grade", "file_mode"}
BROWSER_FORMATS = {"JPEG", "PNG", "WEBP", "MPO"}


class Studio:
    """요청 사이에 공유하는 상태."""

    def __init__(self, workspace: Workspace, store: Store, config: StudioConfig, taxonomy: Taxonomy, cascade: Cascade,
                 *, allow_execute: bool) -> None:  # fmt: skip
        self.ws, self.store, self.config, self.taxonomy = workspace, store, config, taxonomy
        self.cascade, self.allow_execute = cascade, allow_execute
        self.token = secrets.token_urlsafe(24)
        self.decoders = threading.Semaphore(4)
        self.write_lock = threading.Lock()

    def state(self) -> dict[str, Any]:
        photos = review.counts(self.store)
        stages = {r["stage"]: r["n"] for r in self.store.rows("SELECT stage, count(*) n FROM labels GROUP BY stage")}
        return {
            "root": self.store.get_meta("root"), "counts": photos, "stages": stages,
            "is_mock": bool(self.store.scalar("SELECT max(is_mock) FROM labels")),
            "spent": self.store.scalar("SELECT coalesce(sum(cost_usd),0) FROM spend"),
            "allow_execute": self.allow_execute,
            "taxonomy": [{"key": c.key, "folders": self.taxonomy.folders_of(c.key)} for c in self.taxonomy.categories],
            "options": {k: getattr(self.config, k) for k in sorted(EDITABLE)},
            "models": {k: v["label"] for k, v in price_book()["models"].items()},
            "chosen": {"stage1": self.config.stage1.model, "second": self.config.second.model,
                       "stage2": self.config.stage2.model, "flagship": self.config.flagship.model},
            "defaults": self.sim_defaults(photos),
            "jobs": [dict(r) for r in self.store.rows(
                "SELECT id, stage, model, status, requests, est_cost, error FROM jobs ORDER BY id DESC LIMIT 30")],
        }  # fmt: skip

    def sim_defaults(self, c: dict[str, int]) -> dict[str, Any]:
        """가능하면 이 라이브러리에서 실제로 나온 비율로 시작한다."""
        base = SimInput()
        if not c["ok"]:
            return {**asdict(base), "source": "가정"}
        reps = max(1, c["representatives"])
        escalated = c["escalated"] / reps if c["escalated"] else base.escalation_rate
        return {**asdict(replace(base, photos=c["ok"], dedupe_rate=round(1 - reps / c["ok"], 3),
                                 escalation_rate=round(escalated, 3))),
                "source": "이 라이브러리"}  # fmt: skip

    def simulate(self, q: dict[str, str]) -> dict[str, Any]:
        def number(name: str, default: float) -> float:
            try:
                return float(q.get(name, default))
            except ValueError as exc:
                raise StudioError(f"{name} 값이 숫자가 아닙니다") from exc

        base = SimInput()
        sim = SimInput(
            int(number("photos", base.photos)), number("dedupe_rate", base.dedupe_rate),
            number("second_rate", base.second_rate), number("escalation_rate", base.escalation_rate),
            q.get("batch", "1") != "0", q.get("on") or None,
        )  # fmt: skip
        config = self.config
        swaps = {name: getattr(config, name).model_copy(update={"model": q[name]})
                 for name in ("stage1", "second", "stage2", "flagship") if q.get(name)}  # fmt: skip
        if swaps:
            config = config.model_copy(update=swaps)
        result = simulate(sim, config, self.taxonomy, self.cascade.measured_tokens())
        return {**result, "html": cost_fragment(result)}

    def plan(self) -> dict[str, Any]:
        plan = build_plan(self.store, self.config)
        moves = [{"src": f.src, "dst": f.dst, "renamed": g.renamed, "photo_id": g.photo_id if i == 0 else None}
                 for g in plan.groups for i, f in enumerate(g.files)]  # fmt: skip
        return {**plan.summary(), "before": tree(plan.before), "after": tree(plan.after), "moves": moves[:3000],
                "moves_total": len(moves),
                "allow_execute": self.allow_execute, "manifests": list_manifests(self.ws)[:20]}  # fmt: skip


class Handler(BaseHTTPRequestHandler):
    studio: Studio
    protocol_version = "HTTP/1.1"
    server_version = "CascadeStudio"

    def log_message(self, format: str, *args: Any) -> None:  # 파일 이름이 터미널에 남지 않게 한다
        return

    def finish(self) -> None:
        try:
            super().finish()
        finally:
            self.studio.store.release()

    # --- 공통 ----------------------------------------------------------------------

    def _send(self, status: int, body: bytes, mime: str, extra: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
                         "frame-ancestors 'none'; base-uri 'none'; form-action 'none'")  # fmt: skip
        for key, value in ({"Cache-Control": "no-store"} | (extra or {})).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, payload: Any, status: int = 200) -> None:
        self._send(status, json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def _trusted_host(self) -> bool:
        """다른 사이트가 DNS를 바꿔 이 서버로 접근하는 것을 막는다."""
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]").lower()
        return host in {"127.0.0.1", "localhost", "::1"}

    def _guard(self, work: Any) -> None:
        try:
            if not self._trusted_host():
                self._json({"error": "허용되지 않은 주소입니다"}, HTTPStatus.FORBIDDEN)
                return
            work()
        except StudioError as exc:
            self._json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except (BrokenPipeError, ConnectionError):
            pass
        except Exception as exc:
            traceback.print_exc()
            self._json({"error": f"서버 오류가 났습니다({type(exc).__name__}). 터미널 기록을 확인해 주세요."},
                       HTTPStatus.INTERNAL_SERVER_ERROR)  # fmt: skip

    def do_GET(self) -> None:
        self._guard(self._get)

    def do_POST(self) -> None:
        self._guard(self._post)

    # --- 읽기 ----------------------------------------------------------------------

    def _get(self) -> None:
        url = urlsplit(self.path)
        q = {k: v[-1] for k, v in parse_qs(url.query).items()}
        path, studio = unquote(url.path), self.studio
        if path == "/":
            page = (STATIC / "index.html").read_text(encoding="utf-8").replace("{{TOKEN}}", studio.token)
            self._send(200, page.encode("utf-8"), "text/html; charset=utf-8")
        elif path in ("/studio.css", "/studio.js"):
            mime = "text/css" if path.endswith("css") else "text/javascript"
            self._send(200, (STATIC / path[1:]).read_bytes(), f"{mime}; charset=utf-8")
        elif path == "/favicon.ico":
            self._send(204, b"", "image/x-icon")
        elif path == "/api/state":
            self._json(studio.state())
        elif path == "/api/queue":
            mode = q.get("mode", "review")
            if mode not in ("review", "audit", "gold", "done"):
                raise StudioError("알 수 없는 검수 목록입니다")
            self._json({"items": review.queue(studio.store, mode, 60), "counts": review.counts(studio.store)})  # type: ignore[arg-type]
        elif path == "/api/simulate":
            self._json(studio.simulate(q))
        elif path == "/api/plan":
            self._json(studio.plan())
        elif path == "/api/eval":
            self._json({"html": eval_fragment(evaluate(studio.store, studio.config, studio.taxonomy))})
        elif path.startswith("/thumb/"):
            self._thumb(path[7:], 384 if q.get("s") == "s" else 1600)
        elif path.startswith("/original/"):
            self._original(path[10:])
        else:
            self._json({"error": "없는 주소입니다"}, HTTPStatus.NOT_FOUND)

    def _photo(self, raw: str) -> Any:
        row = (
            self.studio.store.one("SELECT * FROM photos WHERE id=? AND status='ok'", (raw,)) if raw.isdigit() else None
        )
        if row is None:
            raise StudioError("사진을 찾을 수 없습니다")
        return row

    def _thumb(self, raw: str, edge: int) -> None:
        row = self._photo(raw)
        try:
            with self.studio.decoders:
                target = ensure_thumb(self.studio.ws, library_root(self.studio.store), row, edge)
            body = target.read_bytes()
        except OSError as exc:
            raise StudioError("사진 파일을 열 수 없습니다. 옮겨졌다면 다시 스캔해 주세요.") from exc
        self._send(200, body, "image/jpeg", {"Cache-Control": "private, max-age=3600"})

    def _original(self, raw: str) -> None:
        row = self._photo(raw)
        if row["format"] not in BROWSER_FORMATS:
            self._thumb(raw, 2560)
            return
        path = library_root(self.studio.store) / row["rel_path"]
        try:
            size = path.stat().st_size
            with path.open("rb") as fh:
                self.send_response(200)
                self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "image/jpeg")
                self.send_header("Content-Length", str(size))
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Cache-Control", "private, max-age=600")
                self.end_headers()
                shutil.copyfileobj(fh, self.wfile, 1 << 20)
        except FileNotFoundError as exc:
            raise StudioError("원본 파일이 없습니다. 다시 스캔해 주세요.") from exc

    # --- 쓰기 ----------------------------------------------------------------------

    def _body(self) -> dict[str, Any]:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError as exc:
            raise StudioError("요청 길이가 올바르지 않습니다") from exc
        if not 0 <= length <= 100_000:
            self.close_connection = True
            raise StudioError("요청이 너무 큽니다")
        try:
            data = json.loads(self.rfile.read(length) or b"{}")
        except ValueError as exc:
            raise StudioError("요청 형식이 올바르지 않습니다") from exc
        if not isinstance(data, dict):
            raise StudioError("요청 형식이 올바르지 않습니다")
        return data

    def _post(self) -> None:
        body = self._body()
        if not secrets.compare_digest(self.headers.get("X-Studio-Token") or "", self.studio.token):
            self._json({"error": "화면이 오래됐습니다. 새로고침해 주세요."}, HTTPStatus.FORBIDDEN)
            return
        with self.studio.write_lock:
            self._json(self._act(urlsplit(self.path).path, body))

    def _act(self, path: str, body: dict[str, Any]) -> Any:
        studio, store = self.studio, self.studio.store
        if path == "/api/review":
            if not isinstance(body.get("photo_id"), int):
                raise StudioError("photo_id가 필요합니다")
            review.confirm(store, studio.taxonomy, body["photo_id"], body.get("category", ""), body.get("folder", ""),
                           body.get("grade", ""), apply_to_cluster=bool(body.get("cluster", True)),
                           mode=body["mode"] if body.get("mode") in ("audit", "gold") else "review")  # fmt: skip
            return {"counts": review.counts(store)}
        if path == "/api/undo":
            undone = review.undo_last(store)
            return {"undone": undone, "counts": review.counts(store)}
        if path == "/api/options":
            changes = {k: v for k, v in body.items() if k in EDITABLE}
            try:
                studio.config = StudioConfig.model_validate(studio.config.model_dump() | changes)
            except ValidationError as exc:
                raise StudioError("지원하지 않는 옵션 값입니다") from exc
            studio.cascade.config = studio.config
            studio.ws.save_config(studio.config)
            return studio.plan()
        if path == "/api/execute":
            if not studio.allow_execute:
                raise StudioError(
                    "이 서버는 미리보기 전용입니다. --allow-execute를 붙여 다시 실행하면 정리할 수 있습니다."
                )
            report = execute(store, studio.ws, build_plan(store, studio.config), str(body.get("approval", "")))
            return asdict(report)
        if path == "/api/rollback":
            if not studio.allow_execute:
                raise StudioError(
                    "이 서버는 미리보기 전용입니다. --allow-execute를 붙여 다시 실행하면 되돌릴 수 있습니다."
                )
            return asdict(undo(studio.ws, str(body.get("manifest", "")), store))
        if path == "/api/gold":
            return {"added": draw_gold_sample(store, max(10, min(2000, int(body.get("count", 100))))),
                    "counts": review.counts(store)}  # fmt: skip
        if path == "/api/calibrate":
            result = calibrate_from_gold(store, studio.config)
            studio.cascade.resolve()
            return result
        if path == "/api/export":
            kind = body.get("kind")
            if kind == "csv":
                target: Path = export_csv(store, studio.ws)
            elif kind == "jsonl":
                target = export_jsonl(store, studio.ws)
            elif kind == "huggingface":
                target = export_huggingface(store, studio.ws, studio.taxonomy,
                                            reviewed_only=bool(body.get("reviewed_only")))  # fmt: skip
            else:
                raise StudioError("내보낼 형식을 골라 주세요")
            return {"path": str(target)}
        raise StudioError("없는 주소입니다")


def make_server(studio: Studio, port: int) -> ThreadingHTTPServer:
    handler = type("BoundHandler", (Handler,), {"studio": studio})
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)  # 외부 공개 옵션은 두지 않는다
    server.daemon_threads = True
    return server
