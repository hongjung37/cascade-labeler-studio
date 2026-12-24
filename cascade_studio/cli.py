"""명령줄 진입점: python -m cascade_studio <명령>"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from cascade_studio import __version__, review
from cascade_studio.adapters import MockTransport, Transport
from cascade_studio.adapters.live import LiveTransport, find_key
from cascade_studio.cascade import Cascade
from cascade_studio.config import DEFAULT_WORKSPACE, StudioConfig, Workspace, write_atomic
from cascade_studio.cost import SimInput, simulate
from cascade_studio.errors import StudioError
from cascade_studio.evaluate import benchmark, calibrate_from_gold, draw_gold_sample, evaluate
from cascade_studio.executor import execute, list_manifests, undo
from cascade_studio.exporters import export_csv, export_huggingface, export_jsonl
from cascade_studio.planner import build_plan
from cascade_studio.report import cost_fragment, eval_fragment, pct, standalone, usd
from cascade_studio.schema import Taxonomy, load_taxonomy
from cascade_studio.stage0 import scan
from cascade_studio.store import Store


class App:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.ws = Workspace(args.workspace).ensure()
        self.config: StudioConfig = self.ws.load_config()
        self.taxonomy: Taxonomy = load_taxonomy(self.ws)
        self.store = Store(self.ws.db)

    def cascade(self, mock: bool) -> Cascade:
        transport: Transport = MockTransport(self.ws.truth_file) if mock else LiveTransport()
        return Cascade(self.store, self.ws, self.config, self.taxonomy, transport, print)


def _progress(done: int, total: int) -> None:
    if sys.stderr.isatty() or done == total:
        print(f"\r  분석 {done:,}/{total:,}", end="\n" if done == total else "", file=sys.stderr, flush=True)


def cmd_init(app: App) -> None:
    if not app.ws.config_file.exists():
        app.ws.save_config(app.config)
    if not app.ws.taxonomy_file.exists():
        write_atomic(app.ws.taxonomy_file, json.dumps(app.taxonomy.model_dump(), ensure_ascii=False, indent=2))
    print(f"설정: {app.ws.config_file}\n분류 체계: {app.ws.taxonomy_file}")


def cmd_doctor(app: App) -> None:
    for name in ("openai", "gemini"):
        print(f"{name} API 키: {'있음' if find_key(name) else '없음'}")
    print(f"작업 공간: {app.ws.path}\n사진 폴더: {app.store.get_meta('root') or '아직 스캔 안 함'}")


def cmd_scan(app: App) -> None:
    started = time.perf_counter()
    r = scan(app.store, app.ws, app.args.folder, app.config, _progress)
    print(f"사진 {r.found:,}장: 새로 분석 {r.analyzed:,}, 그대로 {r.unchanged:,}, 읽기 실패 {r.failed:,}"
          f" ({time.perf_counter() - started:.1f}초)")  # fmt: skip
    print(f"완전 중복 {r.duplicates:,}장, 연사·유사 묶음 {r.clusters:,}개 → 라벨링할 대표 {r.representatives:,}장")
    if r.relocated:
        print(f"위치만 바뀐 사진 {r.relocated:,}장은 기존 라벨을 이어서 씁니다")
    if r.companions or r.raw_only:
        print(f"함께 움직일 RAW·XMP {r.companions:,}개, 짝이 없는 RAW {r.raw_only:,}개(건드리지 않음)")
    if r.cloud_only:
        print(f"클라우드에만 있어 건너뛴 사진 {r.cloud_only:,}장")
    for warning in r.warnings:
        print(f"주의: {warning}")
    app.cascade(True).resolve()


def cmd_estimate(app: App) -> None:
    counts = review.counts(app.store)
    if not counts["ok"]:
        raise StudioError("먼저 scan을 실행해 주세요.")
    engine = app.cascade(True)
    sim = SimInput(photos=counts["ok"], dedupe_rate=1 - counts["representatives"] / counts["ok"],
                   escalation_rate=app.args.escalation)  # fmt: skip
    _print_sim(simulate(sim, app.config, app.taxonomy, engine.measured_tokens()))


def _print_sim(result: dict[str, Any]) -> None:
    for s in result["stages"]:
        print(
            f"  {s['label']:<7} {s['model_label']:<22} {s['requests']:>8,}건 × {usd(s['unit_cost'])} = {usd(s['cost'])}"
        )
    print(f"  합계 {usd(result['total'])} (1,000장에 {usd(result['per_photo'] * 1000)})")
    for b in result["baselines"]:
        print(f"  {b['label']} {b['model_label']}: {usd(b['cost'])}, 절감 {pct(b['saving'], 0)}")


def cmd_simulate(app: App) -> None:
    a = app.args
    result = simulate(
        SimInput(a.photos, a.dedupe, a.second, a.escalation, not a.no_batch, a.on), app.config, app.taxonomy
    )
    print(json.dumps(result, ensure_ascii=False, indent=2)) if a.json else _print_sim(result)


def cmd_label(app: App) -> None:
    mock = app.args.mock
    engine = app.cascade(mock)
    other = app.store.scalar("SELECT count(*) FROM labels WHERE is_mock=?", (int(not mock),))
    if other:
        raise StudioError("이 작업 공간에는 다른 모드(목/실제)의 라벨이 있습니다. --workspace를 새로 지정해 주세요.")
    if mock:
        result = engine.run()
    else:
        if engine.next_stage() and not app.args.yes:
            print("외부로 보낼 최대량과 예상 비용입니다.")
            outlook = engine.outlook()
            for stage, model, n, cost in outlook:
                print(f"  {stage:<4} {model:<24} 최대 {n:>7,}장  {usd(cost)}")
            print(
                f"  합계 최대 {usd(sum(x[3] for x in outlook))}, 지금까지 {usd(engine.spent())}, 상한 {usd(app.config.budget_usd)}"
            )
            print(
                "썸네일이 외부 API로 전송되고 비용이 청구됩니다. 위 단계 전체에 동의하면 --yes를 붙여 다시 실행해 주세요."
            )
            return
        result = engine.advance()
        while app.args.wait and result.waiting_jobs:
            print(f"  진행 중인 배치 {result.waiting_jobs}개, {app.args.interval}초 뒤 다시 확인")
            time.sleep(app.args.interval)
            result = engine.advance()
    done = ", ".join(f"{k} {v:,}건" for k, v in result.labeled.items() if v) or "없음"
    failed = sum(result.failed.values())
    print(f"수집한 라벨: {done}" + (f", 실패 {failed:,}건(재시도 포함)" if failed else ""))
    print(f"누적 비용 {usd(result.spent)}" + (" (모의)" if mock else ""))
    if result.waiting_jobs:
        print(f"배치 {result.waiting_jobs}개가 처리 중입니다. 나중에 같은 명령을 다시 실행하면 이어집니다.")
    counts = review.counts(app.store)
    print(f"결정 {counts['decided']:,}장, 검수 대기 {counts['review']:,}건(사진 {counts['review_photos']:,}장)")


def cmd_prepare(app: App) -> None:
    """전송 없이 JSONL만 만든다. 웹 콘솔에서 직접 올리고 ingest로 받을 수 있다."""
    engine = app.cascade(False)
    jobs = engine.prepare(app.args.stage)
    for job_id in jobs:
        row = app.store.one("SELECT * FROM jobs WHERE id=?", (job_id,))
        if row:
            path = app.ws.batches / row["input_path"]
            print(
                f"작업 {job_id}: {path} ({row['requests']:,}건, {path.stat().st_size / 1e6:.1f}MB, 예상 {usd(row['est_cost'])})"
            )
    if not jobs:
        print("보낼 요청이 없습니다.")


def cmd_ingest(app: App) -> None:
    engine = app.cascade(False)
    report = engine.ingest(app.args.job, Path(app.args.file))
    engine.resolve()
    print(f"라벨 {sum(report.labeled.values()):,}건, 실패 {sum(report.failed.values()):,}건")


def cmd_jobs(app: App) -> None:
    if app.args.retry or app.args.discard:
        app.cascade(False).settle_job(app.args.retry or app.args.discard, retry=bool(app.args.retry))
    for r in app.store.rows("SELECT * FROM jobs ORDER BY id"):
        print(
            f"{r['id']:>4} {r['stage']:<9} {r['model']:<24} {r['status']:<11} {r['requests']:>7,}건 {r['error'] or ''}"
        )


def cmd_plan(app: App) -> None:
    plan = build_plan(app.store, app.config)
    s = plan.summary()
    path = app.ws.path / "plan.json"
    write_atomic(path, json.dumps({**s, "groups": [asdict(g) for g in plan.groups]}, ensure_ascii=False, indent=1))
    print(
        f"미리보기: 사진 {s['photos']:,}장(파일 {s['files']:,}개)을 {'이동' if plan.mode == 'move' else '복사'}할 계획입니다. 아직 아무것도 옮기지 않았습니다."
    )
    for reason, n in s["held"].items():
        print(f"  그대로 둠: {reason} {n:,}장")
    for folder, n in sorted(plan.after.items(), key=lambda x: -x[1])[:15]:
        print(f"  {n:>6,}  {folder or '(폴더 밖)'}")
    for m in s["blockers"]:
        print(f"실행 불가: {m}")
    for m in s["warnings"]:
        print(f"주의: {m}")
    print(f"전체 목록: {path}")
    if plan.groups and not plan.blockers:
        print(f"실행하려면: execute --execute --approve {plan.digest}")


def cmd_execute(app: App) -> None:
    if not app.args.execute:
        cmd_plan(app)
        return
    r = execute(app.store, app.ws, build_plan(app.store, app.config), app.args.approve or "")
    print(f"사진 {r.done_photos:,}장, 파일 {r.done_files:,}개 완료, 실패 {len(r.failed):,}건")
    for f in r.failed[:10]:
        print(f"  {f['path']}: {f['error']}")
    if r.stranded:
        print(f"주의: 실패한 묶음의 파일 {len(r.stranded):,}개를 거두지 못해 새 위치에 남아 있습니다.")
        for f in r.stranded:
            print(f"  {f['path']}: {f['error']}")
        print("파일을 열어 둔 프로그램을 닫고 아래 명령으로 이 실행을 되돌려 주세요.")
    print(f"되돌리려면: undo {r.manifest}")


def cmd_undo(app: App) -> None:
    if not app.args.manifest:
        found = list_manifests(app.ws)
        for m in found:
            split = f", 실패한 묶음에서 남은 파일 {m['stranded']:,}개" if m["stranded"] else ""
            print(f"{m['id']}  {m['created_at']}  파일 {m['files']:,}개, 되돌릴 수 있는 파일 {m['remaining']:,}개{split}")
        if not found:
            print("실행 기록이 없습니다.")
        return
    r = undo(app.ws, app.args.manifest, app.store)
    print(f"되돌림 {r.restored:,}개, 이미 제자리 {r.already:,}개, 실패 {len(r.failed):,}개")
    for f in r.failed[:10]:
        print(f"  {f['path']}: {f['error']}")


def cmd_export(app: App) -> None:
    kinds: dict[str, Callable[[], Path]] = {
        "csv": lambda: export_csv(app.store, app.ws), "jsonl": lambda: export_jsonl(app.store, app.ws),
        "huggingface": lambda: export_huggingface(app.store, app.ws, app.taxonomy, reviewed_only=app.args.reviewed_only),
    }  # fmt: skip
    print(kinds[app.args.kind]())


def cmd_gold(app: App) -> None:
    print(
        f"골드 표본 {draw_gold_sample(app.store, app.args.count):,}장을 뽑았습니다. serve의 '골드셋 만들기'에서 라벨을 달아 주세요."
    )


def cmd_eval(app: App) -> None:
    mock = bool(app.store.scalar("SELECT max(is_mock) FROM labels"))
    engine = app.cascade(mock)
    if app.args.flagship and not mock and not app.args.yes:
        n = len(engine.pending_ids("flagship"))
        print(
            f"골드셋 {n:,}장을 {app.config.flagship.model}에 보냅니다. 예상 비용 {usd(engine.estimate('flagship', n))}. --yes를 붙이면 진행합니다."
        )
        return
    if app.args.calibrate:
        calibrate_from_gold(app.store, app.config)
        engine.resolve()
    result = benchmark(engine) if app.args.flagship else evaluate(app.store, app.config, app.taxonomy)
    counts = review.counts(app.store)
    sim = simulate(SimInput(photos=10_000, dedupe_rate=1 - counts["representatives"] / counts["ok"],
                            escalation_rate=counts["escalated"] / counts["representatives"]),
                   app.config, app.taxonomy, engine.measured_tokens())  # fmt: skip
    html = standalone(
        "사진 라벨링 평가 리포트", [("평가", eval_fragment(result)), ("1만 장 비용 추산", cost_fragment(sim))]
    )
    write_atomic(app.ws.path / "eval_report.html", html)
    write_atomic(app.ws.path / "eval_report.json", json.dumps(result, ensure_ascii=False, indent=1))
    print(
        f"골드 {result['n']}장{' (목 모드)' if mock else ''}: Macro-F1 {result['macro_f1']:.3f}, ECE {result['calibration']['ece']:.3f}, 장당 {usd(result['cost']['per_photo'])}"
    )
    for p in result["policies"]:
        print(
            f"  {p['name']}: Macro-F1 {p['macro_f1']:.3f}, 폴더 {pct(p['folder_accuracy'])}, 1,000장 {usd(p['cost_per_photo'] * 1000)}"
        )
    print(f"리포트: {app.ws.path / 'eval_report.html'}")


def cmd_serve(app: App) -> None:
    from cascade_studio.web.server import Studio, make_server

    mock = not app.store.scalar("SELECT count(*) FROM labels WHERE is_mock=0")
    studio = Studio(
        app.ws, app.store, app.config, app.taxonomy, app.cascade(mock), allow_execute=app.args.allow_execute
    )
    try:
        server = make_server(studio, app.args.port)
    except OSError as exc:
        raise StudioError(f"포트 {app.args.port}를 쓸 수 없습니다. --port로 다른 번호를 지정해 주세요.") from exc
    print(f"http://127.0.0.1:{server.server_address[1]}  (끝내려면 Ctrl+C)")
    print("파일 정리: " + ("켜짐, 승인 코드 필요" if app.args.allow_execute else "꺼짐, 미리보기 전용"))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        server.server_close()


def cmd_demo(app: App) -> None:
    from cascade_studio.synth import generate, load_truth_as_gold

    photos = Path(app.args.folder or app.ws.path.with_name(app.ws.path.name + "-photos"))
    print(f"합성 사진 만드는 중: {photos}")
    stats = generate(photos, app.ws, app.taxonomy, scenes=app.args.scenes)
    print(
        f"  파일 {stats['files']:,}개(연사 {stats['burst_extra']}, 완전 중복 {stats['exact_copies']}, 흔들림 {stats['blurred']}, 손상 {stats['corrupt']})"
    )
    app.args.folder, app.args.mock = str(photos), True
    cmd_scan(app)
    cmd_label(app)
    load_truth_as_gold(app.store, app.ws, min(150, app.args.scenes))
    app.args.flagship, app.args.calibrate, app.args.yes = True, False, True
    cmd_eval(app)
    cmd_plan(app)
    print(f'대시보드: python -m cascade_studio --workspace "{app.ws.path}" serve')


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cascade_studio", description="사진 라벨링과 안전 정리")
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--workspace", default=str(DEFAULT_WORKSPACE), help="DB와 결과를 둘 폴더(사진 폴더 밖)")
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name: str, func: Callable[[App], None], text: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=text, description=text)
        p.set_defaults(func=func)
        return p

    add("init", cmd_init, "설정과 분류 체계 파일을 만든다")
    add("doctor", cmd_doctor, "API 키와 작업 공간 상태를 확인한다")
    add("scan", cmd_scan, "Stage 0: 사진을 분석하고 묶는다(무료, 읽기 전용)").add_argument("folder")
    p = add("estimate", cmd_estimate, "스캔한 사진의 비용을 추산한다")
    p.add_argument("--escalation", type=float, default=0.25)
    p = add("simulate", cmd_simulate, "임의의 규모로 비용을 비교한다")
    p.add_argument("--photos", type=int, default=10_000)
    p.add_argument("--dedupe", type=float, default=0.25)
    p.add_argument("--second", type=float, default=1.0)
    p.add_argument("--escalation", type=float, default=0.25)
    p.add_argument("--on", help="단가 기준일 YYYY-MM-DD")
    p.add_argument("--no-batch", action="store_true")
    p.add_argument("--json", action="store_true")
    p = add("label", cmd_label, "Stage 1과 2를 진행한다. 다시 실행하면 이어진다")
    p.add_argument("--mock", action="store_true", help="API 없이 모의 결과로 실행")
    p.add_argument("--yes", action="store_true", help="외부 전송과 비용 청구에 동의")
    p.add_argument("--wait", action="store_true", help="배치가 끝날 때까지 기다린다")
    p.add_argument("--interval", type=int, default=60)
    p = add("prepare", cmd_prepare, "전송하지 않고 배치 JSONL만 만든다")
    p.add_argument("stage", choices=["s1a", "s1b", "s2", "flagship"])
    p = add("ingest", cmd_ingest, "직접 내려받은 결과 JSONL을 반영한다")
    p.add_argument("job", type=int)
    p.add_argument("file")
    p = add("jobs", cmd_jobs, "배치 작업 목록과 정리")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--retry", type=int, metavar="ID")
    group.add_argument("--discard", type=int, metavar="ID")
    add("plan", cmd_plan, "정리 계획을 미리 본다(dry-run)")
    p = add("execute", cmd_execute, "계획을 실행한다. 기본은 dry-run")
    p.add_argument("--execute", action="store_true", help="실제로 파일을 옮긴다")
    p.add_argument("--approve", metavar="코드", help="plan이 보여 준 승인 코드")
    add("undo", cmd_undo, "실행을 되돌린다. 인자가 없으면 목록을 보여 준다").add_argument("manifest", nargs="?")
    p = add("export", cmd_export, "라벨을 내보낸다")
    p.add_argument("kind", choices=["csv", "jsonl", "huggingface"])
    p.add_argument("--reviewed-only", action="store_true")
    add("gold", cmd_gold, "평가용 무작위 표본을 뽑는다").add_argument("--count", type=int, default=100)
    p = add("eval", cmd_eval, "골드셋으로 평가하고 HTML 리포트를 만든다")
    p.add_argument("--flagship", action="store_true", help="단독 플래그십 기준선도 돌린다")
    p.add_argument("--calibrate", action="store_true", help="신뢰도를 먼저 보정한다")
    p.add_argument("--yes", action="store_true")
    p = add("serve", cmd_serve, "검수 대시보드를 연다")
    p.add_argument("--port", type=int, default=8090)
    p.add_argument("--allow-execute", action="store_true", help="대시보드에서 파일 정리를 허용")
    p = add("demo", cmd_demo, "합성 사진으로 전 구간을 실행한다")
    p.add_argument("folder", nargs="?")
    p.add_argument("--scenes", type=int, default=240)
    return parser


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")  # Windows 콘솔의 cp949 오류 방지
    args = build_parser().parse_args(argv)
    app: App | None = None
    try:
        app = App(args)
        args.func(app)
    except StudioError as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\n중단했습니다. 같은 명령을 다시 실행하면 이어집니다.", file=sys.stderr)
        return 130
    finally:
        if app is not None:
            app.store.close()
    return 0
