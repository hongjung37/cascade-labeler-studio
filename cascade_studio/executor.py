"""안전 실행기. 의도를 먼저 기록하고(write-ahead) 옮기며, 매니페스트만으로 되돌린다.

지키는 규칙
- 승인 코드가 지금 계획과 일치할 때만 실행한다.
- 이미 있는 파일은 절대 덮어쓰지 않는다. 사진을 지우는 기능은 없다.
- 사진과 동반 파일(RAW, XMP)은 함께 성공하거나 함께 제자리로 돌아간다.
"""

from __future__ import annotations

import errno
import json
import os
import shutil
import stat as statmod
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path, PurePath
from typing import Any, TextIO

from cascade_studio.config import Workspace
from cascade_studio.errors import SafetyError
from cascade_studio.imaging import sha256_file
from cascade_studio.planner import Plan, PlanGroup, part_name
from cascade_studio.stage0 import is_link
from cascade_studio.store import Store, loads


@dataclass
class ExecutionReport:
    manifest: str
    done_files: int = 0
    done_photos: int = 0
    failed: list[dict[str, str]] = field(default_factory=list)
    stranded: list[dict[str, str]] = field(default_factory=list)  # 묶음이 실패했는데 제자리로 돌리지 못한 파일


@dataclass
class UndoReport:
    manifest: str
    restored: int = 0
    already: int = 0
    failed: list[dict[str, str]] = field(default_factory=list)


@contextmanager
def _lock(workspace: Workspace) -> Iterator[None]:
    """두 프로세스가 동시에 옮기지 못하게 한다. 비정상 종료 시 OS가 풀어 준다."""
    workspace.ensure()
    handle = (workspace.path / "execute.lock").open("a+b")
    try:
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)  # type: ignore[attr-defined]
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise SafetyError("다른 정리 작업이 진행 중입니다. 끝난 뒤 다시 시도해 주세요.") from exc
        yield
    finally:
        handle.close()


def _record(log: TextIO, entry: dict[str, Any]) -> None:
    log.write(json.dumps(entry, ensure_ascii=False) + "\n")
    log.flush()
    os.fsync(log.fileno())


def _inside(root: Path, rel: str) -> Path:
    """링크를 거쳐서라도 사진 폴더 밖을 가리키면 거부한다. 파일 자신이 링크여도 거부한다."""
    path = root / rel
    pure = PurePath(rel)
    # Windows에서 \foo와 C:foo는 is_absolute()가 False지만 폴더 기준 상대 경로가 아니다
    if pure.drive or pure.root or ".." in pure.parts or not path.parent.resolve().is_relative_to(root.resolve()):
        raise SafetyError(f"사진 폴더 밖을 가리키는 경로입니다: {rel}")
    try:
        linked = is_link(path)
    except FileNotFoundError:  # 아직 없는 대상
        linked = False
    if linked:
        raise SafetyError(f"링크라서 건드리지 않았습니다: {rel}")
    return path


def _rename_new(src: Path, dst: Path) -> None:
    """대상이 있으면 실패하는 이름 변경. POSIX rename은 조용히 덮어쓰므로 직접 막는다."""
    if os.path.lexists(dst):
        raise FileExistsError(errno.EEXIST, "대상 파일이 이미 있음", str(dst))
    if os.name != "nt":
        try:
            os.link(src, dst, follow_symlinks=False)  # 원자적으로 '없을 때만 생성'
        except FileExistsError:
            raise
        except OSError:
            os.rename(src, dst)  # 하드링크를 지원하지 않는 파일 시스템
        else:
            try:
                os.unlink(src)
            except OSError:
                os.unlink(dst)  # 원본을 떼지 못하면 방금 만든 링크만 거둔다
                raise
        return
    os.rename(src, dst)


def _remove_own(path: Path) -> None:
    """우리가 만든 복사본만 지운다. Windows는 읽기 전용 파일을 지우지 못하므로 그 속성을 먼저 푼다."""
    try:
        os.unlink(path)
    except PermissionError:
        mode = path.lstat().st_mode  # 링크로 바뀌었더라도 가리키는 파일의 속성은 건드리지 않는다
        if os.name != "nt" or mode & statmod.S_IWRITE or statmod.S_ISLNK(mode):
            raise
        os.chmod(path, mode | statmod.S_IWRITE)
        try:
            os.unlink(path)
        except OSError:
            os.chmod(path, mode)
            raise


def _copy_new(src: Path, dst: Path, part: Path, sha: str) -> None:
    """임시 이름으로 복사해 검증한 뒤 제 이름을 붙인다. 중단돼도 반쪽 파일이 사진으로 남지 않는다."""
    writer = part.open("xb")
    try:
        with writer, src.open("rb") as reader:
            shutil.copyfileobj(reader, writer, 1 << 20)
            writer.flush()
            os.fsync(writer.fileno())
        shutil.copystat(src, part)
        if sha256_file(part) != sha:
            raise SafetyError("복사한 파일의 내용이 원본과 다릅니다")
        _rename_new(part, dst)
    except BaseException:
        try:
            _remove_own(part)
        except OSError:
            pass  # 백신 등이 잡고 있으면 다음 실행이나 되돌리기가 기록을 보고 치운다. 원래 오류를 가리지 않는다
        raise


def _sweep_parts(root: Path, entries: list[dict[str, Any]]) -> list[dict[str, str]]:
    """끝내지 못한 복사가 남긴 임시 파일을 치운다. 이름이 실행마다 달라 기록에 있는 것은 우리 파일이다."""
    done = {e["dst"] for e in entries if e["type"] == "done"}
    problems = []
    for rel in [e["part"] for e in entries if e["type"] == "intent" and "part" in e and e["dst"] not in done]:
        try:
            part = _inside(root, rel)
            if part.is_file():
                _remove_own(part)
        except SafetyError as exc:
            problems.append({"path": rel, "error": str(exc)})
        except (OSError, RuntimeError) as exc:  # RuntimeError: Python 3.12까지 자기 자신을 도는 링크에서 난다
            problems.append({"path": rel, "error": getattr(exc, "strerror", None) or str(exc)})
    return problems


def _sweep_earlier_runs(workspace: Workspace, root: str) -> None:
    """못 치운 것은 이번 복사를 막지 않으므로 다음에 다시 시도한다."""
    for path in workspace.manifests.glob("*.jsonl"):
        try:
            header, entries = read_manifest(path)
        except SafetyError:
            continue
        if header["mode"] == "copy" and header["root"] == root:
            _sweep_parts(Path(root), entries)


def _manifest_name(workspace: Workspace, digest: str) -> str:
    """목록을 이름으로 정렬하므로 이름순이 시간순이어야 한다. 겹치면 번호를 붙이지 않고 시계가 넘어가길 기다린다."""
    while True:
        name = f"{datetime.now():%Y%m%d-%H%M%S-%f}-{digest}.jsonl"
        if not (workspace.manifests / name).exists():
            return name
        time.sleep(0.001)


def execute(store: Store, workspace: Workspace, plan: Plan, approval: str) -> ExecutionReport:
    if approval.strip().lower() != plan.digest:
        raise SafetyError(
            f"승인 코드가 지금 계획과 다릅니다(현재 {plan.digest}). 계획이 바뀌었을 수 있으니 dry-run을 다시 확인해 주세요."
        )
    if plan.blockers:
        raise SafetyError(plan.blockers[0])
    if not plan.groups:
        raise SafetyError("옮길 파일이 없습니다.")
    root = Path(plan.root)
    if plan.mode == "copy":
        need = sum(f.size for g in plan.groups for f in g.files)
        if shutil.disk_usage(root).free < need * 1.05:
            raise SafetyError("복사할 디스크 공간이 부족합니다.")

    with _lock(workspace):
        _sweep_earlier_runs(workspace, plan.root)
        name = _manifest_name(workspace, plan.digest)
        report = ExecutionReport(name)
        with (workspace.manifests / name).open("x", encoding="utf-8", newline="\n") as log:
            _record(log, {"type": "header", "version": 1, "root": plan.root, "mode": plan.mode, "digest": plan.digest,
                          "photos": len(plan.groups), "files": plan.file_count,
                          "created_at": datetime.now().isoformat(timespec="seconds")})  # fmt: skip
            for number, group in enumerate(plan.groups):
                _run_group(store, root, plan.mode, number, group, log, report)
            _record(log, {"type": "footer", "done": report.done_files, "failed": len(report.failed)})
    return report


def _run_group(
    store: Store, root: Path, mode: str, number: int, group: PlanGroup, log: TextIO, report: ExecutionReport
) -> None:
    finished: list[dict[str, Any]] = []
    try:
        for item in group.files:
            src, dst = _inside(root, item.src), _inside(root, item.dst)
            stat = src.stat(follow_symlinks=False)
            if (stat.st_size, stat.st_mtime_ns) != (item.size, item.mtime_ns):
                raise SafetyError("계획을 만든 뒤 파일이 바뀌었습니다")
            sha = item.sha256 or sha256_file(src)
            for folder in reversed([p for p in dst.parents if p != root and p.is_relative_to(root)]):
                if not folder.exists():
                    _record(log, {"type": "mkdir", "path": folder.relative_to(root).as_posix()})
                    folder.mkdir()
            entry = {"type": "intent", "group": number, "photo_id": group.photo_id, "src": item.src, "dst": item.dst,
                     "sha256": sha, "size": item.size}  # fmt: skip
            part = dst.with_name(part_name())
            if mode == "copy":
                entry["part"] = part.relative_to(root).as_posix()
            _record(log, entry)
            try:
                if mode == "move":
                    _rename_new(src, dst)
                else:
                    _copy_new(src, dst, part, sha)
            except BaseException:
                _record(log, {"type": "aborted", "group": number, "dst": item.dst})
                raise
            finished.append(entry)
            _record(log, {"type": "done", "group": number, "dst": item.dst})
    except (OSError, SafetyError) as exc:
        message = str(exc) if isinstance(exc, SafetyError) else (exc.strerror or str(exc))
        problems = [
            {"path": e["dst"], "error": p}
            for e in reversed(finished)
            if (p := _revert(root, mode, e, confirmed=True)) is not None and p != "already"
        ]
        _record(log, {"type": "rolled_back", "group": number, "error": message, "problems": problems})
        report.failed.append({"path": group.files[0].src, "error": message})
        report.stranded.extend(problems)
        return
    report.done_files += len(group.files)
    report.done_photos += 1
    if mode == "move":
        _update_db(store, group.photo_id, group.files[0].src, group.files[0].dst, [f.dst for f in group.files[1:]])


def _update_db(store: Store, photo_id: int, old: str, new: str, companions: list[str]) -> None:
    with store.tx() as db:
        db.execute("UPDATE photos SET rel_path=?, companions=? WHERE id=? AND rel_path=?",
                   (new, json.dumps(companions, ensure_ascii=False), photo_id, old))  # fmt: skip


def _revert(root: Path, mode: str, entry: dict[str, Any], *, confirmed: bool) -> str | None:
    """한 파일을 되돌린다. None은 성공, 'already'는 할 일 없음, 그 밖은 실패 이유.

    파일 하나가 잠겼거나 링크로 바뀌었어도 나머지는 계속 되돌리도록 오류를 실패 이유로 바꾼다.
    """
    try:
        return _revert_file(root, mode, entry, confirmed=confirmed)
    except SafetyError as exc:
        return str(exc)
    except OSError as exc:
        return exc.strerror or str(exc)


def _revert_file(root: Path, mode: str, entry: dict[str, Any], *, confirmed: bool) -> str | None:
    """confirmed는 완료 기록까지 남았다는 뜻이다. 없으면 대상 파일이 우리 것인지 확신할 수 없다.
    """
    src, dst = _inside(root, entry["src"]), _inside(root, entry["dst"])
    if not os.path.lexists(dst):
        return "already" if src.exists() else "원본과 옮긴 파일이 모두 보이지 않습니다"
    if dst.is_symlink() or not dst.is_file():
        return "옮긴 자리에 다른 종류의 파일이 있습니다"
    same = sha256_file(dst) == entry["sha256"]
    if mode == "copy":
        if not src.exists():
            return "원본이 없어 복사본을 남겨 두었습니다"
        if not same:
            return "복사본이 수정되어 지우지 않았습니다"
        if not confirmed:
            return "실행이 중단된 지점의 파일이라 지우지 않았습니다. 직접 확인해 주세요"
        _remove_own(dst)
        return None
    if src.exists():
        if same and src.samefile(dst):  # 하드링크 생성 직후 중단된 경우
            os.unlink(dst)
            return None
        return "원래 자리에 다른 파일이 있어 덮어쓰지 않았습니다"
    src.parent.mkdir(parents=True, exist_ok=True)
    _rename_new(dst, src)  # 내용이 바뀌었어도(보정 저장 등) 위치만 되돌린다
    return None


def read_manifest(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    entries: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # 정전 등으로 마지막 줄이 잘린 경우. 의도 기록이 없으면 이동도 없었다
    if not entries or entries[0].get("type") != "header":
        raise SafetyError(f"매니페스트를 읽을 수 없습니다: {path.name}")
    return entries[0], entries[1:]


def list_manifests(workspace: Workspace) -> list[dict[str, Any]]:
    out = []
    for path in sorted(workspace.manifests.glob("*.jsonl"), reverse=True):
        try:
            header, entries = read_manifest(path)
        except SafetyError:
            continue
        undone = {e["intent"] for e in entries if e["type"] == "undone"}
        live = _live_intents(entries)
        # 예전 매니페스트의 problems에는 이유만 있고 경로가 없다
        stranded = {p["path"] for e in entries if e["type"] == "rolled_back" for p in e["problems"] if isinstance(p, dict)}
        out.append({
            "id": path.name, "created_at": header["created_at"], "mode": header["mode"], "root": header["root"],
            "files": len(live), "undone": len(undone), "remaining": sum(e["dst"] not in undone for e in live),
            "stranded": len(stranded - undone), "complete": any(e["type"] == "footer" for e in entries),
        })  # fmt: skip
    return out


def _live_intents(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """되돌릴 대상. 시도했지만 옮기지 못한 파일과 실행 중 이미 제자리로 돌린 묶음은 뺀다."""
    clean = {e["group"] for e in entries if e["type"] == "rolled_back" and not e["problems"]}
    aborted = {e["dst"] for e in entries if e["type"] == "aborted"}
    done = {e["dst"] for e in entries if e["type"] == "done"}
    return [
        {**e, "confirmed": e["dst"] in done}
        for e in entries
        if e["type"] == "intent" and e["group"] not in clean and e["dst"] not in aborted
    ]


def undo(workspace: Workspace, manifest: str, store: Store | None = None) -> UndoReport:
    """DB가 없어도 매니페스트만으로 되돌린다. 여러 번 실행해도 안전하다."""
    path = workspace.manifests / Path(manifest).name
    if not path.is_file():
        raise SafetyError(f"매니페스트가 없습니다: {manifest}")
    with _lock(workspace):
        header, entries = read_manifest(path)
        root = Path(header["root"])
        if not root.is_dir():
            raise SafetyError(f"사진 폴더에 접근할 수 없습니다: {root}")
        already = {e["intent"] for e in entries if e["type"] == "undone"}
        report = UndoReport(path.name)
        with path.open("a", encoding="utf-8", newline="\n") as log:
            log.write("\n")  # 잘린 마지막 줄에 이어 쓰지 않도록
            for entry in reversed(_live_intents(entries)):
                if entry["dst"] in already:
                    continue
                problem = _revert(root, header["mode"], entry, confirmed=entry["confirmed"])
                if problem == "already":
                    report.already += 1
                elif problem:
                    report.failed.append({"path": entry["dst"], "error": problem})
                    continue
                else:
                    report.restored += 1
                _record(log, {"type": "undone", "intent": entry["dst"]})
                if store is not None and header["mode"] == "move":
                    _restore_db(store, entry["dst"], entry["src"])
            report.failed.extend(_sweep_parts(root, entries))
            for made in reversed([e["path"] for e in entries if e["type"] == "mkdir"]):
                try:
                    _inside(root, made).rmdir()  # 비어 있을 때만 성공한다
                except (OSError, SafetyError):
                    pass
        return report


def _restore_db(store: Store, dst: str, src: str) -> None:
    with store.tx() as db:
        if db.execute("UPDATE OR IGNORE photos SET rel_path=? WHERE rel_path=?", (src, dst)).rowcount:
            return  # 사진 본체. 아래의 전체 검색은 동반 파일에만 필요하다
        for row in db.execute("SELECT id, companions FROM photos WHERE companions LIKE ?",
                              (f"%{Path(dst).name}%",)).fetchall():  # fmt: skip
            names = [src if c == dst else c for c in loads(row["companions"], [])]
            db.execute("UPDATE photos SET companions=? WHERE id=?", (json.dumps(names, ensure_ascii=False), row["id"]))
