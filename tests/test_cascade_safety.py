"""파일을 다루는 부분. 사진을 잃거나 덮어쓰는 경로가 없는지 확인한다."""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import stat
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

from cascade_studio import cli, executor, review
from cascade_studio.errors import SafetyError
from cascade_studio.executor import execute, list_manifests, undo
from cascade_studio.planner import PART_NAME_LENGTH, PART_SUFFIX, WINDOWS_PATH_LIMIT, build_plan, part_name
from tests.cascade_helpers import StudioCase, SyntheticCase, link_dir, save_photo, tree_hashes


class SyntheticSafetyTests(SyntheticCase):
    def setUp(self) -> None:
        super().setUp()
        self.label_all()
        self.before = tree_hashes(self.root)

    def test_dry_run_changes_nothing(self) -> None:
        plan = build_plan(self.store, self.config)
        self.assertGreater(len(plan.groups), 10)
        self.assertEqual(tree_hashes(self.root), self.before)

    def test_move_keeps_every_byte_and_undo_restores_exactly(self) -> None:
        folders = sorted(p.relative_to(self.root).as_posix() for p in self.root.rglob("*") if p.is_dir())
        plan = build_plan(self.store, self.config)
        report = execute(self.store, self.ws, plan, plan.digest)
        self.assertEqual((report.done_files, report.failed), (plan.file_count, []))
        after = tree_hashes(self.root)
        self.assertEqual(sorted(after.values()), sorted(self.before.values()))
        for group in plan.groups:
            for item in group.files:
                self.assertEqual(after[item.dst], self.before[item.src])
        self.assertEqual(build_plan(self.store, self.config).groups, [], "옮긴 뒤 다시 계획하면 할 일이 없어야 한다")

        result = undo(self.ws, report.manifest, self.store)
        self.assertEqual(result.failed, [])
        self.assertEqual(tree_hashes(self.root), self.before)
        self.assertEqual(
            sorted(p.relative_to(self.root).as_posix() for p in self.root.rglob("*") if p.is_dir()), folders
        )
        self.assertEqual(build_plan(self.store, self.config).digest, plan.digest, "DB도 원래대로여야 한다")
        self.assertEqual(undo(self.ws, report.manifest, self.store).restored, 0)

    def test_undo_works_without_database(self) -> None:
        plan = build_plan(self.store, self.config)
        report = execute(self.store, self.ws, plan, plan.digest)
        self.store.close()
        undo(self.ws, report.manifest)
        self.assertEqual(tree_hashes(self.root), self.before)

    def test_copy_mode_leaves_originals(self) -> None:
        self.config.file_mode = "copy"
        plan = build_plan(self.store, self.config)
        report = execute(self.store, self.ws, plan, plan.digest)
        after = tree_hashes(self.root)
        self.assertEqual({k: after[k] for k in self.before}, self.before)
        self.assertEqual(len(after), len(self.before) + plan.file_count)
        undo(self.ws, report.manifest, self.store)
        self.assertEqual(tree_hashes(self.root), self.before)

    def test_approval_must_match_current_plan(self) -> None:
        plan = build_plan(self.store, self.config)
        for wrong in ("", "00000000", plan.digest[:7]):
            with self.assertRaises(SafetyError):
                execute(self.store, self.ws, plan, wrong)
        self.config.date_subfolder = "month"
        with self.assertRaises(SafetyError):
            execute(self.store, self.ws, build_plan(self.store, self.config), plan.digest)
        self.assertEqual(tree_hashes(self.root), self.before)

    def test_crash_at_any_point_is_recoverable(self) -> None:
        """기록 직후마다 프로세스가 죽었다고 가정하고 매니페스트만으로 복구한다."""

        class Crash(BaseException):
            pass

        plan = build_plan(self.store, self.config)
        plan.groups = plan.groups[:3]
        original = executor._record
        total = 1 + sum(2 * len(g.files) for g in plan.groups) + 8
        for stop in range(2, total):
            count = 0

            def dying(log, entry, stop=stop):
                nonlocal count
                if entry["type"] == "aborted":
                    raise Crash
                original(log, entry)
                count += 1
                if count == stop:
                    raise Crash

            with mock.patch.object(executor, "_record", dying):
                try:
                    execute(self.store, self.ws, plan, plan.digest)
                except Crash:
                    pass
            manifest = list_manifests(self.ws)[0]["id"]
            result = undo(self.ws, manifest, self.store)
            self.assertEqual(result.failed, [], f"stop={stop}")
            self.assertEqual(tree_hashes(self.root), self.before, f"stop={stop}")
            (self.ws.manifests / manifest).unlink()

    def test_truncated_manifest_line(self) -> None:
        plan = build_plan(self.store, self.config)
        report = execute(self.store, self.ws, plan, plan.digest)
        path = self.ws.manifests / report.manifest
        lines = path.read_text(encoding="utf-8").splitlines()
        path.write_text("\n".join(lines[:-1]) + "\n" + lines[-1][:12], encoding="utf-8")
        undo(self.ws, report.manifest, self.store)
        self.assertEqual(tree_hashes(self.root), self.before)

    def test_second_run_is_locked_out(self) -> None:
        plan = build_plan(self.store, self.config)
        with executor._lock(self.ws), self.assertRaises(SafetyError):
            execute(self.store, self.ws, plan, plan.digest)


class SmallSafetyTests(StudioCase):
    def confirm(self, rel: str, folder: str = "음식", grade: str = "A") -> None:
        category = self.taxonomy.category_of(folder)
        review.confirm(self.store, self.taxonomy, self.photo(rel)["id"], category, folder, grade)

    def setUp(self) -> None:
        super().setUp()
        self.config.date_subfolder = "none"

    def test_name_collision_never_overwrites(self) -> None:
        save_photo(self.root / "a" / "IMG.jpg", "음식", 1)
        save_photo(self.root / "b" / "img.jpg", "음식", 50)
        save_photo(self.root / "음식" / "IMG.jpg", "음식", 90)
        for rel in ("a/IMG.xmp", "b/img.ARW"):
            (self.root / rel).write_bytes(rel.encode())
        self.scan()
        for rel in ("a/IMG.jpg", "b/img.jpg"):
            self.confirm(rel)
        before = tree_hashes(self.root)
        plan = build_plan(self.store, self.config)
        self.assertEqual([[f.dst for f in g.files] for g in plan.groups],
                         [["음식/IMG (2).jpg", "음식/IMG (2).xmp"], ["음식/img (3).jpg", "음식/img (3).ARW"]])  # fmt: skip
        execute(self.store, self.ws, plan, plan.digest)
        self.assertEqual(sorted(tree_hashes(self.root).values()), sorted(before.values()))

    def test_target_appearing_after_plan_rolls_back_whole_group(self) -> None:
        save_photo(self.root / "x.jpg", "음식", 1)
        (self.root / "x.xmp").write_text("보정값", encoding="utf-8")
        self.scan()
        self.confirm("x.jpg")
        for mode in ("move", "copy"):
            self.config.file_mode = mode
            plan = build_plan(self.store, self.config)
            (self.root / "음식").mkdir(exist_ok=True)
            intruder = self.root / "음식" / "x.xmp"
            shutil.copy(self.root / "x.xmp", intruder)  # 내용까지 같아도 우리 파일이 아니다
            before = tree_hashes(self.root)
            report = execute(self.store, self.ws, plan, plan.digest)
            self.assertEqual((report.done_files, len(report.failed)), (0, 1))
            self.assertEqual(tree_hashes(self.root), before, mode)
            undo(self.ws, report.manifest, self.store)
            self.assertEqual(tree_hashes(self.root), before, f"{mode} undo")
            intruder.unlink()

    def test_readonly_photos_survive_round_trip(self) -> None:
        """Windows는 읽기 전용 파일을 지우지 못한다. 복사본을 거두지 못해 되돌리기가 멈추면 안 된다."""
        source = save_photo(self.root / "x.jpg", "음식", 1)
        source.chmod(stat.S_IREAD)
        self.addCleanup(lambda: [p.chmod(stat.S_IWRITE | stat.S_IREAD) for p in self.root.rglob("*.jpg")])
        self.scan()
        self.confirm("x.jpg")
        before = tree_hashes(self.root)
        for mode in ("move", "copy"):
            self.config.file_mode = mode
            plan = build_plan(self.store, self.config)
            report = execute(self.store, self.ws, plan, plan.digest)
            self.assertEqual(report.failed, [], mode)
            self.assertEqual(undo(self.ws, report.manifest, self.store).failed, [], mode)
            self.assertEqual(tree_hashes(self.root), before, mode)
            self.assertFalse(source.stat().st_mode & stat.S_IWRITE, "원본의 읽기 전용 속성은 그대로여야 한다")

    @unittest.skipUnless(os.name == "nt", "열린 파일을 지울 수 없는 것은 Windows뿐")
    def test_file_in_use_does_not_stop_undo(self) -> None:
        for name in ("x.jpg", "y.jpg"):
            save_photo(self.root / name, "음식", ord(name[0]))
        self.scan()
        for name in ("x.jpg", "y.jpg"):
            self.confirm(name)
        before = tree_hashes(self.root)
        for mode in ("move", "copy"):
            for busy in ("x.jpg", "y.jpg"):
                self.config.file_mode = mode
                plan = build_plan(self.store, self.config)
                report = execute(self.store, self.ws, plan, plan.digest)
                moved = next(f.dst for g in plan.groups for f in g.files if f.src == busy)
                with (self.root / moved).open("rb"):
                    result = undo(self.ws, report.manifest, self.store)
                self.assertEqual((result.restored, len(result.failed)), (1, 1), f"{mode} {busy}")
                self.assertEqual(undo(self.ws, report.manifest, self.store).failed, [], f"{mode} {busy} 재시도")
                self.assertEqual(tree_hashes(self.root), before, f"{mode} {busy}")

    def test_runs_within_the_same_second_get_ordered_manifests(self) -> None:
        save_photo(self.root / "x.jpg", "음식", 1)
        self.scan()
        self.confirm("x.jpg")
        names = []
        for _ in range(3):
            plan = build_plan(self.store, self.config)
            names.append(execute(self.store, self.ws, plan, plan.digest).manifest)
            undo(self.ws, names[-1], self.store)
        self.assertEqual([m["id"] for m in list_manifests(self.ws)], names[::-1], "최근 실행이 맨 위여야 한다")

    def test_manifest_name_waits_when_the_clock_has_not_moved(self) -> None:
        first, second = datetime(2026, 1, 1, 0, 0, 0, 1), datetime(2026, 1, 1, 0, 0, 0, 2)
        with mock.patch.object(executor, "datetime") as clock:
            clock.now.side_effect = [first, first, second]
            taken = executor._manifest_name(self.ws, "abcd1234")
            (self.ws.manifests / taken).touch()
            self.assertGreater(executor._manifest_name(self.ws, "abcd1234"), taken)

    def test_existing_part_file_is_not_touched(self) -> None:
        save_photo(self.root / "x.jpg", "음식", 1)
        self.scan()
        self.confirm("x.jpg")
        self.config.file_mode = "copy"
        part = self.root / "음식" / f"x.jpg{PART_SUFFIX}"
        part.parent.mkdir()
        part.write_bytes(b"not ours")
        before = tree_hashes(self.root)
        plan = build_plan(self.store, self.config)
        report = execute(self.store, self.ws, plan, plan.digest)
        self.assertEqual(report.failed, [], "남의 파일이 있어도 복사는 된다")
        after = tree_hashes(self.root)
        self.assertEqual(after.pop("음식/x.jpg"), before["x.jpg"])
        self.assertEqual(after, before, "직접 만든 임시 파일은 남기지 않는다")
        undo(self.ws, report.manifest, self.store)
        self.assertEqual(tree_hashes(self.root), before)

    def kill_while_copying(self, plan) -> str:
        """복사 도중 프로세스가 죽은 상태를 만든다. 정리도 기록도 하지 못한다."""

        class Crash(BaseException):
            pass

        def die(reader, writer, _size):
            writer.write(reader.read(100))
            raise Crash

        original = executor._record

        def record(log, entry):
            if entry["type"] == "aborted":
                raise Crash
            original(log, entry)

        with mock.patch.object(executor.shutil, "copyfileobj", die), \
                mock.patch.object(executor, "_remove_own", side_effect=PermissionError(13, "사용 중")), \
                mock.patch.object(executor, "_record", record), self.assertRaises(Crash):  # fmt: skip
            execute(self.store, self.ws, plan, plan.digest)
        self.assertEqual(len(list(self.root.rglob(f"*{PART_SUFFIX}"))), 1)
        return list_manifests(self.ws)[0]["id"]

    def test_killed_copy_can_be_retried_or_undone(self) -> None:
        save_photo(self.root / "x.jpg", "음식", 1)
        self.scan()
        self.confirm("x.jpg")
        self.config.file_mode = "copy"
        before = tree_hashes(self.root)
        plan = build_plan(self.store, self.config)

        killed = self.kill_while_copying(plan)
        self.assertEqual(undo(self.ws, killed, self.store).failed, [])
        self.assertEqual(tree_hashes(self.root), before)
        self.assertFalse((self.root / "음식").exists(), "임시 파일을 치워야 새로 만든 폴더도 지울 수 있다")

        self.kill_while_copying(plan)
        report = execute(self.store, self.ws, plan, plan.digest)
        self.assertEqual((report.done_files, report.failed), (1, []))
        self.assertEqual(tree_hashes(self.root), {**before, "음식/x.jpg": before["x.jpg"]})

    def test_cleanup_failure_does_not_hide_the_real_error(self) -> None:
        save_photo(self.root / "x.jpg", "음식", 1)
        self.scan()
        self.confirm("x.jpg")
        self.config.file_mode = "copy"
        plan = build_plan(self.store, self.config)
        with mock.patch.object(executor.shutil, "copyfileobj", side_effect=OSError(28, "공간 부족")), \
                mock.patch.object(executor, "_remove_own", side_effect=PermissionError(13, "사용 중")):  # fmt: skip
            report = execute(self.store, self.ws, plan, plan.digest)
        self.assertEqual(report.failed[0]["error"], "공간 부족")

    def test_failed_rollback_is_reported(self) -> None:
        """사진은 옮겼는데 RAW가 실패하고 사진도 되돌리지 못하면, 둘이 나뉜 것을 알려야 한다."""
        save_photo(self.root / "x.jpg", "음식", 1)
        (self.root / "x.arw").write_bytes(b"raw")
        self.scan()
        self.confirm("x.jpg")
        self.ws.save_config(self.config)
        before = tree_hashes(self.root)
        plan = build_plan(self.store, self.config)
        original = executor._rename_new

        def busy(src, dst):
            if src.name == "x.arw" or dst == self.root / "x.jpg":
                raise PermissionError(13, "사용 중")
            original(src, dst)

        out = io.StringIO()
        with mock.patch.object(executor, "_rename_new", busy), contextlib.redirect_stdout(out):
            cli.main(["--workspace", str(self.ws.path), "execute", "--execute", "--approve", plan.digest])
        self.assertIn("파일 1개를 거두지 못해", out.getvalue())
        self.assertIn("음식/x.jpg: 사용 중", out.getvalue())
        (run,) = list_manifests(self.ws)
        self.assertEqual((run["stranded"], run["remaining"]), (1, 1))
        self.assertEqual(undo(self.ws, run["id"], self.store).failed, [])
        self.assertEqual(tree_hashes(self.root), before)
        self.assertEqual(list_manifests(self.ws)[0]["stranded"], 0)

    def test_plan_uses_the_real_place_of_a_linked_folder(self) -> None:
        save_photo(self.root / "x.jpg", "음식", 1)
        save_photo(self.root / "보관" / "x.jpg", "음식", 40)
        link_dir(self.root / "음식", self.root / "보관")
        self.scan()
        self.confirm("x.jpg")
        self.confirm("보관/x.jpg")
        plan = build_plan(self.store, self.config)
        self.assertEqual(([g.files[0].dst for g in plan.groups], plan.already), (["보관/x (2).jpg"], 1))
        self.assertEqual(execute(self.store, self.ws, plan, plan.digest).failed, [])
        self.assertEqual(self.scan().relocated, 0, "DB도 실제 위치를 가리켜야 한다")
        plan = build_plan(self.store, self.config)
        self.assertEqual((plan.groups, plan.already), ([], 2))

    def test_plan_holds_photos_whose_folder_leads_outside(self) -> None:
        for name, folder in (("x.jpg", "음식"), ("y.jpg", "피규어")):
            save_photo(self.root / name, folder, ord(name[0]))
        (self.tmp / "밖").mkdir()
        link_dir(self.root / "음식", self.tmp / "밖")
        self.scan()
        self.confirm("x.jpg")
        self.confirm("y.jpg", "피규어/실내")
        plan = build_plan(self.store, self.config)
        self.assertEqual(plan.held, {"옮길 폴더가 쓸 수 없는 링크(사진 폴더 밖 등)": 1})
        self.assertEqual(execute(self.store, self.ws, plan, plan.digest).done_photos, 1, "나머지는 옮긴다")

    def test_plan_leaves_room_for_the_temporary_name(self) -> None:
        self.assertEqual(len(part_name()), PART_NAME_LENGTH)
        room = PART_NAME_LENGTH - 1  # 옮길 폴더에 임시 이름보다 한 글자 적게 남긴다
        self.root /= "d" * (WINDOWS_PATH_LIMIT - room - len(str(self.root / "음식")) - 2)
        for name in ("x.jpg", "n" * (room - 4) + ".jpg"):  # 둘째는 옮긴 뒤 경로가 정확히 한도에 닿는다
            save_photo(self.root / name, "음식", len(name))
            self.scan()
            self.confirm(name)
        self.assertEqual(build_plan(self.store, self.config).blockers, [])
        self.config.file_mode = "copy"
        self.assertIn("2개", build_plan(self.store, self.config).blockers[0])

    def test_plan_stays_inside_the_library(self) -> None:
        save_photo(self.root / "x.jpg", "음식", 1)
        outside = self.tmp / "outside"
        outside.mkdir()
        (outside / "남의 것.lrcat").write_bytes(b"x")
        link_dir(self.root / "밖", outside)
        link_dir(self.root / "자기 자신", self.root)
        (self.root / "음식").mkdir()
        link_dir(self.root / "음식" / "x.jpg", outside)  # 링크도 이름은 차지한다
        self.scan()
        self.confirm("x.jpg")
        plan = build_plan(self.store, self.config)
        self.assertEqual((plan.warnings, plan.groups[0].files[0].dst), ([], "음식/x (2).jpg"))

    def test_folder_replaced_by_link_does_not_stop_undo(self) -> None:
        for name, folder in (("x.jpg", "음식"), ("y.jpg", "피규어")):
            save_photo(self.root / name, folder, ord(name[0]))
        self.scan()
        self.confirm("x.jpg")
        self.confirm("y.jpg", "피규어/실내")
        before = tree_hashes(self.root)
        plan = build_plan(self.store, self.config)
        report = execute(self.store, self.ws, plan, plan.digest)
        last = plan.groups[-1].files[0].dst.split("/")[0]  # 되돌리기가 가장 먼저 만나는 폴더
        (self.root / last).rename(self.tmp / "옮겨 감")
        link_dir(self.root / last, self.tmp / "옮겨 감")
        result = undo(self.ws, report.manifest, self.store)
        self.assertEqual((result.restored, len(result.failed)), (1, 1))
        self.assertTrue(os.path.lexists(self.root / last), "사용자가 만든 링크를 지우면 안 된다")
        os.rmdir(self.root / last) if os.name == "nt" else (self.root / last).unlink()
        (self.tmp / "옮겨 감").rename(self.root / last)
        self.assertEqual(undo(self.ws, report.manifest, self.store).failed, [])
        self.assertEqual(tree_hashes(self.root), before)

    def test_edited_file_is_not_moved_and_edited_copy_is_not_deleted(self) -> None:
        save_photo(self.root / "x.jpg", "음식", 1)
        self.scan()
        self.confirm("x.jpg")
        plan = build_plan(self.store, self.config)
        original = (self.root / "x.jpg").read_bytes()
        (self.root / "x.jpg").write_bytes(original + b"edit")
        self.assertEqual(execute(self.store, self.ws, plan, plan.digest).done_files, 0)
        self.assertEqual(build_plan(self.store, self.config).held, {"스캔 뒤 사라지거나 바뀐 파일": 1})

        self.scan()
        self.confirm("x.jpg")
        self.config.file_mode = "copy"
        plan = build_plan(self.store, self.config)
        report = execute(self.store, self.ws, plan, plan.digest)
        copy = self.root / "음식" / "x.jpg"
        copy.write_bytes(b"my retouch")
        self.assertEqual(len(undo(self.ws, report.manifest, self.store).failed), 1)
        self.assertEqual(copy.read_bytes(), b"my retouch")

    def test_undo_brings_back_retouched_photo_without_losing_the_edit(self) -> None:
        save_photo(self.root / "x.jpg", "음식", 1)
        self.scan()
        self.confirm("x.jpg")
        plan = build_plan(self.store, self.config)
        report = execute(self.store, self.ws, plan, plan.digest)
        (self.root / "음식" / "x.jpg").write_bytes(b"retouched")
        undo(self.ws, report.manifest, self.store)
        self.assertEqual((self.root / "x.jpg").read_bytes(), b"retouched")

    def test_undo_does_not_overwrite_new_file_at_old_place(self) -> None:
        save_photo(self.root / "x.jpg", "음식", 1)
        self.scan()
        self.confirm("x.jpg")
        plan = build_plan(self.store, self.config)
        report = execute(self.store, self.ws, plan, plan.digest)
        (self.root / "x.jpg").write_bytes(b"new photo")
        self.assertEqual(len(undo(self.ws, report.manifest, self.store).failed), 1)
        self.assertEqual((self.root / "x.jpg").read_bytes(), b"new photo")
        self.assertTrue((self.root / "음식" / "x.jpg").exists())

    def test_mock_labels_cannot_move_real_photos(self) -> None:
        for seed in range(3):
            save_photo(self.root / f"{seed}.jpg", seed=seed)
        self.scan()
        with self.store.tx() as db:
            for row in self.store.rows("SELECT id FROM photos"):
                db.execute("INSERT INTO decisions VALUES (?,'음식','음식','A','[]',0.9,'auto_s1',0,0,'[]',0,1,'t')", (row["id"],))
        plan = build_plan(self.store, self.config)
        self.assertTrue(plan.blockers)
        with self.assertRaises(SafetyError):
            execute(self.store, self.ws, plan, plan.digest)
        for seed in range(3):
            self.confirm(f"{seed}.jpg")
        self.assertEqual(build_plan(self.store, self.config).blockers, [], "직접 확정한 사진은 옮길 수 있다")

    def test_manifest_cannot_reach_outside(self) -> None:
        drive_relative = ("\\foo.jpg", f"{self.root.drive}foo.jpg") if os.name == "nt" else ()
        for bad in ("../밖.jpg", "/etc/passwd", *drive_relative):
            with self.assertRaises(SafetyError):
                executor._inside(self.root, bad)
        outside = self.tmp / "outside"
        outside.mkdir()
        link_dir(self.root / "link", outside)
        with self.assertRaises(SafetyError):
            executor._inside(self.root, "link/x.jpg")
        with self.assertRaises(SafetyError):
            executor._inside(self.root, "link")
        link_dir(self.tmp / "alias", self.root)
        executor._inside(self.tmp / "alias", "x.jpg")  # 폴더를 링크로 지정했어도 안쪽 파일은 다룬다
        with self.assertRaises(SafetyError):
            undo(self.ws, "../../nope.jsonl")

    def test_held_photos_stay(self) -> None:
        save_photo(self.root / "x.jpg", "음식", 1)
        (self.root / "bad.jpg").write_bytes(b"nope")
        self.scan()
        self.assertEqual(build_plan(self.store, self.config).held, {"읽을 수 없는 파일": 1, "아직 라벨 없음": 1})


class ManifestFormatTests(unittest.TestCase):
    def test_aborted_and_rolled_back_are_not_undone(self) -> None:
        rows = [{"type": "intent", "group": 0, "dst": "a"}, {"type": "done", "group": 0, "dst": "a"},
                {"type": "intent", "group": 1, "dst": "b"}, {"type": "aborted", "group": 1, "dst": "b"},
                {"type": "intent", "group": 2, "dst": "c"}, {"type": "rolled_back", "group": 2, "problems": []}]  # fmt: skip
        live = executor._live_intents(json.loads(json.dumps(rows)))
        self.assertEqual([(e["dst"], e["confirmed"]) for e in live], [("a", True)])
        self.assertTrue(Path(executor.__file__).exists())


if __name__ == "__main__":
    unittest.main()
