from __future__ import annotations

import json
import os
import shutil
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image, ImageFilter

from cascade_studio import review
from cascade_studio.config import Workspace
from cascade_studio.errors import StudioError
from cascade_studio.imaging import hamming, make_thumbnail, phash64, sharpness_score
from cascade_studio.planner import build_plan
from cascade_studio.stage0 import resolve_root, walk_tree
from cascade_studio.synth import render
from tests.cascade_helpers import StudioCase, link_dir, save_photo, tree_hashes

NOON = datetime(2025, 5, 1, 12, 0, 0)


def score(image: Image.Image) -> float:
    return sharpness_score(np.asarray(image.convert("L")))


class SharpnessTests(unittest.TestCase):
    def test_bokeh_background_is_not_blur(self) -> None:
        """배경만 흐린 매크로 사진은 선명해야 하고, 전체를 흐리면 떨어져야 한다."""
        photo = render("피규어", 3)
        self.assertGreater(score(photo), 55)
        self.assertLess(score(photo.filter(ImageFilter.GaussianBlur(3))), 42)

    def test_motion_in_any_axis_is_detected(self) -> None:
        pixels = np.asarray(render("코스프레", 4).convert("L"), np.float32)
        for axis in (0, 1):
            moved = np.mean([np.roll(pixels, k, axis=axis) for k in range(13)], axis=0)
            self.assertLess(sharpness_score(moved), 42, f"axis={axis}")

    def test_tiny_or_flat_image(self) -> None:
        self.assertEqual(sharpness_score(np.zeros((10, 10), np.uint8)), 0.0)
        self.assertEqual(sharpness_score(np.full((300, 300), 128, np.uint8)), 0.0)

    def test_phash_survives_resize_and_recompression(self) -> None:
        photo = render("음식", 9).convert("L")
        self.assertLessEqual(hamming(phash64(photo), phash64(photo.resize((400, 267)))), 4)


class ScanTests(StudioCase):
    def test_scan_never_writes_to_photo_folder(self) -> None:
        save_photo(self.root / "a.jpg", taken=NOON)
        (self.root / "깨짐.jpg").write_bytes(b"\xff\xd8 broken")
        before = tree_hashes(self.root)
        report = self.scan()
        self.assertEqual((report.analyzed, report.failed), (1, 1))
        self.assertEqual(tree_hashes(self.root), before)

    def test_exact_copy_and_burst_share_one_representative(self) -> None:
        for shot in range(3):
            save_photo(self.root / f"SG_{shot}.jpg", seed=7, jitter=shot, taken=NOON + timedelta(seconds=shot))
        shutil.copy(self.root / "SG_0.jpg", self.root / "SG_0 (1).jpg")
        save_photo(self.root / "other.jpg", "풍경", 8, taken=NOON)
        report = self.scan()
        self.assertEqual((report.duplicates, report.clusters, report.representatives), (1, 1, 2))
        copy = self.photo("SG_0 (1).jpg")
        self.assertEqual(copy["duplicate_of"], self.photo("SG_0.jpg")["id"])
        self.assertEqual(copy["cluster_id"], self.photo("SG_2.jpg")["cluster_id"])

    def test_similar_screens_are_not_merged(self) -> None:
        """배치만 비슷하고 내용이 다른 화면은 같은 사진이 아니다."""
        for seed in range(12):
            save_photo(self.root / f"screen_{seed}.png", "스크린샷", seed)
        self.assertEqual(self.scan().representatives, 12)

    def test_representative_is_the_sharpest(self) -> None:
        save_photo(self.root / "1.jpg", seed=7, defect="soft", taken=NOON)
        save_photo(self.root / "2.jpg", seed=7, jitter=1, taken=NOON + timedelta(seconds=1))
        self.scan()
        self.assertEqual(self.photo("2.jpg")["is_rep"], 1)
        self.assertEqual(self.photo("1.jpg")["is_rep"], 0)

    def test_companions_follow_the_jpeg(self) -> None:
        save_photo(self.root / "SG_1.jpg")
        save_photo(self.root / "SG_1.png")
        for name in ("SG_1.ARW", "SG_1.xmp", "SG_1.jpg.xmp", "혼자.ARW"):
            (self.root / name).write_bytes(b"x")
        report = self.scan()
        self.assertEqual(json.loads(self.photo("SG_1.jpg")["companions"]), ["SG_1.ARW", "SG_1.jpg.xmp", "SG_1.xmp"])
        self.assertEqual(json.loads(self.photo("SG_1.png")["companions"]), [])
        self.assertEqual(report.raw_only, 1)

    def test_rescan_is_incremental_and_invalidates_changed_content(self) -> None:
        path = save_photo(self.root / "a.jpg")
        self.scan()
        photo_id = self.photo("a.jpg")["id"]
        with self.store.tx() as db:
            db.execute("INSERT INTO gold VALUES (?,'피규어','피규어/실내','A','human','t')", (photo_id,))
        self.assertEqual(self.scan().unchanged, 1)
        self.assertEqual(self.store.scalar("SELECT count(*) FROM gold"), 1)
        save_photo(path, "음식", 99)
        self.assertEqual(self.scan().analyzed, 1)
        self.assertEqual(self.store.scalar("SELECT count(*) FROM gold"), 0)
        path.unlink()
        self.assertEqual(self.scan().removed, 1)

    def test_workspace_must_be_outside_and_root_is_fixed(self) -> None:
        with self.assertRaises(StudioError):
            resolve_root(self.root, Workspace(self.root / "ws"))
        self.scan()
        other = self.tmp / "other"
        other.mkdir()
        self.root = other
        with self.assertRaises(StudioError):
            self.scan()

    @unittest.skipUnless(hasattr(Path, "symlink_to"), "심볼릭 링크 없음")
    def test_symlinks_are_skipped(self) -> None:
        outside = save_photo(self.tmp / "outside" / "x.jpg")
        try:
            (self.root / "link.jpg").symlink_to(outside)
            (self.root / "dir").symlink_to(outside.parent, target_is_directory=True)
        except OSError:
            self.skipTest("링크를 만들 권한 없음")
        self.assertEqual(self.scan().found, 0)

    def test_linked_folders_are_skipped(self) -> None:
        """Windows 정션은 is_symlink()가 False다. 따라가면 폴더 밖 사진이나 같은 사진이 여러 번 잡힌다."""
        save_photo(self.root / "a.jpg")
        save_photo(self.tmp / "outside" / "x.jpg")
        link_dir(self.root / "밖", self.tmp / "outside")
        link_dir(self.root / "자기 자신", self.root)
        (self.tmp / "사라질 폴더").mkdir()
        link_dir(self.root / "깨진 링크", self.tmp / "사라질 폴더")
        (self.tmp / "사라질 폴더").rmdir()
        (self.tmp / "outside" / "남의 것.lrcat").write_bytes(b"x")
        report = self.scan()
        self.assertEqual((report.found, report.unreadable_dirs), (1, 0))
        self.assertEqual(report.skipped_links, ["깨진 링크", "밖", "자기 자신"])
        self.assertEqual(len(report.warnings), 1, "링크 너머의 카탈로그는 알리지 않는다")
        self.assertIn("깨진 링크, 밖, 자기 자신", report.warnings[0])

    def test_folder_turned_into_link_keeps_labels(self) -> None:
        """사진을 다른 드라이브로 옮기고 정션으로 이어 두면 사라진 사진이 아니다."""
        save_photo(self.root / "a.jpg", seed=1)
        save_photo(self.root / "2023" / "여행" / "b.jpg", seed=50)
        self.scan()
        photo_id = self.photo("2023/여행/b.jpg")["id"]
        review.confirm(self.store, self.taxonomy, photo_id, "음식", "음식", "A")
        with self.store.tx() as db:
            db.execute("INSERT INTO gold VALUES (?,'음식','음식','A','human','t')", (photo_id,))
        (self.root / "2023").rename(self.tmp / "다른 드라이브")
        link_dir(self.root / "2023", self.tmp / "다른 드라이브")
        for _ in range(2):
            report = self.scan()
            self.assertEqual((report.found, report.removed), (1, 0))
            self.assertIn("1장은 라벨을 남겨", report.warnings[0])
            self.assertEqual(self.photo("2023/여행/b.jpg")["status"], "linked")
        plan = build_plan(self.store, self.config)
        self.assertEqual((plan.groups, plan.held["링크로 연결된 위치에 있음"]), ([], 1))
        os.rmdir(self.root / "2023") if os.name == "nt" else (self.root / "2023").unlink()
        (self.tmp / "다른 드라이브").rename(self.root / "2023")
        self.scan()
        self.assertEqual((self.photo("2023/여행/b.jpg")["id"], self.photo("2023/여행/b.jpg")["status"]), (photo_id, "ok"))
        for table in ("gold", "decisions"):
            self.assertEqual(self.store.scalar(f"SELECT count(*) FROM {table}"), 1, table)

    def test_walk_tree_names_links_without_entering(self) -> None:
        (self.root / "a" / "b").mkdir(parents=True)
        (self.root / "a" / "b" / "c.txt").write_bytes(b"x")
        (self.tmp / "outside").mkdir()
        (self.tmp / "outside" / "x.txt").write_bytes(b"x")
        link_dir(self.root / "밖", self.tmp / "outside")
        link_dir(self.root / "a" / "위로", self.root)
        found = {Path(e.path).relative_to(self.root).as_posix(): kind for e, kind in walk_tree(self.root)}
        self.assertEqual(found, {"a": "dir", "a/b": "dir", "a/b/c.txt": "file", "밖": "link", "a/위로": "link"})

    def test_catalog_inside_the_library_is_reported(self) -> None:
        (self.root / ".숨김").mkdir()
        (self.root / ".숨김" / "내 사진.LRCAT").write_bytes(b"x")
        self.assertIn("Lightroom", "".join(self.scan().warnings))

    def test_file_that_cannot_be_checked_does_not_stop_scan_or_lose_labels(self) -> None:
        for name, seed in (("a.jpg", 1), ("b.jpg", 2)):
            save_photo(self.root / name, seed=seed)
        self.scan()
        photo_id = self.photo("b.jpg")["id"]
        with self.store.tx() as db:
            db.execute("INSERT INTO gold VALUES (?,'피규어','피규어/실내','A','human','t')", (photo_id,))
        real_stat, real_open = Path.stat, Path.open

        def stat(path, **kwargs):
            if path.name == "b.jpg":
                raise PermissionError(13, "접근 거부")
            return real_stat(path, **kwargs)

        def opened(path, *args, **kwargs):
            if path.name == "b.jpg":
                raise PermissionError(13, "접근 거부")
            return real_open(path, *args, **kwargs)

        with mock.patch.object(Path, "stat", stat), mock.patch.object(Path, "open", opened):
            report = self.scan()
            save_photo(self.root / "new" / "b.jpg", seed=3)
            self.scan()
        self.assertEqual((report.found, report.failed, report.removed, report.unchanged), (2, 1, 0, 1))
        self.assertEqual(self.photo("new/b.jpg")["status"], "error", "처음 보는 사진은 읽기 실패로 남긴다")
        self.assertEqual(self.photo("b.jpg")["status"], "ok", "전에 읽은 사진은 그대로 둔다")
        report = self.scan()
        self.assertEqual((report.analyzed, report.unchanged), (1, 2))
        self.assertEqual((self.photo("b.jpg")["id"], self.photo("b.jpg")["status"]), (photo_id, "ok"))
        self.assertEqual(self.store.scalar("SELECT count(*) FROM gold"), 1)

    def test_thumbnail_has_no_metadata(self) -> None:
        source = save_photo(self.root / "gps.jpg", taken=NOON, gps=True)
        self.scan()
        self.assertEqual(self.photo("gps.jpg")["has_gps"], 1)
        target = make_thumbnail(source, self.tmp / "t.jpg", 512)
        with Image.open(target) as img:
            self.assertEqual(max(img.size), 512)
            self.assertEqual(len(img.getexif()), 0)


if __name__ == "__main__":
    unittest.main()
