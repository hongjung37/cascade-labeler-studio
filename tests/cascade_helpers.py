"""Cascade 테스트 공용 도구. 외부 API와 실제 사진을 쓰지 않는다."""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from PIL import Image

from cascade_studio.adapters import MockTransport
from cascade_studio.cascade import Cascade
from cascade_studio.config import StudioConfig, Workspace
from cascade_studio.schema import load_taxonomy
from cascade_studio.stage0 import scan
from cascade_studio.store import Store
from cascade_studio.synth import generate, render


def tree_hashes(root: Path) -> dict[str, str]:
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def link_dir(link: Path, target: Path) -> None:
    """폴더 링크를 만든다. Windows에서는 관리자 권한이 필요 없는 정션을 쓴다."""
    if os.name == "nt":
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)


def save_photo(path: Path, category: str = "피규어", seed: int = 1, *, jitter: int = 0, defect: str | None = None,
               taken: datetime | None = None, gps: bool = False) -> Path:  # fmt: skip
    path.parent.mkdir(parents=True, exist_ok=True)
    image = render(category, seed, jitter=jitter, defect=defect)
    if path.suffix == ".png":
        image.save(path)
        return path
    exif = Image.Exif()
    if taken:
        exif.get_ifd(0x8769)[0x9003] = taken.strftime("%Y:%m:%d %H:%M:%S")
    if gps:
        exif.get_ifd(0x8825)[1] = "N"
    image.save(path, "JPEG", quality=88, exif=exif)
    return path


class StudioCase(unittest.TestCase):
    """빈 사진 폴더와 작업 공간."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="cascade-")).resolve()
        self.root = self.tmp / "사진 폴더"
        self.root.mkdir()
        self.ws = Workspace(self.tmp / "ws").ensure()
        self.config = StudioConfig(workers=2, audit_rate=0.0)
        self.taxonomy = load_taxonomy()
        self.store = Store(self.ws.db)
        self.addCleanup(self._cleanup)

    def _cleanup(self) -> None:
        self.store.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def scan(self):
        return scan(self.store, self.ws, self.root, self.config)

    def engine(self, transport=None) -> Cascade:
        transport = transport or MockTransport(self.ws.truth_file, fault_rate=0.0)
        return Cascade(self.store, self.ws, self.config, self.taxonomy, transport)

    def photo(self, rel: str):
        row = self.store.one("SELECT * FROM photos WHERE rel_path=?", (rel,))
        self.assertIsNotNone(row, rel)
        return row


class SyntheticCase(unittest.TestCase):
    """한 번 만든 합성 라이브러리를 테스트마다 복사해 쓴다."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.base = Path(tempfile.mkdtemp(prefix="cascade-base-")).resolve()
        ws = Workspace(cls.base / "ws").ensure()
        cls.stats = generate(cls.base / "photos", ws, load_taxonomy(), scenes=36, seed=5)
        store = Store(ws.db)
        cls.taxonomy = load_taxonomy()
        # 경로에 임시 폴더가 들어가므로 스캔은 복사본에서 한다
        store.close()
        ws.db.unlink()

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.base, ignore_errors=True)

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="cascade-")).resolve()
        shutil.copytree(self.base / "photos", self.tmp / "photos")
        shutil.copytree(self.base / "ws", self.tmp / "ws")
        self.root = self.tmp / "photos"
        self.ws = Workspace(self.tmp / "ws").ensure()
        self.config = StudioConfig(workers=2)
        self.store = Store(self.ws.db)
        self.addCleanup(self._cleanup)

    def _cleanup(self) -> None:
        self.store.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def label_all(self, fault_rate: float = 0.0) -> Cascade:
        scan(self.store, self.ws, self.root, self.config)
        engine = Cascade(self.store, self.ws, self.config, self.taxonomy,
                         MockTransport(self.ws.truth_file, fault_rate=fault_rate))  # fmt: skip
        engine.run()
        return engine
