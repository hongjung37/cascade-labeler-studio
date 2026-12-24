"""합성 사진 라이브러리. 실제 폴더에서 흔한 문제(중복, 연사, 흔들림, 손상, 이름 충돌)를 재현한다."""

from __future__ import annotations

import hashlib
import json
import math
import random
import shutil
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from cascade_studio.config import Workspace
from cascade_studio.errors import StudioError
from cascade_studio.planner import SYNTHETIC_MARKER
from cascade_studio.schema import Taxonomy

SIZE = (1200, 800)
Rgb = tuple[int, int, int]
Draw = Callable[[ImageDraw.ImageDraw, random.Random, int, int], None]


def _hue(rng: random.Random, low: int = 40, high: int = 230) -> Rgb:
    return rng.randint(low, high), rng.randint(low, high), rng.randint(low, high)


def _gradient(top: Rgb, bottom: Rgb, size: tuple[int, int]) -> Image.Image:
    ramp = np.linspace(0, 1, size[1], dtype=np.float32)[:, None, None]
    colors = np.array(top, np.float32) * (1 - ramp) + np.array(bottom, np.float32) * ramp
    return Image.fromarray(np.broadcast_to(colors, (size[1], size[0], 3)).astype(np.uint8))


def _bokeh(rng: random.Random, size: tuple[int, int]) -> Image.Image:
    img = _gradient(_hue(rng, 20, 120), _hue(rng, 60, 200), size)
    draw = ImageDraw.Draw(img)
    for _ in range(26):
        r = rng.randint(20, 80)
        x, y = rng.randint(0, size[0]), rng.randint(0, size[1])
        draw.ellipse((x - r, y - r, x + r, y + r), fill=_hue(rng, 90, 250))
    return img.filter(ImageFilter.GaussianBlur(18))


def _person(d: ImageDraw.ImageDraw, x: int, y: int, h: int, hair: Rgb, cloth: Rgb, detail: random.Random) -> None:
    head = h // 7
    d.polygon(
        [(x - h // 6, y), (x + h // 6, y), (x + h // 14, y - h * 3 // 5), (x - h // 14, y - h * 3 // 5)], fill=cloth
    )
    for _ in range(14):  # 옷 주름과 무늬: 피사체에만 고주파가 생긴다
        dx = detail.randint(-h // 9, h // 9)
        d.line((x + dx // 3, y - h * 3 // 5, x + dx, y - 4), fill=tuple(max(0, c - 60) for c in cloth), width=2)
    d.ellipse((x - head, y - h * 4 // 5 - head // 2, x + head, y - h * 3 // 5 + head // 2), fill=hair)
    d.ellipse(
        (x - head * 2 // 3, y - h * 3 // 4 - head // 4, x + head * 2 // 3, y - h * 3 // 5 + head // 3),
        fill=(246, 214, 190),
    )
    for side in (-1, 1):
        ex = x + side * head // 3
        d.ellipse((ex - 6, y - h * 2 // 3 - 8, ex + 6, y - h * 2 // 3 + 6), fill=(30, 40, 80))
        d.ellipse((ex - 2, y - h * 2 // 3 - 6, ex + 2, y - h * 2 // 3 - 2), fill=(255, 255, 255))


def _figure(img: Image.Image, r: random.Random, w: int, h: int) -> None:
    d = ImageDraw.Draw(img)
    x = w // 2 + r.randint(-140, 140)
    d.ellipse((x - 170, h - 110, x + 170, h - 40), fill=(40, 42, 50), outline=(220, 220, 230), width=3)
    _person(d, x, h - 78, r.randint(430, 560), _hue(r, 120, 250), _hue(r), r)


def _cosplay(img: Image.Image, r: random.Random, w: int, h: int) -> None:
    d = ImageDraw.Draw(img)
    for i in range(0, w, 60):
        d.line((i, h, w // 2 + (i - w // 2) // 3, h * 2 // 3), fill=(120, 122, 130), width=2)
    _person(d, w // 2 + r.randint(-200, 200), h + 60, r.randint(700, 860), _hue(r, 140, 255), _hue(r), r)


def _people(img: Image.Image, r: random.Random, w: int, h: int) -> None:
    d = ImageDraw.Draw(img)
    for i in range(r.randint(2, 3)):
        _person(
            d, w * (i + 1) // 4 + r.randint(-30, 30), h + 40, r.randint(520, 640), (45, 32, 28), _hue(r, 60, 200), r
        )


def _landscape(img: Image.Image, r: random.Random, w: int, h: int) -> None:
    d = ImageDraw.Draw(img)
    for layer in range(3):
        base = h * (5 + layer) // 9
        points = [(0, h)] + [(x, base + int(70 * math.sin(x / (90 + 40 * layer) + r.random() * 6)) + r.randint(-14, 14))
                             for x in range(0, w + 24, 24)] + [(w, h)]  # fmt: skip
        d.polygon(points, fill=(40 + 20 * layer, 90 - 12 * layer, 70 - 10 * layer))
    for _ in range(400):
        x, y = r.randint(0, w), r.randint(h * 7 // 9, h)
        d.line((x, y, x + r.randint(-4, 4), y - r.randint(6, 18)), fill=(90, r.randint(110, 170), 70), width=1)


def _food(img: Image.Image, r: random.Random, w: int, h: int) -> None:
    d = ImageDraw.Draw(img)
    x, y = w // 2, h // 2 + 40
    d.ellipse((x - 330, y - 250, x + 330, y + 250), fill=(244, 243, 238), outline=(190, 190, 186), width=5)
    for _ in range(150):
        a, q = r.random() * 6.28, r.random() ** 0.5
        px, py, s = x + math.cos(a) * 230 * q, y + math.sin(a) * 160 * q, r.randint(8, 34)
        d.ellipse((px - s, py - s, px + s, py + s), fill=(r.randint(150, 240), r.randint(60, 170), r.randint(20, 80)),
                  outline=(90, 50, 20))  # fmt: skip


def _animal(img: Image.Image, r: random.Random, w: int, h: int) -> None:
    d = ImageDraw.Draw(img)
    x, y, fur = w // 2 + r.randint(-120, 120), h // 2 + 60, _hue(r, 90, 210)
    for side in (-1, 1):
        d.polygon([(x + side * 210, y - 60), (x + side * 190, y - 330), (x + side * 40, y - 210)], fill=fur)
        d.ellipse((x + side * 90 - 38, y - 70, x + side * 90 + 38, y + 10), fill=(240, 220, 90))
        d.ellipse((x + side * 90 - 11, y - 66, x + side * 90 + 11, y + 6), fill=(10, 10, 10))
    d.ellipse((x - 220, y - 240, x + 220, y + 200), fill=fur)
    for side in (-1, 1):
        d.ellipse((x + side * 90 - 38, y - 70, x + side * 90 + 38, y + 10), fill=(240, 220, 90))
        d.ellipse((x + side * 90 - 11, y - 66, x + side * 90 + 11, y + 6), fill=(10, 10, 10))
        for k in range(4):
            d.line((x + side * 40, y + 60 + 8 * k, x + side * 260, y + 30 + 28 * k), fill=(250, 250, 250), width=2)
    for _ in range(500):
        a, q = r.random() * 6.28, 0.8 + r.random() * 0.2
        px, py = x + math.cos(a) * 220 * q, y - 20 + math.sin(a) * 220 * q
        d.line((px, py, px + math.cos(a) * 14, py + math.sin(a) * 14), fill=tuple(max(0, c - 45) for c in fur), width=1)


def _document(img: Image.Image, r: random.Random, w: int, h: int) -> None:
    d = ImageDraw.Draw(img)
    left = r.randint(200, 320)
    d.rectangle((left, 30, w - left, h), fill=(250, 249, 244))
    for row in range(70, h - 20, 22):
        x = left + 40
        while x < w - left - 60:
            n = r.randint(14, 64)
            if r.random() < 0.9:
                d.rectangle((x, row, x + n, row + 8), fill=(50, 50, 54))
            x += n + 9


def _screenshot(img: Image.Image, r: random.Random, w: int, h: int) -> None:
    accent = _hue(r, 60, 220)
    d = ImageDraw.Draw(img)
    d.rectangle((0, 0, w, h), fill=(28, 30, 36))
    d.rectangle((0, 0, w, 54), fill=accent)
    d.rectangle((0, 54, 230, h), fill=(40, 43, 52))
    for i in range(9):
        d.rectangle((24, 86 + i * 62, 24 + r.randint(80, 180), 100 + i * 62), fill=(170, 174, 186))
    for i in range(3):
        for j in range(3):
            box = (260 + i * 310, 84 + j * 236, 545 + i * 310, 296 + j * 236)
            d.rectangle(box, fill=(52, 56, 68), outline=accent if (i + j) % 3 == 0 else (80, 84, 98), width=3)
            for k in range(4):
                d.rectangle((box[0] + 18, box[1] + 26 + k * 34, box[0] + 18 + r.randint(60, 230), box[1] + 38 + k * 34),
                            fill=(190, 194, 206))  # fmt: skip


def _other(img: Image.Image, r: random.Random, w: int, h: int) -> None:
    d = ImageDraw.Draw(img)
    for _ in range(46):
        x, y = r.randint(0, w), r.randint(0, h)
        d.line((x, y, x + r.randint(-260, 260), y + r.randint(-260, 260)), fill=_hue(r), width=r.randint(2, 16))


_DRAWERS: dict[str, tuple[Callable[[Image.Image, random.Random, int, int], None], bool, tuple[str, ...]]] = {
    "피규어": (_figure, True, ("피규어", "디오라마")),
    "코스프레": (_cosplay, False, ("코스프레어",)),
    "인물": (_people, False, ("가족",)),
    "풍경": (_landscape, False, ("산", "들판")),
    "음식": (_food, True, ("접시 요리",)),
    "동물": (_animal, True, ("고양이",)),
    "문서": (_document, False, ("서류",)),
    "스크린샷": (_screenshot, False, ("화면",)),
    "기타": (_other, False, ("추상 무늬",)),
}
_WEIGHTS = {
    "피규어": 30,
    "코스프레": 18,
    "인물": 11,
    "풍경": 11,
    "음식": 9,
    "동물": 7,
    "문서": 5,
    "스크린샷": 6,
    "기타": 3,
}
_CAMERAS = [("ILCE-7CM2", "24-70mm F2.8 DG DN II", 50.0), ("ILCE-7CM2", "FE 50mm F2.8 Macro", 50.0),
            ("Canon EOS 550D", "EF-S18-55mm f/3.5-5.6 IS", 35.0)]  # fmt: skip


def render(category: str, seed: int, *, jitter: int = 0, defect: str | None = None) -> Image.Image:
    """같은 seed는 같은 장면이다. jitter는 연사 컷 사이의 작은 움직임."""
    rng = random.Random(seed)
    drawer, shallow, _ = _DRAWERS[category]
    pad = 40
    size = (SIZE[0] + pad * 2, SIZE[1] + pad * 2)
    img = (
        _bokeh(rng, size)
        if shallow or category == "코스프레"
        else _gradient(_hue(rng, 120, 235), _hue(rng, 70, 200), size)
    )
    drawer(img, rng, *size)
    move = random.Random(seed * 1000 + jitter)
    dx, dy = (move.randint(-9, 9), move.randint(-6, 6)) if jitter else (0, 0)
    img = img.crop((pad + dx, pad + dy, pad + dx + SIZE[0], pad + dy + SIZE[1]))
    if defect == "motion":
        arr = np.asarray(img, np.float32)
        img = Image.fromarray(np.mean([np.roll(arr, k, axis=1) for k in range(-16, 17, 2)], axis=0).astype(np.uint8))
        img = img.filter(ImageFilter.GaussianBlur(3))
    elif defect == "soft":
        img = img.filter(ImageFilter.GaussianBlur(2.2))
    noise = np.random.default_rng(seed * 1000 + jitter).normal(0, 0.6, (SIZE[1], SIZE[0], 1))
    return Image.fromarray(np.clip(np.asarray(img, np.float32) + noise, 0, 255).astype(np.uint8))


def _exif(moment: datetime, camera: tuple[str, str, float], rng: random.Random, gps: bool) -> Image.Exif:
    exif = Image.Exif()
    exif[0x010F], exif[0x0110] = "SONY" if "ILCE" in camera[0] else "Canon", camera[0]
    ifd = exif.get_ifd(0x8769)
    ifd[0x9003] = moment.strftime("%Y:%m:%d %H:%M:%S")
    ifd[0x9291] = f"{moment.microsecond // 10000:02d}"
    ifd[0xA434], ifd[0x920A], ifd[0x829D] = camera[1], camera[2], rng.choice([1.8, 2.8, 4.0, 5.6])
    ifd[0x8827], ifd[0x829A] = rng.choice([100, 400, 1600, 3200]), 1 / rng.choice([60, 125, 250])
    if gps:
        place = exif.get_ifd(0x8825)
        place[1], place[2], place[3], place[4] = "N", (37.0, 33.0, 6.0), "E", (126.0, 56.0, 28.0)
    return exif


def generate(
    target: Path, workspace: Workspace, taxonomy: Taxonomy, *, scenes: int = 240, seed: int = 20261224
) -> dict[str, Any]:
    """target에 합성 라이브러리를, 작업 공간에 정답 파일을 만든다. 이미 파일이 있는 폴더에는 쓰지 않는다."""
    if target.exists() and any(target.iterdir()):
        raise StudioError(f"비어 있지 않은 폴더에는 합성 사진을 만들지 않습니다: {target}")
    unknown = set(taxonomy.category_keys) - set(_DRAWERS)
    if unknown:
        raise StudioError(f"합성 장면이 없는 카테고리: {', '.join(sorted(unknown))}")
    target.mkdir(parents=True, exist_ok=True)
    workspace.ensure()
    (target / SYNTHETIC_MARKER).write_text("합성 데이터 폴더. 실제 사진이 아닙니다.\n", encoding="utf-8")
    rng = random.Random(seed)
    inbox = [
        "",
        "새 폴더",
        "새 폴더 (2)",
        "DCIM/100MSDCF",
        "DCIM/101MSDCF",
        "카톡 받은 사진",
        "정리해야함/2025",
        "바탕화면 백업",
    ]
    options = {c: taxonomy.folders_of(c) for c in taxonomy.category_keys}
    truth: list[dict[str, Any]] = []
    stats = {"scenes": scenes, "files": 0, "burst_extra": 0, "exact_copies": 0, "blurred": 0, "soft": 0, "raw": 0,
             "xmp": 0, "corrupt": 0, "name_collisions": 0, "gps": 0}  # fmt: skip
    clock = datetime(2024, 3, 2, 9, 0)
    serial = 900
    used: set[Path] = set()

    def write(path: Path, image: Image.Image, exif: Image.Exif | None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        extra = {"exif": exif} if exif else {}
        if path.suffix == ".png":
            image.save(path)
        else:
            image.save(path, "JPEG", quality=88, **extra)
        used.add(path)
        stats["files"] += 1

    names = list(_WEIGHTS)
    for scene in range(scenes):
        category = names[scene] if scene < len(names) else rng.choices(names, [_WEIGHTS[n] for n in names])[0]
        folder = rng.choice(options[category])
        difficulty = round(rng.random(), 3)
        clock += timedelta(hours=rng.uniform(2, 90))
        camera, gps = rng.choice(_CAMERAS), rng.random() < 0.3
        burst = (
            rng.choice([2, 3, 3, 4, 6])
            if category in ("피규어", "코스프레", "동물", "인물") and rng.random() < 0.38
            else 1
        )
        is_screen = category == "스크린샷"
        parent = target / rng.choice(inbox)
        for shot in range(burst):
            serial += 1
            roll = rng.random()
            defect = None if is_screen else "motion" if roll < 0.07 else "soft" if roll < 0.13 else None
            image = render(category, seed + scene, jitter=shot, defect=defect)
            name = f"스크린샷_{scene:04d}.png" if is_screen else f"SG_{serial:05d}.jpg"
            if not is_screen and rng.random() < 0.06:
                name = rng.choice(["IMG_0001.jpg", "사진.jpg", "KakaoTalk_photo.jpg"])
            path = parent / name
            while path in used:
                path = path.with_name(f"{path.stem}_{serial}{path.suffix}")
            stats["name_collisions"] += name in ("IMG_0001.jpg", "사진.jpg", "KakaoTalk_photo.jpg")
            moment = clock + timedelta(seconds=0.6 * shot)
            write(path, image, None if is_screen else _exif(moment, camera, rng, gps))
            stats["gps"] += gps and not is_screen
            stats["burst_extra"] += shot > 0
            stats["blurred"] += defect == "motion"
            stats["soft"] += defect == "soft"
            if category in ("피규어", "코스프레") and rng.random() < 0.25:
                path.with_suffix(".ARW").write_bytes(b"SYNTHETIC-RAW" + rng.randbytes(2048))
                stats["raw"] += 1
            if category == "피규어" and rng.random() < 0.25:
                path.with_suffix(".xmp").write_text("<x:xmpmeta xmlns:x='adobe:ns:meta/'/>\n", encoding="utf-8")
                stats["xmp"] += 1
            grade = "C" if defect == "motion" else "B" if defect == "soft" else rng.choices("AB", [0.62, 0.38])[0]
            truth.append({
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "category": category, "folder": folder,
                "grade": grade, "subjects": list(_DRAWERS[category][2]), "difficulty": difficulty, "scene": scene,
                "defect": defect, "folder_options": options,
            })  # fmt: skip
            if rng.random() < 0.08:
                copy = target / rng.choice(inbox) / f"{path.stem} (1){path.suffix}"
                if copy not in used:
                    copy.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(path, copy)
                    used.add(copy)
                    stats["files"] += 1
                    stats["exact_copies"] += 1
    broken = target / "새 폴더" / "깨진사진.jpg"
    broken.parent.mkdir(exist_ok=True)
    broken.write_bytes(b"\xff\xd8\xff\xe0 not really a jpeg")
    stats["corrupt"] = 1
    stats["files"] += 1
    with workspace.truth_file.open("w", encoding="utf-8", newline="\n") as fh:
        fh.writelines(json.dumps(t, ensure_ascii=False) + "\n" for t in truth)
    return stats


def load_truth_as_gold(store: Any, workspace: Workspace, count: int, seed: int = 11) -> int:
    """데모용: 무작위로 뽑은 골드 표본의 정답을 truth 파일로 채운다."""
    from cascade_studio.evaluate import draw_gold_sample
    from cascade_studio.store import now_iso

    draw_gold_sample(store, count, seed)
    truth = {}
    for line in workspace.truth_file.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        truth[row["sha256"]] = row
    filled = 0
    with store.tx() as db:
        for row in store.rows(
            "SELECT g.photo_id, p.sha256 FROM gold g JOIN photos p ON p.id=g.photo_id WHERE g.category IS NULL"
        ):
            answer = truth.get(row["sha256"])
            if answer:
                db.execute("UPDATE gold SET category=?, folder=?, grade=?, source='synthetic', created_at=? WHERE photo_id=?",
                           (answer["category"], answer["folder"], answer["grade"], now_iso(), row["photo_id"]))  # fmt: skip
                filled += 1
    return filled
