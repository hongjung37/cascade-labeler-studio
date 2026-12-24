"""이미지 해시, 선명도, 썸네일. 모두 로컬 계산이며 원본을 쓰지 않는다."""

from __future__ import annotations

import hashlib
import io
import math
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageCms, ImageOps

Image.MAX_IMAGE_PIXELS = 300_000_000  # 이보다 큰 파일은 압축 폭탄으로 보고 오류 처리

try:  # HEIC는 선택 의존성
    from pillow_heif import register_heif_opener  # type: ignore[import-not-found]

    register_heif_opener()
    HEIF_AVAILABLE = True
except ImportError:
    HEIF_AVAILABLE = False

ANALYSIS_EDGE = 1024
_GRID = 8


def _dct_basis(size: int) -> np.ndarray:
    n = np.arange(size)
    basis: np.ndarray = np.cos(np.pi * (2 * n[None, :] + 1) * n[:, None] / (2 * size)).astype(np.float32)
    return basis


_DCT32, _DCT64 = _dct_basis(32), _dct_basis(64)


@dataclass(frozen=True)
class ImageFacts:
    width: int
    height: int
    format: str
    captured_at: str | None
    camera: str | None
    lens: str | None
    focal: float | None
    fnumber: float | None
    iso: int | None
    exposure: str | None
    has_gps: bool
    phash: int
    dhash: int
    fine: int
    mean_rgb: tuple[int, int, int]
    texture: float
    sharpness: float
    clipped: float


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _dct_hash(gray: Image.Image, basis: np.ndarray, keep: int) -> int:
    size = len(basis)
    pixels = np.asarray(gray.resize((size, size), Image.Resampling.LANCZOS), dtype=np.float32)
    low = (basis @ pixels @ basis.T)[:keep, :keep].flatten()
    bits = low > np.median(low[1:])  # DC 성분은 중앙값 계산에서 뺀다
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


def phash64(gray: Image.Image) -> int:
    """64비트 pHash. 연사 후보를 빠르게 찾는 데 쓴다."""
    return _dct_hash(gray, _DCT32, 8)


def phash256(gray: Image.Image) -> int:
    """256비트 pHash. 화면 배치만 비슷한 스크린샷·문서를 같은 사진으로 오인하지 않기 위한 확인용."""
    return _dct_hash(gray, _DCT64, 16)


def dhash64(gray: Image.Image) -> int:
    pixels = np.asarray(gray.resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
    return int.from_bytes(np.packbits(pixels[:, :-1] > pixels[:, 1:]).tobytes(), "big")


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def sharpness_score(gray: np.ndarray) -> float:
    """0~100. 가장 선명한 구역에서, 가장 흐린 방향의 2차 미분 에너지를 잰다.

    - 화면 전체 평균을 쓰면 배경 보케가 넓은 매크로·인물 사진이 모두 흔들린 사진으로 잡힌다.
    - 방향을 합치면 한쪽으로만 흔들린 사진이 흔들린 방향의 직각 성분 때문에 선명하다고 나온다.
    """
    g = gray.astype(np.float32)
    if min(g.shape) < 8 * _GRID:
        return 0.0
    centre = 2 * g[1:-1, 1:-1]
    weakest = min(
        2 * _best_tiles(g[1:-1, :-2] + g[1:-1, 2:] - centre),
        2 * _best_tiles(g[:-2, 1:-1] + g[2:, 1:-1] - centre),
        _best_tiles(g[:-2, :-2] + g[2:, 2:] - centre),
        _best_tiles(g[:-2, 2:] + g[2:, :-2] - centre),
    )
    return round(min(100.0, 100.0 * math.log1p(weakest) / math.log1p(5000.0)), 1)


def _best_tiles(response: np.ndarray) -> float:
    """8x8 타일 분산의 상위 구역 평균. 최댓값 한 칸은 핫픽셀이나 글자일 수 있어 뺀다."""
    th, tw = response.shape[0] // _GRID, response.shape[1] // _GRID
    tiles = response[: th * _GRID, : tw * _GRID].reshape(_GRID, th, _GRID, tw).transpose(0, 2, 1, 3)
    variances = np.sort(tiles.reshape(_GRID * _GRID, -1).var(axis=1))
    return float(variances[-4:-1].mean())


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def _text(value: Any) -> str | None:
    if isinstance(value, bytes):
        value = value.decode("utf-8", "replace")
    text = str(value or "").replace("\x00", "").strip()
    return text[:80] or None


def _capture_time(ifd: dict[int, Any]) -> str | None:
    """EXIF 촬영 시각만 쓴다. 파일 수정일은 복사하면 바뀌므로 촬영일로 간주하지 않는다."""
    for tag, sub_tag in ((0x9003, 0x9291), (0x9004, 0x9292)):
        raw = _text(ifd.get(tag))
        if not raw:
            continue
        try:
            moment = datetime.strptime(raw[:19], "%Y:%m:%d %H:%M:%S")
        except ValueError:
            continue
        if moment.year < 1990:
            continue
        sub = "".join(ch for ch in (_text(ifd.get(sub_tag)) or "") if ch.isdigit())[:6]
        return moment.isoformat() + (f".{sub.ljust(6, '0')}" if sub else "")
    return None


def analyze_image(path: Path) -> ImageFacts:
    with Image.open(path) as img:
        img_format = img.format or path.suffix.lstrip(".").upper()
        width, height = img.size
        exif = img.getexif()
        ifd = exif.get_ifd(0x8769)
        has_gps = bool(exif.get_ifd(0x8825))
        if exif.get(0x0112) in (5, 6, 7, 8):
            width, height = height, width
        img.draft("RGB", (ANALYSIS_EDGE, ANALYSIS_EDGE))  # JPEG은 축소 디코딩으로 3~8배 빠르다
        work = ImageOps.exif_transpose(img)
        work = flatten_rgb(work)
        work.thumbnail((ANALYSIS_EDGE, ANALYSIS_EDGE), Image.Resampling.LANCZOS)
    gray_img = work.convert("L")
    gray = np.asarray(gray_img)
    small = np.asarray(work.resize((16, 16), Image.Resampling.BOX), dtype=np.float32)
    mean = small.reshape(-1, 3).mean(axis=0)
    iso_value = ifd.get(0x8827)
    if isinstance(iso_value, (tuple, list)):
        iso_value = iso_value[0] if iso_value else None
    iso = _number(iso_value)
    seconds = _number(ifd.get(0x829A))
    exposure = None
    if seconds:
        exposure = f"1/{round(1 / seconds)}" if seconds < 0.4 else f"{seconds:g}"
    return ImageFacts(
        width=width,
        height=height,
        format=img_format,
        captured_at=_capture_time(ifd),
        camera=_text(exif.get(0x0110)),
        lens=_text(ifd.get(0xA434)),
        focal=_number(ifd.get(0x920A)),
        fnumber=_number(ifd.get(0x829D)),
        iso=int(iso) if iso else None,
        exposure=exposure,
        has_gps=has_gps,
        phash=phash64(gray_img),
        dhash=dhash64(gray_img),
        fine=phash256(gray_img),
        mean_rgb=(int(mean[0]), int(mean[1]), int(mean[2])),
        texture=round(float(gray.std()), 2),
        sharpness=sharpness_score(gray),
        clipped=round(float(((gray >= 252) | (gray <= 3)).mean()), 4),
    )


def flatten_rgb(img: Image.Image) -> Image.Image:
    if img.mode in ("RGBA", "LA") or "transparency" in img.info:
        rgba = img.convert("RGBA")
        canvas = Image.new("RGB", rgba.size, (255, 255, 255))
        canvas.paste(rgba, mask=rgba.getchannel("A"))
        return canvas
    return img if img.mode == "RGB" else img.convert("RGB")


def _to_srgb(img: Image.Image) -> Image.Image:
    profile = img.info.get("icc_profile")
    if not profile:
        return flatten_rgb(img)
    try:
        source = ImageCms.ImageCmsProfile(io.BytesIO(profile))
        base = img if img.mode in ("RGB", "CMYK", "L") else flatten_rgb(img)
        converted = ImageCms.profileToProfile(base, source, ImageCms.createProfile("sRGB"), outputMode="RGB")
        return converted if converted is not None else flatten_rgb(img)
    except (ImageCms.PyCMSError, OSError, ValueError):
        return flatten_rgb(img)


def thumb_size(width: int, height: int, edge: int) -> tuple[int, int]:
    scale = min(1.0, edge / max(width, height, 1))
    return max(1, round(width * scale)), max(1, round(height * scale))


def make_thumbnail(source: Path, target: Path, edge: int, quality: int = 82) -> Path:
    """회전과 색공간을 적용한 뒤 새로 인코딩한다. EXIF(GPS 포함)는 넣지 않는다."""
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as img:
        img.draft("RGB", (edge, edge))
        work = _to_srgb(ImageOps.exif_transpose(img))
        work.thumbnail((edge, edge), Image.Resampling.LANCZOS)
        clean = Image.new("RGB", work.size)
        clean.paste(work)
    tmp = target.with_name(f"{target.name}.{os.getpid()}.{id(clean):x}.tmp")
    clean.save(tmp, "JPEG", quality=quality)
    os.replace(tmp, target)
    return target
