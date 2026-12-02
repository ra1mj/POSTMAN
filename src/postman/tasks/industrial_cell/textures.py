"""Procedural high-resolution industrial textures and repository texture paths."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

_REPO_ROOT = Path(__file__).resolve().parents[4]
_TEXTURE_DIR = _REPO_ROOT / "assets/scenes/industrial_cell/textures"
_FURNITURE_TEX_DIR = _REPO_ROOT / "third_party/scenes/furniture_sim/common/textures"


def _save_png(path: Path, rgb: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB").save(tmp_path, format="PNG")
    os.replace(tmp_path, path)
    return path


def _make_epoxy_concrete(size: int = 1024) -> np.ndarray:
    rng = np.random.default_rng(101)
    base = np.full((size, size, 3), np.array([118.0, 124.0, 132.0]), dtype=np.float32)
    fine = rng.normal(0.0, 1.8, (size, size, 1)).astype(np.float32)
    coarse = rng.normal(0.0, 2.2, (size // 4, size // 4, 1)).astype(np.float32)
    coarse_up = np.kron(coarse, np.ones((4, 4, 1), dtype=np.float32))
    img = base + fine + coarse_up
    # Clean architectural epoxy slab expansion seams (2x2 slabs per tile)
    for k in (0, size // 2):
        img[max(0, k - 2) : min(size, k + 2), :, :] *= 0.72
        img[:, max(0, k - 2) : min(size, k + 2), :] *= 0.72
        if k + 3 < size:
            img[k + 2 : k + 3, :, :] += 8.0
            img[:, k + 2 : k + 3, :] += 8.0
    return img


def _make_hazard_chevron(size: int = 512) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size]
    band = ((xx + yy) // 48) % 2 == 0
    yellow = np.array([238.0, 178.0, 24.0], dtype=np.float32)
    black = np.array([26.0, 28.0, 32.0], dtype=np.float32)
    rng = np.random.default_rng(202)
    noise = rng.normal(0.0, 3.0, (size, size, 1)).astype(np.float32)
    img = np.where(band[..., None], yellow, black) + noise
    return img


def _make_corrugated_wall(width: int = 1024, height: int = 512) -> np.ndarray:
    x = np.linspace(0.0, 32.0 * 2.0 * np.pi, width, dtype=np.float32)[None, :]
    rib = 0.5 + 0.5 * np.sin(x)
    base = np.full((height, width, 3), np.array([154.0, 160.0, 168.0]), dtype=np.float32)
    base *= (0.86 + 0.16 * rib)[..., None]
    # Dark industrial steel kick-dado on the bottom 30%
    dado_end = int(height * 0.72)
    base[dado_end:, :, :] *= 0.48
    base[dado_end - 8 : dado_end, :, :] = np.array([225.0, 168.0, 28.0], dtype=np.float32)
    # Clerestory bright frosted industrial windows near top 12%..28%
    w_top, w_bot = int(height * 0.12), int(height * 0.28)
    for col0 in range(64, width - 96, 256):
        base[w_top:w_bot, col0 : col0 + 160, :] = np.array([228.0, 238.0, 246.0], dtype=np.float32)
        base[w_top - 4 : w_top, col0 - 4 : col0 + 164, :] = 52.0
        base[w_bot : w_bot + 4, col0 - 4 : col0 + 164, :] = 52.0
    return base


def _make_conveyor_rollers(size: int = 512) -> np.ndarray:
    y = np.linspace(0.0, 12.0 * 2.0 * np.pi, size, dtype=np.float32)[:, None]
    shade = 0.52 + 0.45 * np.maximum(np.sin(y), -0.45)
    dark_gap = (np.sin(y) < -0.55)[..., None]
    steel = (
        np.full((size, size, 3), np.array([185.0, 194.0, 204.0]), dtype=np.float32)
        * shade[..., None]
    )
    bed = np.full((size, size, 3), np.array([34.0, 38.0, 44.0]), dtype=np.float32)
    img = np.where(dark_gap, bed, steel)
    # Dark green/steel conveyor side edge guards
    img[:, :28, :] = np.array([42.0, 58.0, 52.0], dtype=np.float32)
    img[:, -28:, :] = np.array([42.0, 58.0, 52.0], dtype=np.float32)
    return img


def _make_klt_tote(size: int = 512) -> np.ndarray:
    rng = np.random.default_rng(303)
    img = np.full((size, size, 3), np.array([34.0, 86.0, 168.0]), dtype=np.float32)
    # Molded structural KLT vertical & horizontal ribs
    for x0 in range(48, size - 48, 64):
        img[80:-80, x0 : x0 + 14, :] *= 0.72
        img[80:-80, x0 + 14 : x0 + 20, :] *= 1.14
    img[:56, :, :] *= 0.85
    img[-44:, :, :] *= 0.80
    img += rng.normal(0.0, 2.5, (size, size, 1)).astype(np.float32)
    pil = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(pil)
    # Kanban industrial barcode placard
    draw.rectangle([168, 176, 344, 296], fill=(242, 244, 247), outline=(22, 24, 28), width=4)
    draw.rectangle([168, 176, 344, 208], fill=(232, 138, 22))
    for bx in range(186, 328, 10):
        w = 4 if (bx // 10) % 2 == 0 else 2
        draw.rectangle([bx, 224, bx + w, 282], fill=(20, 22, 26))
    return np.asarray(pil, dtype=np.float32)


def ensure_industrial_textures() -> dict[str, Path]:
    """Generate procedural industrial textures once and verify shared repo textures."""
    specs = {
        "epoxy_concrete": (_TEXTURE_DIR / "epoxy_concrete.png", lambda: _make_epoxy_concrete(1024)),
        "hazard_chevron": (_TEXTURE_DIR / "hazard_chevron.png", lambda: _make_hazard_chevron(512)),
        "corrugated_wall": (
            _TEXTURE_DIR / "corrugated_wall.png",
            lambda: _make_corrugated_wall(1024, 512),
        ),
        "conveyor_rollers": (
            _TEXTURE_DIR / "conveyor_rollers.png",
            lambda: _make_conveyor_rollers(512),
        ),
        "klt_tote_blue": (_TEXTURE_DIR / "klt_tote_blue.png", lambda: _make_klt_tote(512)),
    }
    paths: dict[str, Path] = {}
    for key, (path, builder) in specs.items():
        if not path.is_file() or path.stat().st_size == 0:
            _save_png(path, builder())
        paths[key] = path

    for name in ("metal0", "metal2", "wood0"):
        tex_path = _FURNITURE_TEX_DIR / f"{name}.png"
        if tex_path.is_file():
            paths[name] = tex_path
    return paths
