"""缩略图缓存：位置受控，永远只写在索引目录内。

红线：缩略图是人脸数据的同等级别（可被人脸识别复用），
必须落在 ``<库>/.photonest/thumbs/``，不得使用系统临时目录。
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from .pngio import write_png

THUMB_DIR_NAME = "thumbs"
THUMB_SIZE = 64


def thumb_path(index_dir: Path, relpath: str) -> Path:
    """缩略图路径由照片相对路径哈希决定，确定性、防碰撞。"""
    digest = hashlib.sha1(relpath.encode()).hexdigest()[:16]
    return index_dir / THUMB_DIR_NAME / f"{digest}.png"


def make_thumb(rgb: np.ndarray, size: int = THUMB_SIZE) -> np.ndarray:
    """最近邻网格缩略图：纯 numpy，确定性，不依赖图像库。"""
    h, w = rgb.shape[:2]
    idx_y = np.linspace(0, h - 1, size).astype(int)
    idx_x = np.linspace(0, w - 1, size).astype(int)
    return rgb[np.ix_(idx_y, idx_x, np.arange(3))].astype(np.uint8)


def write_thumb(index_dir: Path, relpath: str, rgb: np.ndarray) -> Path:
    path = thumb_path(index_dir, relpath)
    write_png(path, make_thumb(rgb))
    return path


def assert_thumb_location(index_dir: Path, path: Path) -> None:
    """护栏断言：缩略图必须位于索引目录的 thumbs 子目录内。"""
    thumbs_root = (index_dir / THUMB_DIR_NAME).resolve()
    resolved = path.resolve()
    if thumbs_root not in resolved.parents:
        raise ValueError(f"缩略图缓存位置越界: {resolved}")
