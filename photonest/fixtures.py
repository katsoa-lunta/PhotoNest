"""合成测试素材生成：人脸与照片，全部确定性、身份可复现。

红线合规：仓库里只允许合成人脸与 CC0/自生成照片。这里用 numpy
程序生成像素——人脸身份特征内嵌在模板图案里（同一身份同模板、
不同身份独立随机），噪声种子由 (身份, 序号) 决定，保证可复现。
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from . import exif as exifmod
from .pngio import write_png

FACE_SIZE = 96
PHOTO_W, PHOTO_H = 192, 144

# 合成照片类别：主色相由生成器控制，与本地 CLIP 后端视觉词典对齐。
CATEGORIES = {
    "ocean": np.array([40, 110, 190]),
    "forest": np.array([60, 140, 70]),
    "sunset": np.array([230, 140, 60]),
    "snow": np.array([230, 232, 235]),
}


def identity_template(identity: int) -> np.ndarray:
    """身份模板：8×8 随机矩阵上采样到 96×96 的平滑图案。

    同一身份种子恒定 → 模板恒定；不同身份模板独立随机，
    相关性趋近零。这就是"确定性身份特征"。
    """
    rng = np.random.RandomState(1000 + identity)
    base = rng.randint(0, 256, size=(8, 8)).astype(np.float32)
    return np.repeat(np.repeat(base, 12, axis=0), 12, axis=1)


def make_face(identity: int, variant: int, noise_sigma: float = 6.0) -> np.ndarray:
    """生成一张合成人脸：身份模板 + 小噪声 + 轻微明暗扰动。"""
    template = identity_template(identity)
    rng = np.random.RandomState(2000 + identity * 100 + variant)
    noise = rng.normal(0, noise_sigma, size=template.shape)
    offset = rng.uniform(-6, 6)  # 模拟拍摄时的曝光差异
    face = np.clip(template + noise + offset, 0, 255).astype(np.uint8)
    return np.stack([face] * 3, axis=2)  # 灰度扩展成 RGB


def generate_faces(out_dir: Path, identities: int = 6, per_identity: int = 4) -> list:
    """批量产出合成人脸 fixture，文件名含身份标签，返回路径列表。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for identity in range(identities):
        for k in range(per_identity):
            name = f"face_id{identity}_{k}.png"
            write_png(out_dir / name, make_face(identity, k))
            paths.append(out_dir / name)
    return paths


def _background(category: str, seed: int) -> np.ndarray:
    """低方差平滑渐变背景：为人脸检测留出干净的负样本统计量。"""
    base = CATEGORIES[category].astype(np.float32)
    rng = np.random.RandomState(seed)
    y_grad = np.linspace(0.9, 1.1, PHOTO_H, dtype=np.float32)[:, None, None]
    img = base[None, None, :] * y_grad
    img = img + rng.normal(0, 4, size=(PHOTO_H, PHOTO_W, 3)).astype(np.float32)
    return np.clip(np.broadcast_to(img, (PHOTO_H, PHOTO_W, 3)), 0, 255).astype(np.uint8)


def make_photo(
    category: str,
    seed: int,
    face_identity: int | None = None,
    face_variant: int = 0,
    gps: tuple[float, float] | None = None,
    dt: str | None = None,
) -> tuple:
    """合成照片。face_identity 不为 None 时在固定位置贴入人脸。"""
    img = _background(category, seed)
    if face_identity is not None:
        face = make_face(face_identity, face_variant)
        # 贴入位置固定（48,24），与检测窗口对齐，保证可复现。
        img[24 : 24 + FACE_SIZE, 48 : 48 + FACE_SIZE] = face
    exif_block = exifmod.build_exif_block(
        dt or "2026:01:01 00:00:00",
        lat=gps[0] if gps else None,
        lon=gps[1] if gps else None,
    )
    return img, exif_block


def generate_photos(out_dir: Path, per_category: int = 5) -> list:
    """批量产出合成测试照片：四类场景 + 四张含人脸照片。

    GPS 坐标是合成数据：沿赤道网格点（0.0x–0.0y 量级），
    一眼可辨为假坐标，符合"不出现真实 GPS"的红线。
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    base_dt = datetime(2026, 1, 1, 8, 0, 0)
    n = 0
    for category in sorted(CATEGORIES):
        for k in range(per_category):
            dt = (base_dt + timedelta(hours=6 * n)).strftime("%Y:%m:%d %H:%M:%S")
            gps = (0.01 * n, 0.02 * n)  # 合成网格坐标
            img, exif_block = make_photo(category, seed=3000 + n, gps=gps, dt=dt)
            name = f"{category}_{k}.png"
            write_png(out_dir / name, img, exif_block)
            paths.append(out_dir / name)
            n += 1
    # 四张"人像"照片：identity 0..3 各一张，含 GPS 与日期
    for identity in range(4):
        dt = (base_dt + timedelta(hours=6 * n)).strftime("%Y:%m:%d %H:%M:%S")
        gps = (0.01 * n, 0.02 * n)
        img, exif_block = make_photo(
            "snow",
            seed=3000 + n,
            face_identity=identity,
            face_variant=0,
            gps=gps,
            dt=dt,
        )
        name = f"portrait_{identity}.png"
        write_png(out_dir / name, img, exif_block)
        paths.append(out_dir / name)
        n += 1
    return paths
