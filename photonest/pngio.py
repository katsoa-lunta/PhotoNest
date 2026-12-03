"""纯标准库 PNG 读写（8 位 RGB / 灰度，无交错）。

为什么不用 Pillow：测试必须在离线、最小依赖环境里跑通，
合成 fixture 与缩略图都通过这里读写，不引入重型图像依赖。
"""

from __future__ import annotations

import binascii
import struct
import zlib
from pathlib import Path

import numpy as np

_PNG_SIG = b"\x89PNG\r\n\x1a\n"

_COLOR_GRAY = 0
_COLOR_RGB = 2


def _chunk(tag: bytes, payload: bytes) -> bytes:
    return (
        struct.pack(">I", len(payload))
        + tag
        + payload
        + struct.pack(">I", binascii.crc32(tag + payload) & 0xFFFFFFFF)
    )


def encode_png(array: np.ndarray, exif_block: bytes | None = None) -> bytes:
    """把 uint8 数组编码为 PNG 字节流。形状为 (h, w, 3) 或 (h, w)。"""
    if array.dtype != np.uint8:
        raise ValueError("仅支持 uint8 数组")
    if array.ndim == 2:
        h, w = array.shape
        color_type = _COLOR_GRAY
        rows = [b"\x00" + array[y].tobytes() for y in range(h)]
    elif array.ndim == 3 and array.shape[2] == 3:
        h, w = array.shape[:2]
        color_type = _COLOR_RGB
        rows = [b"\x00" + array[y].tobytes() for y in range(h)]
    else:
        raise ValueError(f"不支持的数组形状: {array.shape}")
    ihdr = struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0)
    parts = [_PNG_SIG, _chunk(b"IHDR", ihdr)]
    if exif_block is not None:
        # eXIf 是 PNG 注册的 EXIF 块名，内容为不含 "Exif\0\0" 头的 TIFF 数据。
        parts.append(_chunk(b"eXIf", exif_block))
    parts.append(_chunk(b"IDAT", zlib.compress(b"".join(rows))))
    parts.append(_chunk(b"IEND", b""))
    return b"".join(parts)


def write_png(
    path: str | Path, array: np.ndarray, exif_block: bytes | None = None
) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(encode_png(array, exif_block))


def _unfilter(raw: bytes, width: int, height: int, bpp: int) -> bytes:
    """还原 PNG 扫描行滤波。完整实现 5 种滤波类型，保证能读常见 PNG。"""
    stride = width * bpp
    out = bytearray(height * stride)
    prev = bytearray(stride)
    pos = 0
    for y in range(height):
        filt = raw[pos]
        pos += 1
        line = bytearray(raw[pos : pos + stride])
        pos += stride
        if filt == 0:
            pass
        elif filt == 1:
            for i in range(bpp, stride):
                line[i] = (line[i] + line[i - bpp]) & 0xFF
        elif filt == 2:
            for i in range(stride):
                line[i] = (line[i] + prev[i]) & 0xFF
        elif filt == 3:
            for i in range(stride):
                a = line[i - bpp] if i >= bpp else 0
                line[i] = (line[i] + ((a + prev[i]) >> 1)) & 0xFF
        elif filt == 4:
            for i in range(stride):
                a = line[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                line[i] = (line[i] + pr) & 0xFF
        else:
            raise ValueError(f"未知 PNG 滤波类型: {filt}")
        out[y * stride : (y + 1) * stride] = line
        prev = line
    return bytes(out)


def decode_png(data: bytes) -> tuple[np.ndarray, bytes | None]:
    """解码 PNG，返回 (uint8 数组, eXIf 块或 None)。

    返回数组统一为 (h, w, 3) RGB 形状，灰度图会扩展成 RGB。
    """
    if not data.startswith(_PNG_SIG):
        raise ValueError("不是 PNG 文件")
    pos = len(_PNG_SIG)
    width = height = color_type = None
    idat = bytearray()
    exif_block = None
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos : pos + 4])
        tag = data[pos + 4 : pos + 8]
        payload = data[pos + 8 : pos + 8 + length]
        if tag == b"IHDR":
            width, height, depth, color_type, _, _, interlace = struct.unpack(
                ">IIBBBBB", payload
            )
            if depth != 8 or interlace != 0:
                raise ValueError("仅支持 8 位、无交错的 PNG")
        elif tag == b"IDAT":
            idat += payload
        elif tag == b"eXIf":
            exif_block = payload
        elif tag == b"IEND":
            break
        pos += 12 + length
    if width is None:
        raise ValueError("缺少 IHDR 块")
    bpp = 3 if color_type == _COLOR_RGB else 1
    raw = zlib.decompress(bytes(idat))
    pixels = _unfilter(raw, width, height, bpp)
    arr = np.frombuffer(pixels, dtype=np.uint8).reshape(height, width, bpp)
    if bpp == 1:
        arr = np.repeat(arr, 3, axis=2)
    return arr, exif_block


def read_png(path: str | Path) -> tuple[np.ndarray, bytes | None]:
    return decode_png(Path(path).read_bytes())


def to_gray(rgb: np.ndarray) -> np.ndarray:
    """RGB 转灰度（float32）。用整数近似权重，纯确定性。"""
    r = rgb[..., 0].astype(np.float32)
    g = rgb[..., 1].astype(np.float32)
    b = rgb[..., 2].astype(np.float32)
    return 0.299 * r + 0.587 * g + 0.114 * b
