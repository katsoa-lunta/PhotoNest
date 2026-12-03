"""EXIF（TIFF 结构）纯 Python 解析与构造。

抽象目标：扫描器只依赖 ``read_exif(path)``，不必关心元数据藏在
PNG 的 eXIf 块还是 JPEG 的 APP1 段里。

隐私红线：GPS 坐标是敏感信息，**绝不进入日志**。这里提供
``redact()`` 与 ``coarse()``，日志里只允许出现脱敏占位符。
"""

from __future__ import annotations

import struct
from pathlib import Path

_TYPE_SIZES = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8}

# TIFF 标签
TAG_MAKE = 0x010F
TAG_DATETIME = 0x0132
TAG_EXIF_IFD = 0x8769
TAG_GPS_IFD = 0x8825
TAG_DATETIME_ORIGINAL = 0x9003
TAG_GPS_VERSION = 0x0000
TAG_GPS_LAT_REF = 0x0001
TAG_GPS_LAT = 0x0002
TAG_GPS_LON_REF = 0x0003
TAG_GPS_LON = 0x0004

REDACTED = "[GPS已脱敏]"


def redact(lat: float | None, lon: float | None) -> str:
    """日志里一律用这个：坐标绝不落盘进日志。"""
    return REDACTED


def _pack(fmt: str, *vals: int) -> bytes:
    return struct.pack("<" + fmt, *vals)


def _ascii_entry(tag: int, text: str, data: bytearray, base: int) -> bytes:
    raw = text.encode("ascii") + b"\x00"
    if len(raw) <= 4:
        return _pack("HHI", tag, 2, len(raw)) + raw.ljust(4, b"\x00")
    off = base + len(data)
    data.extend(raw)
    return _pack("HHI", tag, 2, len(raw)) + _pack("I", off)


def _deg_to_dms(value: float) -> tuple[int, int, int]:
    """十进制度数转 度/分/秒（分母 100，保留两位小数足够 fixture 用）。"""
    deg = int(abs(value))
    rem = (abs(value) - deg) * 60
    minutes = int(rem)
    seconds = round((rem - minutes) * 60, 2)
    return deg, minutes, int(seconds * 100)  # 秒乘以 100 作为分子


def build_exif_block(
    datetime_original: str,
    lat: float | None = None,
    lon: float | None = None,
    make: str = "PhotoNestFixture",
) -> bytes:
    """构造 TIFF（小端）格式的 EXIF 块，可直接放入 PNG eXIf 块。

    datetime_original 形如 "2026:01:02 03:04:05"。
    """
    # 布局：header(8) + IFD0 → EXIF IFD → GPS IFD → 数据区。
    # IFD0 固定含 Make、DateTime、EXIF 指针三项；有 GPS 时再追加 GPS 指针。
    has_gps = lat is not None and lon is not None
    ifd0_count = 3 + (1 if has_gps else 0)
    ifd0_off = 8
    ifd0_size = 2 + ifd0_count * 12 + 4
    exif_ifd_off = ifd0_off + ifd0_size
    exif_ifd_size = 2 + 1 * 12 + 4
    gps_ifd_off = exif_ifd_off + exif_ifd_size
    gps_ifd_count = 5 if has_gps else 0
    gps_ifd_size = 2 + gps_ifd_count * 12 + 4
    data_base = gps_ifd_off + gps_ifd_size

    data = bytearray()
    entries0 = [
        _ascii_entry(TAG_MAKE, make, data, data_base),
        _ascii_entry(TAG_DATETIME, datetime_original, data, data_base),
        _pack("HHI", TAG_EXIF_IFD, 4, 1) + _pack("I", exif_ifd_off),
    ]
    if has_gps:
        entries0.append(_pack("HHI", TAG_GPS_IFD, 4, 1) + _pack("I", gps_ifd_off))

    buf = bytearray()
    buf += b"II" + _pack("H", 42) + _pack("I", ifd0_off)
    buf += _pack("H", len(entries0)) + b"".join(entries0) + _pack("I", 0)
    # EXIF IFD
    e = _ascii_entry(TAG_DATETIME_ORIGINAL, datetime_original, data, data_base)
    buf += _pack("H", 1) + e + _pack("I", 0)
    # GPS IFD
    gps_entries = []
    if lat is not None and lon is not None:
        gps_entries.append(_pack("HHI", TAG_GPS_VERSION, 1, 4) + bytes([2, 3, 0, 0]))
        gps_entries.append(
            _ascii_entry(TAG_GPS_LAT_REF, "N" if lat >= 0 else "S", data, data_base)
        )
        lat_off = data_base + len(data)
        d, m, s = _deg_to_dms(lat)
        data.extend(_pack("II", d, 1) + _pack("II", m, 1) + _pack("II", s, 100))
        gps_entries.append(_pack("HHI", TAG_GPS_LAT, 5, 3) + _pack("I", lat_off))
        gps_entries.append(
            _ascii_entry(TAG_GPS_LON_REF, "E" if lon >= 0 else "W", data, data_base)
        )
        lon_off = data_base + len(data)
        d, m, s = _deg_to_dms(lon)
        data.extend(_pack("II", d, 1) + _pack("II", m, 1) + _pack("II", s, 100))
        gps_entries.append(_pack("HHI", TAG_GPS_LON, 5, 3) + _pack("I", lon_off))
        gps_entries = sorted(gps_entries, key=lambda b: struct.unpack("<H", b[:2])[0])
    buf += _pack("H", len(gps_entries)) + b"".join(gps_entries) + _pack("I", 0)
    buf += data
    return bytes(buf)


class _TiffReader:
    """极简 TIFF/EXIF 读取器：只支持解析所需的 5 种类型。"""

    def __init__(self, data: bytes):
        if data[:2] == b"II":
            self.endian = "<"
        elif data[:2] == b"MM":
            self.endian = ">"
        else:
            raise ValueError("不是合法 TIFF 头")
        (magic,) = struct.unpack(self.endian + "H", data[2:4])
        if magic != 42:
            raise ValueError("TIFF magic 不符")
        (self.ifd0_off,) = struct.unpack(self.endian + "I", data[4:8])
        self.data = data

    def read_ifd(self, off: int) -> dict:
        (count,) = struct.unpack(self.endian + "H", self.data[off : off + 2])
        out = {}
        for i in range(count):
            base = off + 2 + i * 12
            tag, typ, cnt, valoff = struct.unpack(
                self.endian + "HHII", self.data[base : base + 12]
            )
            size = cnt * _TYPE_SIZES.get(typ, 1)
            if size <= 4:
                raw = self.data[base + 8 : base + 12]
                value = self._decode_inline(typ, cnt, raw)
            else:
                raw = self.data[valoff : valoff + size]
                value = self._decode_inline(typ, cnt, raw)
            out[tag] = value
        return out

    def _decode_inline(self, typ: int, count: int, raw: bytes):
        if typ == 1:
            return list(raw[:count])
        if typ == 2:
            return raw[:count].rstrip(b"\x00").decode("ascii", "replace")
        if typ == 5:
            vals = []
            for j in range(count):
                num, den = struct.unpack(self.endian + "II", raw[j * 8 : j * 8 + 8])
                vals.append(num / den if den else 0.0)
            return vals
        fmt = {3: "H", 4: "I"}[typ]
        vals = struct.unpack(self.endian + fmt * count, raw[: count * _TYPE_SIZES[typ]])
        return vals[0] if count == 1 else list(vals)


def parse_exif_block(data: bytes) -> dict:
    """解析 TIFF 格式 EXIF 块，返回 {datetime, gps: {lat, lon} 或 None}。"""
    reader = _TiffReader(data)
    ifd0 = reader.read_ifd(reader.ifd0_off)
    result: dict = {"datetime": None, "gps": None}
    result["datetime"] = ifd0.get(TAG_DATETIME)
    if TAG_EXIF_IFD in ifd0:
        exif_ifd = reader.read_ifd(ifd0[TAG_EXIF_IFD])
        result["datetime"] = exif_ifd.get(TAG_DATETIME_ORIGINAL, result["datetime"])
    if TAG_GPS_IFD in ifd0:
        gps = reader.read_ifd(ifd0[TAG_GPS_IFD])
        lat = _dms_to_deg(gps.get(TAG_GPS_LAT), gps.get(TAG_GPS_LAT_REF, "N"))
        lon = _dms_to_deg(gps.get(TAG_GPS_LON), gps.get(TAG_GPS_LON_REF, "E"))
        if lat is not None and lon is not None:
            result["gps"] = {"lat": lat, "lon": lon}
    return result


def _dms_to_deg(dms, ref) -> float | None:
    if not dms or len(dms) != 3:
        return None
    deg = dms[0] + dms[1] / 60.0 + dms[2] / 3600.0
    return -deg if ref in ("S", "W") else deg


def read_exif(path: str | Path) -> dict | None:
    """EXIF 解析抽象的统一入口：按文件类型抽取后解析。

    返回 None 表示没有可用元数据（解析失败也返回 None，不让坏文件
    中断整库扫描）。
    """
    p = Path(path)
    try:
        data = p.read_bytes()
        suffix = p.suffix.lower()
        if suffix == ".png":
            pos = 8
            while pos < len(data):
                (length,) = struct.unpack(">I", data[pos : pos + 4])
                tag = data[pos + 4 : pos + 8]
                if tag == b"eXIf":
                    return parse_exif_block(data[pos + 8 : pos + 8 + length])
                pos += 12 + length
            return None
        if suffix in (".jpg", ".jpeg"):
            if data[:2] != b"\xff\xd8":
                return None
            pos = 2
            while pos + 4 < len(data):
                if data[pos] != 0xFF:
                    break
                marker = data[pos + 1]
                (length,) = struct.unpack(">H", data[pos + 2 : pos + 4])
                if marker == 0xE1 and data[pos + 4 : pos + 10] == b"Exif\x00\x00":
                    return parse_exif_block(data[pos + 10 : pos + 4 + length])
                pos += 2 + length
            return None
        return None
    except Exception:
        return None
