"""EXIF 解析与 PNG 载体回归测试。"""

import shutil
import tempfile
import unittest
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np

from photonest.exif import build_exif_block, parse_exif_block, read_exif, redact
from photonest.pngio import write_png


class TestExif(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="photonest_test_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_exif_roundtrip(self):
        """构造的 EXIF 块能被解析回同样的值。"""
        block = build_exif_block("2026:01:02 03:04:05", lat=0.12, lon=-0.34)
        meta = parse_exif_block(block)
        self.assertEqual(meta["datetime"], "2026:01:02 03:04:05")
        self.assertAlmostEqual(meta["gps"]["lat"], 0.12, places=4)
        self.assertAlmostEqual(meta["gps"]["lon"], -0.34, places=4)

    def test_png_exif_carrier(self):
        """eXIf 块随 PNG 写入后，read_exif 能读出来。"""
        arr = np.zeros((32, 32, 3), dtype=np.uint8)
        block = build_exif_block("2026:05:06 07:08:09", lat=0.5, lon=0.5)
        path = self.tmp / "photo.png"
        write_png(path, arr, block)
        meta = read_exif(path)
        self.assertIsNotNone(meta)
        self.assertEqual(meta["datetime"], "2026:05:06 07:08:09")
        self.assertAlmostEqual(meta["gps"]["lat"], 0.5, places=4)

    def test_no_exif_returns_none(self):
        """没有元数据的文件返回 None，不抛异常。"""
        arr = np.zeros((32, 32, 3), dtype=np.uint8)
        path = self.tmp / "plain.png"
        write_png(path, arr)
        self.assertIsNone(read_exif(path))

    def test_redact_placeholder(self):
        """日志占位符：坐标永远以脱敏形式出现。"""
        self.assertEqual(redact(0.1234567, -0.7654321), "[GPS已脱敏]")


if __name__ == "__main__":
    unittest.main()
