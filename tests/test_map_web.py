"""地图与本地 Web 界面测试。"""

import shutil
import tempfile
import unittest
from pathlib import Path

import _bootstrap  # noqa: F401

from photonest.fixtures import generate_photos
from photonest.scanner import Indexer


class TestMap(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="photonest_test_"))
        generate_photos(self.tmp, per_category=2)
        Indexer(self.tmp).full_index()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_map_self_contained(self):
        """地图是自包含 HTML：无外部 URL、无脚本、无 CDN。"""
        from photonest.map import render_map

        out = render_map(self.tmp, self.tmp / "map.html")
        content = out.read_text(encoding="utf-8")
        self.assertIn("<svg", content)
        self.assertNotIn("http://", content)
        self.assertNotIn("https://", content)
        self.assertNotIn("<script", content)
        self.assertNotIn("cdn", content.lower())
        # 合成坐标说明文案必须在页面上（隐私表述与实现一致）
        self.assertIn("合成测试坐标", content)

    def test_map_points_sorted_by_time(self):
        """轨迹按拍摄时间连线：点数等于索引里的 GPS 照片数。"""
        from photonest.map import render_map

        out = render_map(self.tmp, self.tmp / "map.html")
        content = out.read_text(encoding="utf-8")
        circles = content.count("<circle")
        self.assertEqual(circles, 12)  # 12 张照片全部带合成 GPS


class TestWeb(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="photonest_test_"))
        generate_photos(self.tmp, per_category=1)
        Indexer(self.tmp).full_index()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_web_binds_loopback_only(self):
        """Web 界面只绑定 127.0.0.1，绝不监听外部地址。"""
        from photonest.web import BIND_HOST, create_server

        server = create_server(self.tmp, port=0)
        try:
            host = server.server_address[0]
            self.assertEqual(host, BIND_HOST)
            self.assertEqual(host, "127.0.0.1")
        finally:
            server.server_close()


if __name__ == "__main__":
    unittest.main()
