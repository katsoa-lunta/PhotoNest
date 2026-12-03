"""隐私护栏测试：禁网/禁模型下载、GPS 不进日志、缩略图位置、回收站策略。

每条护栏都对应一条红线；还原修复后这些用例必须变红。
"""

import logging
import shutil
import socket
import tempfile
import unittest
from pathlib import Path

import _bootstrap  # noqa: F401

from photonest.backends import InsightFaceBackend, OnnxClipBackend
from photonest.errors import ModelUnavailableError, NetworkDisabledError
from photonest.fixtures import generate_photos
from photonest.index import INDEX_DIR_NAME, remove_photo_files
from photonest.scanner import Indexer
from photonest.trash import move_to_trash


class TestPrivacyGuards(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="photonest_test_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_network_blocked(self):
        """socket 护栏生效：任何出网连接都必须被拒绝。"""
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            with self.assertRaises(NetworkDisabledError):
                sock.connect(("example.com", 80))
            with self.assertRaises(NetworkDisabledError):
                sock.connect(("8.8.8.8", 53))
        finally:
            sock.close()

    def test_nonlocal_bind_blocked(self):
        """只允许绑定回环地址；绑定外部地址必须被拒绝。"""
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            with self.assertRaises(NetworkDisabledError):
                sock.bind(("0.0.0.0", 0))
        finally:
            sock.close()

    def test_models_blocked(self):
        """模型加载护栏生效：真实后端默认拒绝加载。"""
        with self.assertRaises(ModelUnavailableError):
            InsightFaceBackend().load()
        with self.assertRaises(ModelUnavailableError):
            OnnxClipBackend().load()

    def test_gps_never_in_logs(self):
        """GPS 坐标绝不进日志：索引全量日志里不得出现坐标原文。"""
        generate_photos(self.tmp, per_category=2)
        # 合成坐标形如 0.010000 等，直接在生成器里查得到。
        records = []
        handler = logging.Handler()
        handler.emit = lambda record: records.append(record.getMessage())
        logger = logging.getLogger("photonest")
        logger.addHandler(handler)
        logger.setLevel(logging.DEBUG)
        try:
            Indexer(self.tmp).full_index()
        finally:
            logger.removeHandler(handler)
        joined = "\n".join(records)
        # 坐标精确值与常见高精度小数模式都不得出现。
        self.assertNotIn("0.010000", joined)
        self.assertNotIn("0.020000", joined)
        import re

        self.assertIsNone(
            re.search(r"\b\d{1,3}\.\d{4,}\b", joined),
            f"日志里出现疑似坐标: {joined!r}",
        )

    def test_thumb_cache_location(self):
        """缩略图缓存位置受控：必须落在 .photonest/thumbs/ 内。"""
        generate_photos(self.tmp, per_category=2)
        Indexer(self.tmp).full_index()
        index_dir = self.tmp / INDEX_DIR_NAME
        thumbs = list((index_dir / "thumbs").glob("*.png"))
        self.assertTrue(thumbs, "没有生成缩略图")
        thumbs_root = (index_dir / "thumbs").resolve()
        library_root = self.tmp.resolve()
        for tp in thumbs:
            resolved = tp.resolve()
            # 位置红线：必须在库的索引目录内，不得游离到库外任何地方
            # （系统临时目录、用户主目录等）。
            self.assertIn(thumbs_root, resolved.parents)
            self.assertIn(library_root, resolved.parents)

    def test_trash_policy(self):
        """回收站策略：删除移入 .photonest/trash/，绝不直接删文件。"""
        photos = generate_photos(self.tmp, per_category=1)
        Indexer(self.tmp).full_index()
        target = photos[0]
        rel = target.relative_to(self.tmp).as_posix()
        dest = move_to_trash(self.tmp, rel)
        remove_photo_files(self.tmp, rel)
        self.assertFalse(target.exists(), "原位置文件仍在，不是移动")
        self.assertTrue(dest.exists(), "回收站里没有找到文件")
        self.assertIn(".photonest/trash", dest.relative_to(self.tmp).as_posix())


if __name__ == "__main__":
    unittest.main()
