"""流式处理测试：常驻内存的图片特征不得超过一个批次。

用探针记录解码峰值，批次大小收紧到 4 来放大暴露面。
"""

import shutil
import tempfile
import unittest
from pathlib import Path

import _bootstrap  # noqa: F401

from photonest.fixtures import generate_photos
from photonest.scanner import Indexer

BATCH_SIZE = 4


class TestStreaming(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="photonest_test_"))
        generate_photos(self.tmp, per_category=3)  # 16 张
        self.peak_live = 0
        self.batch_ends = 0

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _probe(self, event: str, payload: int):
        if event == "decode":
            self.peak_live = max(self.peak_live, payload)
        elif event == "batch_end":
            self.batch_ends += 1

    def test_memory_peak_within_one_batch(self):
        """解码存活数峰值不得超过批次大小。"""
        indexer = Indexer(self.tmp, batch_size=BATCH_SIZE, probe=self._probe)
        stats = indexer.full_index()
        self.assertLessEqual(
            self.peak_live,
            BATCH_SIZE,
            f"常驻解码峰值 {self.peak_live} 超过批次大小 {BATCH_SIZE}",
        )
        self.assertEqual(stats["photos"], 16)
        # 16 张 / 批 4 → 恰好 4 个批次，验证流式分批确实发生。
        self.assertEqual(self.batch_ends, 4)

    def test_live_count_returns_to_zero(self):
        """批次结束后所有解码引用必须释放，计数归零。"""
        indexer = Indexer(self.tmp, batch_size=2, probe=self._probe)
        indexer.full_index()
        self.assertEqual(indexer._live, 0)


if __name__ == "__main__":
    unittest.main()
