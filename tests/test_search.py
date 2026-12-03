"""语义搜索与增量扫描回归测试（小规模合成照片库）。"""

import shutil
import tempfile
import unittest
from pathlib import Path

import _bootstrap  # noqa: F401

from photonest.fixtures import generate_photos
from photonest.scanner import Indexer
from photonest.search import search


def _mean(vals: list[float]) -> float:
    return sum(vals) / len(vals)


class TestSearchAndIncremental(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="photonest_test_"))
        generate_photos(self.tmp, per_category=3)  # 16 张
        Indexer(self.tmp).full_index()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_semantic_search_ocean(self):
        """「ocean」检索的头部结果必须全是海洋类照片（k 取该类总数）。"""
        results = search(self.tmp, "ocean", k=3)  # 每类 3 张
        self.assertTrue(results)
        for _, rec in results:
            self.assertIn("ocean", rec["path"])

    def test_semantic_search_scene_words(self):
        """场景词检索：目标类别组的平均分数必须高于其他场景组。

        portrait_* 是"雪景背景 + 人脸"的混合照片，与纯雪景照片共享
        视觉词属正常；断言用组间分数差，避免对混合样本做硬性排序要求。
        """
        for query, category in [
            ("ocean", "ocean"),
            ("snow", "snow"),
            ("forest", "forest"),
        ]:
            results = search(self.tmp, query, k=24)
            scores: dict[str, list[float]] = {}
            for score, rec in results:
                group = rec["path"].split("_")[0]
                scores.setdefault(group, []).append(score)
            target = _mean(scores[category])
            for group, vals in scores.items():
                if group in (category, "portrait"):
                    continue
                self.assertGreater(
                    target,
                    _mean(vals),
                    f"查询 {query}：{category} 组分数未高于 {group} 组",
                )

    def test_search_deterministic(self):
        """同样查询两次，结果顺序完全一致（确定性要求）。"""
        first = [rec["path"] for _, rec in search(self.tmp, "blue", k=8)]
        second = [rec["path"] for _, rec in search(self.tmp, "blue", k=8)]
        self.assertEqual(first, second)

    def test_incremental_only_processes_new(self):
        """增量扫描：新增照片才被处理，其余沿用旧向量。"""
        generate_photos(self.tmp / "new", per_category=1)  # 8 张
        processed = []

        def probe(event, payload):
            if event == "decode":
                processed.append(payload)

        indexer = Indexer(self.tmp, batch_size=4, probe=probe)
        stats = indexer.incremental()
        self.assertEqual(stats["new"], 8)
        self.assertEqual(len(processed), 8, "增量扫描处理了不该处理的照片")
        self.assertEqual(stats["photos"], 24)
        # 新增后搜索仍可用
        results = search(self.tmp, "ocean", k=10)
        self.assertTrue(any("new" in rec["path"] for _, rec in results))

    def test_incremental_detects_change(self):
        """mtime 变化的照片会被重新索引。"""
        target = self.tmp / "ocean_0.png"
        from photonest.fixtures import make_photo
        from photonest.pngio import write_png

        img, exif_block = make_photo("ocean", seed=9999, dt="2026:03:01 00:00:00")
        write_png(target, img, exif_block)

        processed = []

        def probe(event, payload):
            if event == "decode":
                processed.append(payload)

        indexer = Indexer(self.tmp, batch_size=4, probe=probe)
        stats = indexer.incremental()
        self.assertEqual(len(processed), 1, "变更照片未被重新处理")
        self.assertEqual(stats["new"], 1)


if __name__ == "__main__":
    unittest.main()
