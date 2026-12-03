"""基准脚本：冷启动索引 / 语义搜索 P95 / 增量扫描。

性能底线（CI 基准机 4 核 CPU）：
- 1 万张 CC0 测试照片冷启动全量索引 < 40 分钟
- 语义搜索 P95 < 500ms
- 增量扫描（新增 100 张）< 30 秒

手动跑：python3 tools/benchmark.py [--photos 10000] [--quick]
--quick 用小规模（500 张）快速自检，避免日常开发等待。
"""

from __future__ import annotations

import argparse
import statistics
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from photonest.fixtures import make_photo
from photonest.pngio import write_png
from photonest.scanner import Indexer
from photonest.search import search

_QUERIES = ["ocean", "forest", "sunset", "snow", "blue", "green", "bright", "white"]


def _gen_library(root: Path, count: int, start: int = 0) -> None:
    """在 root 下生成 count 张合成照片（四类循环）。"""
    cats = ["ocean", "forest", "sunset", "snow"]
    for i in range(count):
        n = start + i
        cat = cats[n % len(cats)]
        img, exif_block = make_photo(
            cat,
            seed=3000 + n,
            gps=(0.01 * (n % 50), 0.02 * (n % 50)),
            dt=f"2026:02:{(n % 28) + 1:02d} 10:00:00",
        )
        write_png(root / f"bench_{cat}_{n:06d}.png", img, exif_block)


def main() -> int:
    parser = argparse.ArgumentParser(description="PhotoNest 性能基准")
    parser.add_argument("--photos", type=int, default=10000)
    parser.add_argument("--quick", action="store_true", help="小规模快速自检")
    parser.add_argument("--queries", type=int, default=200, help="P95 搜索次数")
    args = parser.parse_args()
    n_photos = 500 if args.quick else args.photos

    with tempfile.TemporaryDirectory(prefix="photonest_bench_") as tmp:
        library = Path(tmp)
        t0 = time.perf_counter()
        _gen_library(library, n_photos)
        print(f"生成 {n_photos} 张合成照片：{time.perf_counter() - t0:.1f}s")

        indexer = Indexer(library, batch_size=32)
        t0 = time.perf_counter()
        stats = indexer.full_index()
        cold = time.perf_counter() - t0
        print(
            f"冷启动全量索引：{cold:.1f}s（{stats['photos']} 张照片，"
            f"{stats['faces']} 张人脸）"
        )

        latencies = []
        for i in range(args.queries):
            q = _QUERIES[i % len(_QUERIES)]
            t0 = time.perf_counter()
            search(library, q, k=10)
            latencies.append((time.perf_counter() - t0) * 1000)
        p95 = statistics.quantiles(latencies, n=20)[18]
        print(f"语义搜索 P95：{p95:.1f}ms（{args.queries} 次采样）")

        t0 = time.perf_counter()
        _gen_library(library, 100, start=n_photos)
        gen_added = time.perf_counter() - t0
        indexer = Indexer(library, batch_size=32)
        t0 = time.perf_counter()
        stats = indexer.incremental()
        inc = time.perf_counter() - t0
        print(
            f"增量扫描（新增 100 张）：{inc:.1f}s（生成耗时 {gen_added:.1f}s 不计入）"
        )

        print()
        print("底线对照：冷启动 < 40min / 搜索 P95 < 500ms / 增量 < 30s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
