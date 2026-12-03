"""批量产出合成测试照片（CC0 自生成，登记于 LICENSES.md）。

用法：python3 tools/make_fixture_photos.py [--out tests/fixtures/photos] \
          [--per-category 5]

照片为程序生成的场景色块 + 合成 GPS 坐标，不含任何真实照片/位置数据。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from photonest.fixtures import generate_photos


def main() -> int:
    parser = argparse.ArgumentParser(description="生成合成测试照片")
    parser.add_argument("--out", default="tests/fixtures/photos")
    parser.add_argument("--per-category", type=int, default=5)
    args = parser.parse_args()
    paths = generate_photos(Path(args.out), args.per_category)
    print(f"已生成 {len(paths)} 张合成测试照片 → {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
