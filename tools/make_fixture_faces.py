"""批量产出合成人脸 fixture（身份可复现）。

用法：python3 tools/make_fixture_faces.py [--out tests/fixtures/faces] \
          [--identities 6] [--per-identity 4]

人脸是程序生成的模板图案，不含任何真实人脸数据，符合仓库红线。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from photonest.fixtures import generate_faces


def main() -> int:
    parser = argparse.ArgumentParser(description="生成合成人脸测试素材")
    parser.add_argument("--out", default="tests/fixtures/faces")
    parser.add_argument("--identities", type=int, default=6)
    parser.add_argument("--per-identity", type=int, default=4)
    args = parser.parse_args()
    paths = generate_faces(Path(args.out), args.identities, args.per_identity)
    print(f"已生成 {len(paths)} 张合成人脸 → {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
