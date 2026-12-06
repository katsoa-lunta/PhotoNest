"""聚类质量基线：合成人脸按已知身份分组，断言 V-measure 下限。

这是本项目的特有门禁：改动人脸模型、embedding 维度、聚类参数
任一环节，指标不得劣化。
"""

import unittest
from pathlib import Path

import _bootstrap  # noqa: F401 - 测试护栏必须最先生效
import numpy as np

from photonest.backends import LocalFaceBackend
from photonest.cluster import deterministic_cluster, v_measure
from photonest.fixtures import generate_faces
from photonest.pngio import read_png, to_gray

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "faces"
IDENTITIES = 6
PER_IDENTITY = 4
# 下限放在 0.90：本地确定性后端通常能达到 1.0，留 10% 余量
# 防噪声扰动导致的偶发拆分（宁拆不并），但绝不允许并错两人。
V_MEASURE_FLOOR = 0.90


class TestClusterQuality(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not FIXTURE_DIR.exists() or not any(FIXTURE_DIR.iterdir()):
            generate_faces(FIXTURE_DIR, IDENTITIES, PER_IDENTITY)
        cls.paths = sorted(FIXTURE_DIR.glob("face_id*.png"))

    def test_fixture_determinism(self):
        """跨 Python 版本比较解码像素，避免 zlib 压缩字节流实现差异。"""
        import tempfile

        from photonest.pngio import read_png

        with tempfile.TemporaryDirectory() as tmp:
            regenerate = generate_faces(Path(tmp), IDENTITIES, PER_IDENTITY)
            for a, b in zip(self.paths, regenerate, strict=True):
                original, _ = read_png(a)
                regenerated, _ = read_png(b)
                self.assertTrue(
                    np.array_equal(original, regenerated),
                    f"fixture 像素不可复现: {a.name}",
                )

    def test_face_detection(self):
        """每张人脸 fixture 都能被本地检测器找到（全图即人脸）。"""
        backend = LocalFaceBackend()
        for path in self.paths:
            rgb, _ = read_png(path)
            boxes = backend.detect(to_gray(rgb))
            self.assertGreaterEqual(len(boxes), 1, f"未检测到人脸: {path.name}")

    def test_cluster_v_measure(self):
        """按已知身份分组评估聚类：V-measure 不得低于下限。"""
        backend = LocalFaceBackend()
        vectors, labels_true = [], []
        for path in self.paths:
            rgb, _ = read_png(path)
            gray = to_gray(rgb)
            boxes = backend.detect(gray)
            self.assertTrue(boxes, f"检测失败: {path.name}")
            vectors.append(backend.embed(gray, boxes[0][:4]))
            identity = int(path.stem.split("_")[1].replace("id", ""))
            labels_true.append(identity)
        matrix = np.stack(vectors)
        labels_pred = deterministic_cluster(matrix)
        score = v_measure(np.array(labels_true), labels_pred)
        self.assertGreaterEqual(
            score,
            V_MEASURE_FLOOR,
            f"聚类质量劣化：V-measure={score:.3f} < {V_MEASURE_FLOOR}",
        )

    def test_no_wrong_merge(self):
        """宁拆不并：任何簇内不得混入两个身份。"""
        backend = LocalFaceBackend()
        vectors, identities = [], []
        for path in self.paths:
            rgb, _ = read_png(path)
            gray = to_gray(rgb)
            vectors.append(backend.embed(gray, backend.detect(gray)[0][:4]))
            identities.append(int(path.stem.split("_")[1].replace("id", "")))
        labels_pred = deterministic_cluster(np.stack(vectors))
        for label in set(labels_pred.tolist()):
            members = {
                identities[i] for i in range(len(identities)) if labels_pred[i] == label
            }
            self.assertEqual(len(members), 1, f"簇 {label} 混入了多个身份：{members}")


if __name__ == "__main__":
    unittest.main()
