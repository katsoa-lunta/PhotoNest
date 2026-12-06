"""真实模型集成测试：默认跳过，显式放行后才下载与推理。

运行方式（推荐 Python 3.12）：
    export PHOTONEST_TESTS_ALLOW_MODELS=1
    python -m unittest discover -s tests -p test_real_models.py -v

仓库中的合成人脸不是照片级人脸，因此只验证真实 InsightFace 能加载、
推理不崩溃，不把"必须检出脸"作为断言。真实人像验证必须在仓库外进行。
"""

import os
import unittest

import _bootstrap  # noqa: F401
import numpy as np

from photonest.backends import InsightFaceBackend, OnnxClipBackend
from photonest.fixtures import make_face

MODELS_ALLOWED = os.environ.get("PHOTONEST_TESTS_ALLOW_MODELS") == "1"


@unittest.skipUnless(MODELS_ALLOWED, "真实模型测试需 PHOTONEST_TESTS_ALLOW_MODELS=1")
class TestRealModels(unittest.TestCase):
    def test_insightface_load_and_synthetic_inference(self):
        backend = InsightFaceBackend().load()
        image = make_face(0, 0)
        detections = backend.detect_and_embed(image)
        self.assertIsInstance(detections, list)
        for box, vector in detections:
            self.assertEqual(len(box), 5)
            self.assertEqual(vector.shape, (backend.dim,))
            self.assertAlmostEqual(float(np.linalg.norm(vector)), 1.0, places=5)

    def test_clip_vectors_and_english_color_ranking(self):
        backend = OnnxClipBackend().load()
        red = np.zeros((64, 64, 3), dtype=np.uint8)
        red[..., 0] = 255
        blue = np.zeros((64, 64, 3), dtype=np.uint8)
        blue[..., 2] = 255
        red_vec = backend.embed_image(red)
        blue_vec = backend.embed_image(blue)
        query = backend.embed_text("a photo of a red square")
        self.assertEqual(red_vec.shape, (backend.dim,))
        self.assertEqual(blue_vec.shape, (backend.dim,))
        self.assertEqual(query.shape, (backend.dim,))
        self.assertGreater(float(red_vec @ query), float(blue_vec @ query))


if __name__ == "__main__":
    unittest.main()
