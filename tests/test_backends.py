"""后端选择、CLI 参数与真实后端接口的离线回归测试。"""

import os
import unittest
from unittest.mock import patch

import _bootstrap  # noqa: F401
import numpy as np

from photonest.backends import (
    InsightFaceBackend,
    LocalClipBackend,
    LocalFaceBackend,
    OnnxClipBackend,
    _clip_pixels,
    make_clip_backend,
    make_face_backend,
)
from photonest.cli import build_parser, main


class _FakeFace:
    def __init__(self, bbox, score):
        self.bbox = np.asarray(bbox, dtype=np.float32)
        self.det_score = score
        self.normed_embedding = np.ones(512, dtype=np.float32) / np.sqrt(512)


class _FakeFaceApp:
    def get(self, image):
        # 乱序输入用于验证后端输出仍按置信度确定性排序。
        return [
            _FakeFace((5, 5, 25, 25), 0.8),
            _FakeFace((-4, -3, 30, 31), 0.9),
        ]


class TestBackendSelection(unittest.TestCase):
    def test_factories_default_to_local_and_support_real_names(self):
        self.assertIsInstance(make_face_backend("local"), LocalFaceBackend)
        self.assertIsInstance(make_clip_backend("local"), LocalClipBackend)
        self.assertIsInstance(make_face_backend("insightface"), InsightFaceBackend)
        self.assertIsInstance(make_clip_backend("clip"), OnnxClipBackend)
        with self.assertRaises(ValueError):
            make_face_backend("unknown")
        with self.assertRaises(ValueError):
            make_clip_backend("unknown")

    def test_cli_defaults_remain_offline(self):
        args = build_parser().parse_args(["index", "library"])
        self.assertEqual(args.backend, "local")
        self.assertEqual(args.clip_backend, "local")

    def test_cli_index_passes_selected_backends_without_loading(self):
        with patch("photonest.cli.Indexer") as indexer_class:
            indexer_class.return_value.full_index.return_value = {
                "photos": 0,
                "faces": 0,
            }
            rc = main(
                [
                    "index",
                    "library",
                    "--backend",
                    "insightface",
                    "--clip-backend",
                    "clip",
                ]
            )
        self.assertEqual(rc, 0)
        kwargs = indexer_class.call_args.kwargs
        self.assertIsInstance(kwargs["face_backend"], InsightFaceBackend)
        self.assertIsInstance(kwargs["clip_backend"], OnnxClipBackend)
        self.assertIsNone(kwargs["face_backend"]._app)
        self.assertIsNone(kwargs["clip_backend"]._vision_session)

    def test_cli_search_uses_same_backend_fingerprint(self):
        with patch("photonest.cli.search", return_value=[]) as search_mock:
            rc = main(
                [
                    "search",
                    "library",
                    "ocean",
                    "--backend",
                    "insightface",
                    "--clip-backend",
                    "clip",
                ]
            )
        self.assertEqual(rc, 0)
        kwargs = search_mock.call_args.kwargs
        self.assertIsInstance(kwargs["face_backend"], InsightFaceBackend)
        self.assertIsInstance(kwargs["clip_backend"], OnnxClipBackend)


class TestRealBackendInterfacesOffline(unittest.TestCase):
    def test_insightface_aligned_interface_with_fake_runtime(self):
        backend = InsightFaceBackend()
        backend._app = _FakeFaceApp()
        image = np.zeros((40, 50, 3), dtype=np.uint8)
        with patch.dict(os.environ, {"PHOTONEST_TESTS_ALLOW_MODELS": "1"}):
            detections = backend.detect_and_embed(image)
        self.assertEqual(len(detections), 2)
        # 高分框在前，且负数坐标被裁到图内。
        self.assertEqual(detections[0][0][:4], (0, 0, 30, 31))
        self.assertEqual(detections[1][0][:4], (5, 5, 20, 20))
        for box, vector in detections:
            self.assertEqual(len(box), 5)
            self.assertEqual(vector.shape, (512,))
            self.assertAlmostEqual(float(np.linalg.norm(vector)), 1.0, places=6)

    def test_clip_preprocessing_shape_and_type(self):
        image = np.zeros((12, 20, 3), dtype=np.uint8)
        image[..., 0] = 255
        pixels = _clip_pixels(image)
        self.assertEqual(pixels.shape, (1, 3, 224, 224))
        self.assertEqual(pixels.dtype, np.float32)
        self.assertTrue(np.isfinite(pixels).all())


if __name__ == "__main__":
    unittest.main()
