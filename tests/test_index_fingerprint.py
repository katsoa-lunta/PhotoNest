"""索引指纹隔离与旧索引处置测试。

指纹（人脸模型 + CLIP 模型 + 向量维度）变化时必须 bump 版本并处置
旧索引，绝不静默兼容。这些用例就是这条红线的护栏。
"""

import json
import shutil
import tempfile
import unittest
from pathlib import Path

import _bootstrap  # noqa: F401

from photonest import INDEX_FORMAT_VERSION
from photonest.backends import (
    InsightFaceBackend,
    LocalClipBackend,
    LocalFaceBackend,
    OnnxClipBackend,
)
from photonest.errors import IndexFingerprintError, IndexFormatError
from photonest.fixtures import generate_photos
from photonest.index import IndexStore, compute_fingerprint
from photonest.scanner import Indexer


class _AlteredClipBackend(LocalClipBackend):
    """模拟 CLIP 维度变化：指纹必须随之改变。"""

    dim = 128


class _AlteredFaceBackend(LocalFaceBackend):
    """模拟人脸 embedding 维度变化。"""

    dim = 288


class TestIndexFingerprint(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="photonest_test_"))
        generate_photos(self.tmp, per_category=2)
        Indexer(self.tmp).full_index()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_fingerprint_changes_with_dim(self):
        """维度变化 → 指纹变化。这是隔离测试的前提。"""
        face = LocalFaceBackend()
        clip = LocalClipBackend()
        self.assertNotEqual(
            compute_fingerprint(face, clip),
            compute_fingerprint(face, _AlteredClipBackend()),
        )
        self.assertNotEqual(
            compute_fingerprint(face, clip),
            compute_fingerprint(_AlteredFaceBackend(), clip),
        )

    def test_real_backend_names_and_dims_change_fingerprint(self):
        local_face = LocalFaceBackend()
        local_clip = LocalClipBackend()
        real_face = InsightFaceBackend()
        real_clip = OnnxClipBackend()
        local_fp = compute_fingerprint(local_face, local_clip)
        self.assertNotEqual(local_fp, compute_fingerprint(real_face, local_clip))
        self.assertNotEqual(local_fp, compute_fingerprint(local_face, real_clip))
        self.assertNotEqual(local_fp, compute_fingerprint(real_face, real_clip))
        self.assertNotEqual(
            compute_fingerprint(real_face, real_clip),
            compute_fingerprint(InsightFaceBackend("buffalo_s"), real_clip),
        )
        self.assertIn("buffalo_l", real_face.name)
        self.assertIn(real_clip.model_id, real_clip.name)
        self.assertEqual(real_face.dim, 512)
        self.assertEqual(real_clip.dim, 512)

    def test_real_backends_refuse_local_index(self):
        fingerprint = compute_fingerprint(InsightFaceBackend(), OnnxClipBackend())
        with self.assertRaises(IndexFingerprintError):
            IndexStore(self.tmp).load_meta(fingerprint)

    def test_altered_backend_refuses_old_index(self):
        """指纹不符 → 明确报错，绝不静默读旧向量。"""
        face = LocalFaceBackend()
        clip = LocalClipBackend()
        vectors_before = (self.tmp / ".photonest/index/image_vectors.bin").read_bytes()
        with self.assertRaises(IndexFingerprintError):
            IndexStore(self.tmp).load_meta(
                compute_fingerprint(face, _AlteredClipBackend())
            )
        with self.assertRaises(IndexFingerprintError):
            IndexStore(self.tmp).load_meta(
                compute_fingerprint(_AlteredFaceBackend(), clip)
            )
        # 旧索引原样保留：报错处置不等于破坏，重建必须显式发起。
        vectors_after = (self.tmp / ".photonest/index/image_vectors.bin").read_bytes()
        self.assertEqual(vectors_before, vectors_after)

    def test_old_version_refuses(self):
        """INDEX_FORMAT_VERSION 不符 → 明确报错。"""
        meta_path = self.tmp / ".photonest/index/index.meta.json"
        meta = json.loads(meta_path.read_text())
        meta["version"] = INDEX_FORMAT_VERSION + 100
        meta_path.write_text(json.dumps(meta))
        with self.assertRaises(IndexFormatError):
            IndexStore(self.tmp).load_meta()

    def test_explicit_rebuild_disposes_old_index(self):
        """显式 rebuild：旧索引被清除并重建成功，这且是唯一的处置路径。"""
        meta_path = self.tmp / ".photonest/index/index.meta.json"
        meta = json.loads(meta_path.read_text())
        meta["version"] = INDEX_FORMAT_VERSION + 100
        meta_path.write_text(json.dumps(meta))
        indexer = Indexer(self.tmp)
        stats = indexer.full_index(rebuild=True)
        self.assertGreater(stats["photos"], 0)
        new_meta = json.loads(meta_path.read_text())
        self.assertEqual(new_meta["version"], INDEX_FORMAT_VERSION)


if __name__ == "__main__":
    unittest.main()
