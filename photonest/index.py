"""索引落盘与格式版本管理。

索引指纹 = sha256(人脸模型 + CLIP 模型 + 向量维度)。任一项变化必须
bump ``INDEX_FORMAT_VERSION`` 并处置旧索引（重建或明确报错），
绝不静默兼容。

存储布局（全部在 ``<库>/.photonest/index/``）：
- index.meta.json   版本、指纹、统计
- photos.jsonl      每张照片一行（流式可追加）
- faces.jsonl       每张人脸一行，与 face_vectors.bin 行对齐
- face_vectors.bin  float32 行向量流（人脸 embedding）
- image_vectors.bin float32 行向量流（图文向量，与 photos.jsonl 对齐）
- persons.json      聚类结果
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np

from . import INDEX_FORMAT_VERSION
from .errors import IndexFingerprintError, IndexFormatError

INDEX_DIR_NAME = ".photonest/index"
META_FILE = "index.meta.json"
PHOTOS_FILE = "photos.jsonl"
FACES_FILE = "faces.jsonl"
FACE_VECTORS_FILE = "face_vectors.bin"
IMAGE_VECTORS_FILE = "image_vectors.bin"
PERSONS_FILE = "persons.json"


def compute_fingerprint(face_backend, clip_backend) -> str:
    """索引指纹：人脸模型 + CLIP 模型 + 向量维度共同决定。"""
    payload = json.dumps(
        {
            "face_model": face_backend.name,
            "face_dim": face_backend.dim,
            "clip_model": clip_backend.name,
            "clip_dim": clip_backend.dim,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


class IndexStore:
    """索引目录的读写入口。"""

    def __init__(self, library: str | Path):
        self.library = Path(library)
        self.dir = self.library / INDEX_DIR_NAME

    def exists(self) -> bool:
        return (self.dir / META_FILE).exists()

    def create(self, fingerprint: str) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "version": INDEX_FORMAT_VERSION,
            "index_fingerprint": fingerprint,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "counts": {"photos": 0, "faces": 0},
        }
        self._write_meta(meta)
        (self.dir / PHOTOS_FILE).write_text("")
        (self.dir / FACES_FILE).write_text("")
        (self.dir / FACE_VECTORS_FILE).write_bytes(b"")
        (self.dir / IMAGE_VECTORS_FILE).write_bytes(b"")
        self.save_persons({"persons": [], "next_id": 1})

    def wipe(self) -> None:
        """显式处置旧索引：整体删除。只在用户明确重建时调用。"""
        if self.dir.exists():
            shutil.rmtree(self.dir)

    def load_meta(self, fingerprint: str | None = None) -> dict:
        """读取 meta 并做版本与指纹校验。

        旧索引处置原则：版本不符 → 明确报错；指纹不符 → 明确报错。
        绝不"悄悄兼容"。
        """
        meta_path = self.dir / META_FILE
        if not meta_path.exists():
            raise IndexFormatError("索引不存在：请先运行 photonest index")
        meta = json.loads(meta_path.read_text())
        version = meta.get("version")
        if version != INDEX_FORMAT_VERSION:
            raise IndexFormatError(
                f"索引格式版本过旧（索引 v{version} / 当前 v{INDEX_FORMAT_VERSION}）。"
                "旧索引不做静默兼容，请运行 photonest index --rebuild 重建。"
            )
        if fingerprint is not None:
            theirs = meta.get("index_fingerprint")
            if theirs != fingerprint:
                raise IndexFingerprintError(
                    "索引指纹不一致（人脸模型 / CLIP 模型 / 向量维度有变化）。"
                    "旧索引不做静默兼容，请运行 photonest index --rebuild 重建。"
                )
        return meta

    def _write_meta(self, meta: dict) -> None:
        (self.dir / META_FILE).write_text(
            json.dumps(meta, ensure_ascii=False, indent=2)
        )

    def update_counts(self) -> None:
        meta = json.loads((self.dir / META_FILE).read_text())
        meta["counts"] = {
            "photos": len(self.load_photos()),
            "faces": len(self.load_faces()),
        }
        self._write_meta(meta)

    # ---- 流式追加 ----

    def append_photo(self, record: dict) -> None:
        with (self.dir / PHOTOS_FILE).open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def append_face(self, record: dict) -> None:
        with (self.dir / FACES_FILE).open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def append_vectors(self, kind: str, vectors: np.ndarray) -> None:
        """按行追加 float32 向量到 bin 文件，索引全程不在内存里堆全量。"""
        path = self.dir / (FACE_VECTORS_FILE if kind == "face" else IMAGE_VECTORS_FILE)
        with path.open("ab") as f:
            f.write(np.ascontiguousarray(vectors, dtype=np.float32).tobytes())

    # ---- 读取 ----

    def _load_jsonl(self, name: str) -> list[dict]:
        path = self.dir / name
        if not path.exists():
            return []
        out = []
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    out.append(json.loads(line))
        return out

    def load_photos(self) -> list[dict]:
        return self._load_jsonl(PHOTOS_FILE)

    def load_faces(self) -> list[dict]:
        return self._load_jsonl(FACES_FILE)

    def load_vectors(self, kind: str, dim: int) -> np.ndarray:
        path = self.dir / (FACE_VECTORS_FILE if kind == "face" else IMAGE_VECTORS_FILE)
        if not path.exists() or path.stat().st_size == 0:
            return np.zeros((0, dim), dtype=np.float32)
        data = np.fromfile(path, dtype=np.float32)
        if data.size % dim != 0:
            raise IndexFormatError("向量文件损坏：字节数与维度不成比例")
        return data.reshape(-1, dim)

    def load_persons(self) -> dict:
        path = self.dir / PERSONS_FILE
        if not path.exists():
            return {"persons": [], "next_id": 1}
        return json.loads(path.read_text())

    def save_persons(self, persons: dict) -> None:
        (self.dir / PERSONS_FILE).write_text(json.dumps(persons, ensure_ascii=False))

    def rewrite(
        self,
        photos: list[dict],
        image_vectors: np.ndarray,
        faces: list[dict],
        face_vectors: np.ndarray,
    ) -> None:
        """增量扫描后整体重写（kept + new），保证行对齐一致。"""
        (self.dir / PHOTOS_FILE).write_text(
            "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in photos),
            encoding="utf-8",
        )
        (self.dir / FACES_FILE).write_text(
            "".join(json.dumps(f, ensure_ascii=False) + "\n" for f in faces),
            encoding="utf-8",
        )
        (self.dir / IMAGE_VECTORS_FILE).write_bytes(
            np.ascontiguousarray(image_vectors, dtype=np.float32).tobytes()
        )
        (self.dir / FACE_VECTORS_FILE).write_bytes(
            np.ascontiguousarray(face_vectors, dtype=np.float32).tobytes()
        )


def remove_photo_files(library: Path, relpath: str) -> None:
    """从索引里摘除某张照片的衍生数据（回收站删除流程的索引侧）。"""
    from .thumbs import thumb_path

    tp = thumb_path(library / INDEX_DIR_NAME, relpath)
    if tp.exists():
        os.remove(tp)
