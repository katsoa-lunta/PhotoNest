"""语义搜索：图文向量余弦检索。

本地确定性后端下，文本与图像向量同维度、同哈希空间，
余弦相似度可直接排序。真实 CLIP 后端启用后同样走这条路径。
"""

from __future__ import annotations

from pathlib import Path

from .backends import LocalClipBackend
from .index import IndexStore, compute_fingerprint


def search(
    library: str | Path,
    query: str,
    k: int = 5,
    clip_backend: LocalClipBackend | None = None,
    face_backend=None,
) -> list[tuple[float, dict]]:
    """返回 [(score, photo_record)]，按分数降序、路径字典序确定性排序。"""
    clip = clip_backend or LocalClipBackend()
    if face_backend is None:
        from .backends import LocalFaceBackend

        face_backend = LocalFaceBackend()
    store = IndexStore(library)
    # 读索引前必须校验指纹：检索旧索引的向量属于"静默兼容"，禁止。
    store.load_meta(compute_fingerprint(face_backend, clip))
    photos = store.load_photos()
    vectors = store.load_vectors("image", clip.dim)
    if len(photos) == 0 or vectors.shape[0] == 0:
        return []
    q = clip.embed_text(query)
    scores = vectors @ q
    order = sorted(range(len(photos)), key=lambda i: (-scores[i], photos[i]["path"]))
    return [(float(scores[i]), photos[i]) for i in order[:k]]
