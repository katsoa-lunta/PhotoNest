"""照片库扫描与流式索引。

性能底线：大图库（10 万张级）必须流式处理，任何时候常驻内存的
图片特征不超过一个批次。实现上，解码、人脸检测、embedding 都按批
进行，向量随批写入 bin 文件，批次结束后引用全部释放。

GPS 红线：坐标只进索引文件，绝不进日志。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import exif as exifmod
from . import thumbs
from .backends import LocalClipBackend, LocalFaceBackend
from .cluster import deterministic_cluster
from .index import INDEX_DIR_NAME, IndexStore, compute_fingerprint
from .pngio import read_png, to_gray
from .privacy import get_logger

PHOTO_EXTS = (".png", ".jpg", ".jpeg")

logger = get_logger()


def iter_photos(library: Path) -> list[Path]:
    """遍历库内照片（跳过 .photonest 工作目录），返回确定性排序的列表。"""
    library = Path(library)
    out = []
    for p in sorted(library.rglob("*")):
        if ".photonest" in p.parts:
            continue
        if p.is_file() and p.suffix.lower() in PHOTO_EXTS:
            out.append(p)
    return out


def signature(path: Path) -> dict:
    st = path.stat()
    return {"mtime_ns": st.st_mtime_ns, "size": st.st_size}


def _photo_record(library: Path, path: Path) -> dict:
    rel = path.relative_to(library).as_posix()
    rgb, exif_block = read_png(path)
    meta = exifmod.parse_exif_block(exif_block) if exif_block else None
    record = {
        "path": rel,
        "mtime_ns": path.stat().st_mtime_ns,
        "size": path.stat().st_size,
        "datetime": (meta or {}).get("datetime"),
        # 坐标只写进索引文件本身；日志里只允许脱敏占位符。
        "gps": (
            [meta["gps"]["lat"], meta["gps"]["lon"]]
            if meta and meta.get("gps")
            else None
        ),
        "faces": [],
    }
    return record, rgb


class Indexer:
    """索引器：全量索引 + 增量扫描，全程流式。"""

    def __init__(
        self,
        library: str | Path,
        face_backend: LocalFaceBackend | None = None,
        clip_backend: LocalClipBackend | None = None,
        batch_size: int = 32,
        probe=None,
    ):
        self.library = Path(library)
        self.store = IndexStore(self.library)
        self.face_backend = face_backend or LocalFaceBackend()
        self.clip_backend = clip_backend or LocalClipBackend()
        self.batch_size = batch_size
        # probe 是测试探针：回调 ("decode", 当前存活解码数) / ("batch_end", 批大小)。
        self.probe = probe
        self._live = 0

    def _report(self, event: str, payload: int) -> None:
        if self.probe:
            self.probe(event, payload)

    def _release(self, rgb: np.ndarray) -> None:
        self._live -= 1
        del rgb

    def _process_one(
        self, path: Path
    ) -> tuple[dict, np.ndarray, list[dict], np.ndarray]:
        """处理单张照片：返回 (照片记录, 图像向量, 人脸记录列表, 人脸向量矩阵)。"""
        rgb, _ = read_png(path)
        self._live += 1
        # 常驻内存的图片特征在这一步达到峰值；断言不能超过一个批次。
        self._report("decode", self._live)
        try:
            record, _ = _photo_record(self.library, path)
            gray = to_gray(rgb)
            image_vec = self.clip_backend.embed_image(rgb)
            face_records: list[dict] = []
            face_vecs: list[np.ndarray] = []
            if hasattr(self.face_backend, "detect_and_embed"):
                # InsightFace 的识别向量依赖检测时产生的五点 landmarks；
                # 检测+对齐+识别一次完成，不能先丢成外接框再裁切。
                detections = self.face_backend.detect_and_embed(rgb)
                for box, vec in detections:
                    face_records.append({"photo": record["path"], "box": list(box[:4])})
                    face_vecs.append(vec)
            else:
                for box in self.face_backend.detect(gray):
                    vec = self.face_backend.embed(gray, box[:4])
                    face_records.append({"photo": record["path"], "box": list(box[:4])})
                    face_vecs.append(vec)
            thumb = thumbs.write_thumb(
                self.library / INDEX_DIR_NAME, record["path"], rgb
            )
            record["thumb"] = thumb.relative_to(self.library).as_posix()
            fv = (
                np.stack(face_vecs).astype(np.float32)
                if face_vecs
                else np.zeros((0, self.face_backend.dim), dtype=np.float32)
            )
            return record, image_vec, face_records, fv
        finally:
            self._release(rgb)

    def _process_batch(
        self, paths: list[Path]
    ) -> tuple[list[dict], np.ndarray, list[dict], np.ndarray]:
        records, image_vecs, face_records, face_vec_rows = [], [], [], []
        for path in paths:
            rec, vec, faces, fvs = self._process_one(path)
            records.append(rec)
            image_vecs.append(vec)
            face_records.extend(faces)
            if len(fvs):
                face_vec_rows.append(fvs)
        self._report("batch_end", len(paths))
        img = np.stack(image_vecs).astype(np.float32)
        fv = (
            np.concatenate(face_vec_rows).astype(np.float32)
            if face_vec_rows
            else np.zeros((0, self.face_backend.dim), dtype=np.float32)
        )
        return records, img, face_records, fv

    def _batches(self, paths: list[Path]):
        for i in range(0, len(paths), self.batch_size):
            yield paths[i : i + self.batch_size]

    def full_index(self, rebuild: bool = False) -> dict:
        """全量索引。rebuild=True 时显式删除旧索引再重建。"""
        fingerprint = compute_fingerprint(self.face_backend, self.clip_backend)
        if self.store.exists():
            if rebuild:
                self.store.wipe()
            else:
                # 校验旧索引：版本/指纹不符会在 load_meta 里明确报错。
                self.store.load_meta(fingerprint)
                logger.info("索引已存在且指纹一致，改用增量扫描")
                return self.incremental()
        self.store.create(fingerprint)
        paths = iter_photos(self.library)
        logger.info("开始全量索引，共 %d 张照片", len(paths))
        next_face_id = 0
        for batch in self._batches(paths):
            records, img_vecs, face_records, face_vecs = self._process_batch(batch)
            # 人脸 id 与 faces.jsonl 行对齐，按批顺序连续编号。
            faces_by_photo: dict[str, list[int]] = {}
            for fr in face_records:
                fr["id"] = next_face_id
                faces_by_photo.setdefault(fr["photo"], []).append(next_face_id)
                self.store.append_face(fr)
                next_face_id += 1
            for rec in records:
                rec["faces"] = faces_by_photo.get(rec["path"], [])
                self.store.append_photo(rec)
            self.store.append_vectors("image", img_vecs)
            if len(face_vecs):
                self.store.append_vectors("face", face_vecs)
        self._recluster()
        self.store.update_counts()
        logger.info("索引完成")
        return {"photos": len(paths), "faces": next_face_id}

    def incremental(self) -> dict:
        """增量扫描：只解码新增或变更的照片，其余直接沿用旧向量。

        输出顺序遵循全库扫描的确定性顺序；人脸 id 重新连续编号，
        保证 faces.jsonl 与 face_vectors.bin 行对齐。
        """
        fingerprint = compute_fingerprint(self.face_backend, self.clip_backend)
        self.store.load_meta(fingerprint)
        old_photos_list = self.store.load_photos()
        old_photos = {p["path"]: p for p in old_photos_list}
        old_row = {p["path"]: i for i, p in enumerate(old_photos_list)}
        old_faces = self.store.load_faces()
        old_img_vecs = self.store.load_vectors("image", self.clip_backend.dim)
        old_face_vecs = self.store.load_vectors("face", self.face_backend.dim)

        paths = iter_photos(self.library)
        todo: list[Path] = []
        for path in paths:
            rel = path.relative_to(self.library).as_posix()
            sig = signature(path)
            old = old_photos.get(rel)
            if (
                old is None
                or old["mtime_ns"] != sig["mtime_ns"]
                or old["size"] != sig["size"]
            ):
                todo.append(path)
        logger.info(
            "增量扫描：新增/变更 %d 张，沿用 %d 张",
            len(todo),
            len(paths) - len(todo),
        )

        # 流式处理新增/变更照片，结果按路径收进 map 备用。
        new_map: dict[str, dict] = {}
        for batch in self._batches(todo):
            records, img_vecs, face_records, face_vecs = self._process_batch(batch)
            fv_list = [face_vecs[i] for i in range(len(face_vecs))]
            cursor = 0
            for i, rec in enumerate(records):
                n_faces = sum(1 for fr in face_records if fr["photo"] == rec["path"])
                new_map[rec["path"]] = {
                    "record": rec,
                    "image_vec": img_vecs[i],
                    "faces": [fr for fr in face_records if fr["photo"] == rec["path"]],
                    "face_vecs": fv_list[cursor : cursor + n_faces],
                }
                cursor += n_faces

        photos_out, faces_out = [], []
        img_rows, face_rows = [], []
        next_face_id = 0
        for path in paths:
            rel = path.relative_to(self.library).as_posix()
            if rel in new_map:
                rec = new_map[rel]["record"]
                img_rows.append(new_map[rel]["image_vec"])
                face_entries = list(
                    zip(new_map[rel]["faces"], new_map[rel]["face_vecs"], strict=True)
                )
            else:
                old = old_photos[rel]
                rec = dict(old)
                img_rows.append(old_img_vecs[old_row[rel]])
                face_entries = [
                    (dict(old_faces[fid]), old_face_vecs[fid]) for fid in old["faces"]
                ]
            ids = []
            for fr, fv in face_entries:
                fr["id"] = next_face_id
                fr["photo"] = rel
                faces_out.append(fr)
                face_rows.append(np.asarray(fv, dtype=np.float32))
                ids.append(next_face_id)
                next_face_id += 1
            rec["faces"] = ids
            photos_out.append(rec)

        image_matrix = (
            np.stack(img_rows).astype(np.float32)
            if img_rows
            else np.zeros((0, self.clip_backend.dim), dtype=np.float32)
        )
        face_matrix = (
            np.stack(face_rows).astype(np.float32)
            if face_rows
            else np.zeros((0, self.face_backend.dim), dtype=np.float32)
        )
        self.store.rewrite(photos_out, image_matrix, faces_out, face_matrix)
        self._recluster()
        self.store.update_counts()
        return {
            "photos": len(photos_out),
            "new": len(new_map),
            "faces": len(faces_out),
        }

    def _recluster(self) -> None:
        faces = self.store.load_faces()
        vecs = self.store.load_vectors("face", self.face_backend.dim)
        if len(faces) == 0:
            self.store.save_persons({"persons": [], "next_id": 1})
            return
        labels = deterministic_cluster(vecs)
        persons = []
        for label in sorted(set(labels.tolist())):
            ids = [faces[i]["id"] for i in range(len(faces)) if labels[i] == label]
            persons.append({"id": len(persons) + 1, "faces": ids})
        self.store.save_persons({"persons": persons, "next_id": len(persons) + 1})
