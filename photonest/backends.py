"""人脸与 CLIP 后端接口、本地确定性实现与可选 ONNX 实现。

默认后端只依赖 numpy，离线可跑且结果可复现。真实后端采用惰性加载：
构造对象不会导入重型依赖、联网或读写模型缓存；首次推理时才经
``assert_models_allowed`` 护栏加载 InsightFace / CLIP。
"""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import ClassVar

import numpy as np

from .errors import ModelUnavailableError
from .pngio import to_gray

FACE_BACKENDS = ("local", "insightface")
CLIP_BACKENDS = ("local", "clip")
DEFAULT_INSIGHTFACE_MODEL = "buffalo_l"
DEFAULT_CLIP_MODEL = "Xenova/clip-vit-base-patch32"


def assert_models_allowed() -> None:
    """模型加载护栏：测试环境默认禁止真实模型下载与加载。

    确需跑真实模型时显式设 PHOTONEST_TESTS_ALLOW_MODELS=1。
    """
    if os.environ.get("PHOTONEST_TESTS_ALLOW_MODELS") != "1":
        raise ModelUnavailableError(
            "真实模型路径默认禁用：未设 PHOTONEST_TESTS_ALLOW_MODELS=1。"
            "本环境禁止模型下载与网络调用，请使用本地确定性后端。"
        )


def model_cache_dir() -> Path:
    """模型缓存根目录；可用环境变量重定向，权重永远不进照片库或仓库。"""
    configured = os.environ.get("PHOTONEST_MODEL_CACHE")
    if configured:
        return Path(configured).expanduser()
    return Path.home() / ".cache" / "photonest" / "models"


class LocalFaceBackend:
    """确定性"伪人脸检测 + embedding"后端。

    检测：合成照片的背景是低方差平滑渐变，人脸是高对比模板图案，
    用局部标准差即可稳定区分。阈值取自生成器参数（噪声 σ≈4、
    模板对比度数十），两档统计量没有重叠，检测完全确定性。

    embedding：96×96 人脸块按 8×8 均值池化成 12×12=144 维后 L2 归一化。
    均值池化对逐点噪声天然鲁棒，同一身份的向量高度相似；
    不同身份模板是独立随机的平滑图案，相关性趋近于零。
    """

    name = "local-deterministic-face"
    dim = 144

    def __init__(self, window: int = 96, stride: int = 24, min_std: float = 12.0):
        # window 与 stride 与 fixture 生成器约定一致（人脸以 96×96 贴入）。
        # min_std 选 12：背景噪声 σ≈4 → 局部 std 个位数；人脸模板 std 通常 30+。
        self.window = window
        self.stride = stride
        self.min_std = min_std

    def detect(self, gray: np.ndarray) -> list[tuple[int, int, int, int, float]]:
        """返回 [(x, y, w, h, score)]，按 (score desc, y asc, x asc) 确定性排序。"""
        h, w = gray.shape
        win = self.window
        if h < win or w < win:
            return []
        boxes: list[tuple[int, int, int, int, float]] = []
        for y in range(0, h - win + 1, self.stride):
            for x in range(0, w - win + 1, self.stride):
                score = float(gray[y : y + win, x : x + win].std())
                if score >= self.min_std:
                    boxes.append((x, y, win, win, score))
        boxes.sort(key=lambda b: (-b[4], b[1], b[0]))
        # NMS 阈值取 0.1：部分覆盖人脸的窗口与正位的 IoU 普遍在
        # 0.14–0.6 区间，阈值低了能把它们全部压掉，保证一张人脸一个框。
        return _suppress_overlaps(boxes, max_iou=0.1)

    def embed(self, gray: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
        x, y, w, h = box
        crop = gray[y : y + h, x : x + w].astype(np.float32)
        if crop.shape != (self.window, self.window):
            crop = _resize_nn(crop, self.window)
        # 12×12 均值池化 → 144 维
        blocks = crop.reshape(12, 8, 12, 8).mean(axis=(1, 3))
        vec = blocks.reshape(-1)
        # 必须做均值中心化：像素值非负，未中心化的随机图案余弦相似度
        # 系统性偏高（≈0.75），会把不同身份并成一个簇——本项目红线
        # 是"宁拆不并"，中心化才能保证跨身份相似度趋近零。
        vec = vec - vec.mean()
        return vec / np.linalg.norm(vec)


class LocalClipBackend:
    """确定性"伪 CLIP"：图文同维度向量，余弦可检索。

    文本：词干哈希进 64 维空间再归一化求和。
    图像：从像素确定性提取视觉属性词（主色相/明暗/鲜艳度），
    再经固定"场景词典"扩展（blue→ocean/sea/sky…），用同一个
    哈希空间编码。两种模态因此共享词向量，余弦检索可用。
    """

    name = "local-deterministic-clip"
    dim = 64

    # 确定性场景词典：只依赖视觉属性词，不引入外部知识库。
    SCENE_LEXICON: ClassVar[dict[str, list[str]]] = {
        "blue": ["ocean", "sea", "sky", "water"],
        "green": ["forest", "grass", "tree", "leaf"],
        "orange": ["sunset", "dusk", "fire"],
        "yellow": ["desert", "sand", "sun"],
        "red": ["flower", "sunset"],
        "purple": ["flower", "lavender"],
        "white": ["snow", "cloud", "ice"],
        "gray": ["cloud", "fog"],
        "black": ["night", "dark"],
    }

    def _token_vec(self, token: str) -> np.ndarray:
        # RandomState 种子上限 2**32-1，取模保证稳定落在合法范围。
        seed = int.from_bytes(hashlib.sha256(token.encode()).digest()[:8], "little") % (
            2**32
        )
        rng = np.random.RandomState(seed)
        vec = rng.standard_normal(self.dim).astype(np.float32)
        return vec / np.linalg.norm(vec)

    def _sum_tokens(self, tokens: list[str]) -> np.ndarray:
        if not tokens:
            return np.zeros(self.dim, dtype=np.float32)
        acc = np.zeros(self.dim, dtype=np.float32)
        for tok in tokens:
            acc += self._token_vec(tok)
        return acc / np.linalg.norm(acc)

    def embed_text(self, text: str) -> np.ndarray:
        tokens = tokenize(text)
        return self._sum_tokens(tokens)

    def embed_image(self, rgb: np.ndarray) -> np.ndarray:
        words = visual_words(rgb)
        expanded = list(words)
        for w in words:
            expanded.extend(self.SCENE_LEXICON.get(w, []))
        return self._sum_tokens(expanded)


class InsightFaceBackend:
    """InsightFace ONNX 检测与 ArcFace embedding（默认 buffalo_l）。

    ``FaceAnalysis`` 首次加载 ``~/.cache/photonest/models/buffalo_l/``；
    缺失的检测/识别权重先从 HuggingFace 镜像下载。检测与识别必须在同一次
    调用里完成：ArcFace 使用检测器返回的五点 landmarks 对齐人脸，
    仅拿一个外接框重新裁切会损失对齐信息并降低识别质量。
    """

    dim = 512

    def __init__(
        self,
        model_name: str = DEFAULT_INSIGHTFACE_MODEL,
        det_size: tuple[int, int] = (640, 640),
    ):
        self.model_name = model_name
        self.name = f"insightface-onnx-{model_name}"
        self.det_size = det_size
        self._app = None
        self._last_faces: dict[tuple[int, int, int, int], object] = {}

    def load(self):
        """加载检测与识别模块；模型缺失时从配置的镜像源下载。"""
        assert_models_allowed()
        if self._app is not None:
            return self
        # 必须在导入 huggingface_hub 前设置，常量才会采用镜像端点。
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        try:
            from huggingface_hub import hf_hub_download
            from insightface.app import FaceAnalysis
        except ImportError as e:
            raise ModelUnavailableError(
                "缺少 InsightFace 运行依赖，请安装 photonest[face]"
                "（推荐使用 Python 3.12）。"
            ) from e

        # FaceAnalysis 会在 root 下补一层 models/；传 cache 的父目录，
        # 使实际落点严格是 ~/.cache/photonest/models/<model_name>/。
        cache = model_cache_dir()
        root = cache.parent
        try:
            if self.model_name == "buffalo_l":
                # GitHub Release 在部分网络下极慢。只拉取检测/识别必需的
                # 两个官方同名 ONNX 文件；已有官方完整模型包时不会重复下载。
                model_dir = cache / self.model_name
                for filename in ("det_10g.onnx", "w600k_r50.onnx"):
                    if not (model_dir / filename).is_file():
                        hf_hub_download(
                            repo_id="WePrompt/buffalo_l",
                            filename=filename,
                            local_dir=str(model_dir),
                        )
            app = FaceAnalysis(
                name=self.model_name,
                root=str(root),
                allowed_modules=["detection", "recognition"],
                providers=["CPUExecutionProvider"],
            )
            app.prepare(ctx_id=-1, det_size=self.det_size)
        except Exception as e:
            raise ModelUnavailableError(
                f"InsightFace 模型 {self.model_name} 下载或加载失败。"
                "请检查 HuggingFace 镜像 / GitHub Release 网络与缓存权限。"
            ) from e
        self._app = app
        return self

    def _analyze(self, rgb: np.ndarray):
        self.load()
        app = self._app
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("InsightFace 输入必须是 H×W×3 RGB 数组")
        # OpenCV/InsightFace 约定 BGR；项目内部统一 RGB，必须显式换序。
        bgr = np.ascontiguousarray(rgb[..., ::-1], dtype=np.uint8)
        try:
            faces = app.get(bgr)
        except Exception as e:
            raise ModelUnavailableError(
                "InsightFace 推理失败，请检查 ONNX Runtime 安装。"
            ) from e
        faces = sorted(
            faces,
            key=lambda f: (
                -float(f.det_score),
                float(f.bbox[1]),
                float(f.bbox[0]),
            ),
        )
        height, width = rgb.shape[:2]
        rows = []
        for face in faces:
            x1, y1, x2, y2 = face.bbox.tolist()
            left = max(0, min(width, int(np.floor(x1))))
            top = max(0, min(height, int(np.floor(y1))))
            right = max(0, min(width, int(np.ceil(x2))))
            bottom = max(0, min(height, int(np.ceil(y2))))
            if right <= left or bottom <= top:
                continue
            box = (left, top, right - left, bottom - top)
            rows.append((box, float(face.det_score), face))
        self._last_faces = {box: face for box, _, face in rows}
        return rows

    def detect_and_embed(
        self, rgb: np.ndarray
    ) -> list[tuple[tuple[int, int, int, int, float], np.ndarray]]:
        """一次推理返回检测框与对应的 512 维 L2 归一化向量。"""
        out = []
        for box, score, face in self._analyze(rgb):
            vec = np.asarray(face.normed_embedding, dtype=np.float32)
            if vec.shape != (self.dim,):
                raise ModelUnavailableError(
                    f"InsightFace 输出维度异常：期望 {self.dim}，实际 {vec.shape}。"
                )
            out.append(((*box, score), vec))
        return out

    def detect(self, gray: np.ndarray) -> list[tuple[int, int, int, int, float]]:
        """兼容原检测接口；索引器优先使用 ``detect_and_embed(rgb)``。"""
        if gray.ndim != 2:
            raise ValueError("detect 兼容接口只接受二维灰度数组")
        rgb = np.repeat(gray[..., None], 3, axis=2)
        return [(*box, score) for box, score, _ in self._analyze(rgb)]

    def embed(self, gray: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
        """取同一张图最近一次检测结果的向量，避免丢失 landmarks 对齐。"""
        del gray
        try:
            face = self._last_faces[tuple(box)]
        except KeyError as e:
            raise ValueError(
                "embed 必须紧跟同一图片的 detect，并使用其原始检测框"
            ) from e
        return np.asarray(face.normed_embedding, dtype=np.float32)


class OnnxClipBackend:
    """HuggingFace 上的量化 CLIP ONNX 图文向量后端。

    默认模型为 Xenova/clip-vit-base-patch32，分别加载量化后的 vision
    与 text ONNX。图像预处理、文本 padding 和向量归一化均在本类内完成，
    无需把照片交给任何第三方服务。
    """

    dim = 512

    def __init__(self, model_id: str = DEFAULT_CLIP_MODEL):
        self.model_id = model_id
        self.name = f"clip-onnx-quantized-{model_id}"
        self._vision_session = None
        self._text_session = None
        self._tokenizer = None

    def load(self):
        assert_models_allowed()
        if self._vision_session is not None:
            return self
        # 必须在导入 huggingface_hub 前设置，常量才会采用镜像端点。
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        try:
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download
            from tokenizers import Tokenizer
        except ImportError as e:
            raise ModelUnavailableError(
                "缺少 CLIP ONNX 运行依赖，请安装 photonest[clip]（Python 3.12 推荐）。"
            ) from e

        filenames = (
            "onnx/vision_model_quantized.onnx",
            "onnx/text_model_quantized.onnx",
            "tokenizer.json",
        )
        try:
            paths = {
                filename: hf_hub_download(
                    repo_id=self.model_id,
                    filename=filename,
                    cache_dir=str(model_cache_dir() / "huggingface"),
                )
                for filename in filenames
            }
            providers = ["CPUExecutionProvider"]
            vision = ort.InferenceSession(
                paths["onnx/vision_model_quantized.onnx"], providers=providers
            )
            text = ort.InferenceSession(
                paths["onnx/text_model_quantized.onnx"], providers=providers
            )
            tokenizer = Tokenizer.from_file(paths["tokenizer.json"])
            tokenizer.enable_truncation(max_length=77)
        except Exception as e:
            raise ModelUnavailableError(
                f"CLIP 模型 {self.model_id} 下载或加载失败。"
                "请检查 hf-mirror.com / HuggingFace 网络与缓存目录权限。"
            ) from e
        self._vision_session = vision
        self._text_session = text
        self._tokenizer = tokenizer
        return self

    def embed_text(self, text: str) -> np.ndarray:
        self.load()
        encoded = self._tokenizer.encode(text)
        ids = list(encoded.ids[:77])
        mask = list(encoded.attention_mask[:77])
        padding = 77 - len(ids)
        ids.extend([0] * padding)
        mask.extend([0] * padding)
        available = {
            "input_ids": np.asarray([ids], dtype=np.int64),
            "attention_mask": np.asarray([mask], dtype=np.int64),
            "position_ids": np.arange(77, dtype=np.int64)[None, :],
        }
        feed = {
            item.name: available[item.name] for item in self._text_session.get_inputs()
        }
        outputs = self._text_session.run(None, feed)
        return self._vector(outputs, self._text_session, "text_embeds")

    def embed_image(self, rgb: np.ndarray) -> np.ndarray:
        self.load()
        pixels = _clip_pixels(rgb)
        names = {item.name for item in self._vision_session.get_inputs()}
        if "pixel_values" not in names:
            raise ModelUnavailableError("CLIP vision ONNX 缺少 pixel_values 输入。")
        outputs = self._vision_session.run(None, {"pixel_values": pixels})
        return self._vector(outputs, self._vision_session, "image_embeds")

    def _vector(self, outputs, session, preferred_name: str) -> np.ndarray:
        names = [item.name for item in session.get_outputs()]
        index = names.index(preferred_name) if preferred_name in names else 0
        vec = np.asarray(outputs[index], dtype=np.float32)
        if vec.ndim == 2 and vec.shape[0] == 1:
            vec = vec[0]
        if vec.shape != (self.dim,):
            raise ModelUnavailableError(
                f"CLIP 输出维度异常：期望 {(self.dim,)}，实际 {vec.shape}。"
            )
        norm = float(np.linalg.norm(vec))
        if norm == 0:
            raise ModelUnavailableError("CLIP 返回了零向量，无法用于余弦检索。")
        return vec / norm


def make_face_backend(name: str):
    """CLI 后端工厂；真实后端在这里仅构造，不触发模型加载。"""
    if name == "local":
        return LocalFaceBackend()
    if name == "insightface":
        return InsightFaceBackend()
    raise ValueError(f"未知人脸后端：{name}")


def make_clip_backend(name: str):
    if name == "local":
        return LocalClipBackend()
    if name == "clip":
        return OnnxClipBackend()
    raise ValueError(f"未知 CLIP 后端：{name}")


_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """极简英文词干切分：本地占位后端只承诺 ASCII 检索词。"""
    return _TOKEN_RE.findall(text.lower())


def visual_words(rgb: np.ndarray) -> list[str]:
    """从像素确定性提取视觉属性词：主色相 + 明暗 + 鲜艳度。"""
    r = float(rgb[..., 0].mean()) / 255.0
    g = float(rgb[..., 1].mean()) / 255.0
    b = float(rgb[..., 2].mean()) / 255.0
    mx, mn = max(r, g, b), min(r, g, b)
    brightness = (r + g + b) / 3.0
    sat = 0.0 if mx == 0 else (mx - mn) / mx
    words = []
    if sat < 0.08:
        if brightness > 0.75:
            words.append("white")
        elif brightness < 0.25:
            words.append("black")
        else:
            words.append("gray")
    else:
        hue = _hue_deg(r, g, b, mx, mn)
        words.append(_hue_word(hue))
    words.append("bright" if brightness > 0.5 else "dark")
    words.append("colorful" if sat > 0.3 else "plain")
    return words


def _hue_deg(r: float, g: float, b: float, mx: float, mn: float) -> float:
    diff = mx - mn
    if diff == 0:
        return 0.0
    if mx == r:
        h = ((g - b) / diff) % 6
    elif mx == g:
        h = (b - r) / diff + 2
    else:
        h = (r - g) / diff + 4
    return h * 60.0


def _hue_word(h: float) -> str:
    if h < 15 or h >= 345:
        return "red"
    if h < 45:
        return "orange"
    if h < 75:
        return "yellow"
    if h < 165:
        return "green"
    if h < 285:
        return "blue"
    if h < 345:
        return "purple"
    return "red"


def _clip_pixels(rgb: np.ndarray) -> np.ndarray:
    """CLIP 标准 224×224 RGB 预处理，返回 NCHW float32。"""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 1:
        raise ValueError("CLIP 输入必须是非空 H×W×3 RGB 数组")
    resized = _resize_bilinear(rgb, 224)
    tensor = resized.astype(np.float32) / 255.0
    mean = np.asarray([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
    std = np.asarray([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
    tensor = (tensor - mean) / std
    return np.ascontiguousarray(tensor.transpose(2, 0, 1)[None, :])


def _resize_bilinear(rgb: np.ndarray, size: int) -> np.ndarray:
    """纯 numpy 双线性缩放，避免默认安装引入 Pillow/OpenCV。"""
    height, width = rgb.shape[:2]
    ys = np.linspace(0, height - 1, size, dtype=np.float32)
    xs = np.linspace(0, width - 1, size, dtype=np.float32)
    y0 = np.floor(ys).astype(int)
    x0 = np.floor(xs).astype(int)
    y1 = np.minimum(y0 + 1, height - 1)
    x1 = np.minimum(x0 + 1, width - 1)
    wy = ys - y0
    wx = xs - x0
    top = (
        rgb[y0[:, None], x0[None, :]].astype(np.float32) * (1 - wx)[None, :, None]
        + rgb[y0[:, None], x1[None, :]].astype(np.float32) * wx[None, :, None]
    )
    bottom = (
        rgb[y1[:, None], x0[None, :]].astype(np.float32) * (1 - wx)[None, :, None]
        + rgb[y1[:, None], x1[None, :]].astype(np.float32) * wx[None, :, None]
    )
    result = top * (1 - wy)[:, None, None] + bottom * wy[:, None, None]
    return np.clip(np.rint(result), 0, 255).astype(np.uint8)


def _resize_nn(arr: np.ndarray, size: int) -> np.ndarray:
    """最近邻缩放到 (size, size)：只在检测框尺寸异常时兜底用。"""
    idx_y = (np.linspace(0, arr.shape[0] - 1, size)).astype(int)
    idx_x = (np.linspace(0, arr.shape[1] - 1, size)).astype(int)
    return arr[np.ix_(idx_y, idx_x)]


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0.0


def _suppress_overlaps(
    boxes: list[tuple[int, int, int, int, float]], max_iou: float
) -> list[tuple[int, int, int, int, float]]:
    """确定性 NMS：按既有排序取首位，剔除 IoU 过高的后续框。"""
    kept: list[tuple[int, int, int, int, float]] = []
    for b in boxes:
        if all(_iou(b[:4], k[:4]) <= max_iou for k in kept):
            kept.append(b)
    return kept


def gray_of(rgb: np.ndarray) -> np.ndarray:
    return to_gray(rgb)
