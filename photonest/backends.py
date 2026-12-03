"""人脸与 CLIP 后端接口 + 本地确定性实现。

设计要点：
- 默认使用本地确定性后端（纯 numpy），离线可跑、结果可复现，
  合成 fixture 的身份特征内嵌在像素里，同一身份向量相近、不同身份远离。
- 真实后端（InsightFace / CLIP ONNX）只是接口占位：权重不进仓库，
  默认不启用；测试护栏下任何真实模型加载都会被 ``assert_models_allowed``
  拦下。
"""

from __future__ import annotations

import hashlib
import os
import re
from typing import ClassVar

import numpy as np

from .errors import ModelUnavailableError
from .pngio import to_gray


def assert_models_allowed() -> None:
    """模型加载护栏：测试环境默认禁止真实模型下载与加载。

    确需跑真实模型时显式设 PHOTONEST_TESTS_ALLOW_MODELS=1。
    """
    if os.environ.get("PHOTONEST_TESTS_ALLOW_MODELS") != "1":
        raise ModelUnavailableError(
            "真实模型路径默认禁用：未设 PHOTONEST_TESTS_ALLOW_MODELS=1。"
            "本环境禁止模型下载与网络调用，请使用本地确定性后端。"
        )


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

    这是 CLIP 的离线占位实现，只保证确定性；真实语义能力请换
    OnnxClipBackend（默认禁用）。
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
    """真实人脸后端占位（InsightFace/ONNX）。

    模型权重不进仓库，首次运行需下载到 ~/.cache/photonest/models/。
    默认不启用；护栏下 load() 直接抛错。
    """

    name = "insightface-onnx"
    dim = 512

    def load(self):
        assert_models_allowed()
        raise ModelUnavailableError(
            "InsightFace 权重未安装：本环境不下载模型。"
            "请参考 README 的真实后端章节自行准备权重后再启用。"
        )


class OnnxClipBackend:
    """真实 CLIP 后端占位（ONNX 量化版）。默认不启用。"""

    name = "clip-onnx-quantized"
    dim = 512

    def load(self):
        assert_models_allowed()
        raise ModelUnavailableError(
            "CLIP ONNX 权重未安装：本环境不下载模型。"
            "请参考 README 的真实后端章节自行准备权重后再启用。"
        )


_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """极简英文词干切分：本地占位后端只承诺 ASCII 检索词。

    面向用户的中文提示在 CLI 层给出；查询词建议用 README 列出的词表。
    """
    return _TOKEN_RE.findall(text.lower())


def visual_words(rgb: np.ndarray) -> list[str]:
    """从像素确定性提取视觉属性词：主色相 + 明暗 + 鲜艳度。

    用均值颜色的简易 HSV 换算。合成照片的主色相由生成器控制，
    分类边界留足余量，结果完全可复现。
    """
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
