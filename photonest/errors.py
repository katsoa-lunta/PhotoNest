"""PhotoNest 自定义异常类型。"""


class PhotoNestError(Exception):
    """项目所有可预期错误的基类。"""


class IndexFormatError(PhotoNestError):
    """索引格式版本与当前代码不一致：必须显式处置，绝不静默兼容。"""


class IndexFingerprintError(PhotoNestError):
    """索引指纹（人脸模型 + CLIP 模型 + 向量维度）与当前后端不一致。"""


class ModelUnavailableError(PhotoNestError):
    """真实模型（InsightFace / CLIP ONNX）未启用或权重不可用。"""


class NetworkDisabledError(PhotoNestError):
    """测试护栏生效中：网络调用被禁止。"""
