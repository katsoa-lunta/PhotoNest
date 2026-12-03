"""隐私护栏：日志脱敏与网络护栏的公共工具。

红线：GPS 坐标绝不进日志。扫描器只通过 ``get_logger`` 输出，
坐标相关字符串一律经 ``redact_gps`` 替换。
"""

from __future__ import annotations

import logging
import re

from .errors import NetworkDisabledError

_GPS_FLOAT_RE = re.compile(r"\b\d{1,3}\.\d{4,}\b")
REDACTED = "[GPS已脱敏]"


def redact_gps(text: str) -> str:
    """把文本中形如 12.345678 的高精度坐标替换为占位符。

    只匹配四位以上小数（普通数字如版本号不受影响），误伤宁可偏多，
    不可放过——坐标泄露是最高级别安全事件。
    """
    return _GPS_FLOAT_RE.sub(REDACTED, text)


class _GpsFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = redact_gps(str(record.msg))
        if record.args:
            record.args = tuple(
                redact_gps(str(a)) if isinstance(a, str) else a for a in record.args
            )
        return True


def get_logger(name: str = "photonest") -> logging.Logger:
    """统一日志入口：挂上 GPS 脱敏过滤器后再返回。"""
    logger = logging.getLogger(name)
    if not any(isinstance(f, _GpsFilter) for f in logger.filters):
        logger.addFilter(_GpsFilter())
    return logger


def deny_socket(socket_module) -> None:
    """测试护栏：socket 级补丁，禁止一切出网连接。

    只放行 127.0.0.1 的 bind（本地 Web 界面的测试需要起服务）；
    connect / connect_ex 一律拒绝。重复调用幂等。
    """
    orig_socket = socket_module.socket

    class _GuardedSocket(orig_socket):
        def connect(self, address, *args, **kwargs):
            raise NetworkDisabledError(
                f"测试护栏：禁止网络连接 {address!r}。"
                "确需联网请设 PHOTONEST_TESTS_ALLOW_MODELS=1。"
            )

        def connect_ex(self, address, *args, **kwargs):
            raise NetworkDisabledError(
                f"测试护栏：禁止网络连接 {address!r}。"
                "确需联网请设 PHOTONEST_TESTS_ALLOW_MODELS=1。"
            )

        def bind(self, address, *args, **kwargs):
            host = address[0] if isinstance(address, tuple) else address
            if host not in ("127.0.0.1", "localhost", "::1"):
                raise NetworkDisabledError(f"测试护栏：禁止绑定非回环地址 {host!r}")
            return super().bind(address, *args, **kwargs)

    socket_module.socket = _GuardedSocket
