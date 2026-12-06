"""测试护栏：默认无条件禁止真实模型下载与网络调用。

- socket 级补丁：connect/connect_ex 一律拒绝；bind 只放行 127.0.0.1
  （本地 Web 界面测试需要起服务）。
- 模型加载护栏：photonest.backends.assert_models_allowed 在
  未设 PHOTONEST_TESTS_ALLOW_MODELS=1 时抛错。
重复 import 幂等。
"""

import os
import socket

from photonest.privacy import deny_socket

if os.environ.get("PHOTONEST_TESTS_ALLOW_MODELS") != "1":
    deny_socket(socket)
