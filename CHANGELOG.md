# 更新日志

本项目遵循语义化版本。`INDEX_FORMAT_VERSION` 见 `photonest/__init__.py`。

## [0.1.0] - 2026-05-30

### 新增

- 照片库扫描与索引：EXIF 解析抽象（PNG eXIf / JPEG APP1），GPS 坐标只进索引不进日志
- 本地确定性人脸后端：检测 + 144 维 embedding；确定性 complete-linkage 聚类
- 本地确定性图文向量后端：64 维哈希词向量，余弦检索
- 索引落盘与指纹隔离：`index.meta` 含 `index_fingerprint` 与 `INDEX_FORMAT_VERSION=1`，
  指纹/版本变化拒绝静默兼容，显式 `--rebuild` 处置
- 地点轨迹地图：自包含 HTML + 内联 SVG，无外部资源
- 缩略图缓存（位置受控）与回收站策略
- 流式索引：常驻内存图片特征不超过一个批次
- 命令行入口（index / search / faces / map / trash / web）与仅绑 127.0.0.1 的本地界面
- `tools/benchmark.py`：冷启动索引、搜索 P95、增量扫描基准
- 测试护栏 `tests/_bootstrap.py`：socket 级禁网 + 模型加载护栏
