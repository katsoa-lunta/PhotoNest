# 更新日志

本项目遵循语义化版本。`INDEX_FORMAT_VERSION` 见 `photonest/__init__.py`。

## [0.2.0] - 2026-12-06

### Added

- 真实 InsightFace `buffalo_l` ONNX 后端：检测、五点对齐识别、512 维归一化向量，
  模型缓存到 `~/.cache/photonest/models/`，支持 HuggingFace 镜像下载。
- 真实量化 CLIP ONNX 后端：`Xenova/clip-vit-base-patch32` 图文向量、纯本地
  图像预处理与 tokenizer 推理，512 维归一化输出。
- `index` / `search` / `web` 增加 `--backend local|insightface` 与
  `--clip-backend local|clip`，默认 local 行为不变。
- `face` / `clip` 可选依赖 extras；真实模型集成测试由
  `PHOTONEST_TESTS_ALLOW_MODELS=1` 显式启用。

### Changed

- 真实模型名与向量维度进入索引指纹；local 与真实后端索引错配会明确报错。
- 测试网络护栏仅在显式允许真实模型时放行，默认离线测试仍禁止 socket。
- 人脸扫描器支持一次完成检测与 embedding，避免丢失 InsightFace 对齐信息。

### Fixed

- fixture 确定性测试改为比较解码后的像素，避免不同 zlib 版本的合法压缩
  字节差异造成 Python 3.14 误报；像素与仓库素材保持不变。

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
