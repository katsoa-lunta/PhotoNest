# PhotoNest · 本地智能相册

PhotoNest 是**单机自用**的本地工具：在本机照片库上做人脸聚类、语义搜索、
地点轨迹地图。照片与全部索引都在本机，没有任何东西上传云端。

## 隐私承诺（与实现严格一致）

- **不联网**：核心功能离线可用；测试护栏在 socket 层禁止一切出网连接。
- **GPS 坐标绝不进日志**：坐标只写入索引文件，日志输出经过脱敏过滤器。
- **人脸 embedding 是生物特征**：索引与缩略图只保存在库内 `.photonest/` 目录，
  缩略图缓存位置受控，绝不使用系统临时目录。
- **删除进回收站**：`trash` 命令把文件移入 `.photonest/trash/`，绝不直接删除。
- **本地界面只绑定 127.0.0.1**：页面自包含，无外部资源、无追踪脚本。
- **索引指纹隔离**：人脸模型、CLIP 模型、向量维度任一项变化，旧索引拒绝
  静默兼容，必须显式 `--rebuild` 处置。

## 安装与运行

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
```

最低支持 Python 3.10，纯标准库 + numpy 即可跑全部功能。

## 命令行

```bash
photonest index <照片库>               # 全量索引（流式，批次大小可调 --batch-size）
photonest index <照片库> --rebuild    # 显式删除旧索引并重建
photonest search <照片库> "ocean"     # 语义搜索
photonest faces <照片库> list         # 查看人物簇
photonest faces <照片库> merge 1 2    # 合并人物簇（宁拆不并的便宜操作）
photonest faces <照片库> split 1 3 4  # 从人物 #1 拆出人脸 3、4
photonest map <照片库> -o map.html    # 地点轨迹地图（自包含 HTML）
photonest trash <照片库> <相对路径>   # 移入回收站（不直接删除）
photonest web <照片库> --port 8787    # 本地极简界面（仅 127.0.0.1）
```

## 后端架构：本地确定性实现 + 可选真实模型

默认使用**本地确定性后端**（纯 numpy，离线可跑、结果可复现）：

- 人脸检测/embedding：局部方差检测 + 12×12 均值池化 144 维向量。
  合成 fixture 的身份特征内嵌在像素模板里，同一身份向量相近、不同身份远离。
- 图文向量：词干哈希进 64 维空间；图像侧从像素确定性提取视觉属性词
  （主色相/明暗/鲜艳度），经固定场景词典扩展后与文本共享词向量，余弦检索可用。

真实后端（InsightFace ONNX / CLIP ONNX 量化版）是**可选增强路径**：
接口与文档保留，权重不进仓库，默认不启用。启用时模型权重下载到
`~/.cache/photonest/models/`，任何启用动作都会改变索引指纹，触发索引重建。
测试环境设 `PHOTONEST_TESTS_ALLOW_MODELS=1` 才会放行真实模型路径。

## 索引指纹与格式版本

`index.meta.json` 的 `index_fingerprint` = sha256(人脸模型 + CLIP 模型 + 向量维度)。
任一项变化必须 bump `INDEX_FORMAT_VERSION` 并处置旧索引（`--rebuild` 或明确报错），
绝不静默兼容。对应护栏测试在 `tests/test_index_fingerprint.py`。

## 聚类调参哲学

**宁可把同一个人拆成两个簇（手动合并一次点击），也不要把两个人并成一个簇
（用户得逐张挑出来，且一直在看陌生人脸）。** 因此合并准则用最保守的
complete-linkage，所有合并/拆分交互服从这条不对称性。

## 性能底线

- 1 万张 CC0 测试照片冷启动全量索引 < 40 分钟（4 核 CPU 基准机）
- 语义搜索 P95 < 500ms
- 增量扫描（新增 100 张）< 30 秒
- 大图库（10 万张级）流式处理：任何时候常驻内存的图片特征不超过一个批次

手动跑基准：`python3 tools/benchmark.py --quick`（小规模自检）或
`python3 tools/benchmark.py`（全量）。

## 测试

```bash
python -m unittest discover -s tests -v     # 与 CI 完全一致的跑法
python -m ruff check .
python -m ruff format --check .
```

测试护栏（`tests/_bootstrap.py`）：默认无条件禁止真实模型下载与网络调用；
确需真实模型时显式设 `PHOTONEST_TESTS_ALLOW_MODELS=1`。

测试素材全部合成：`tools/make_fixture_faces.py` 与 `tools/make_fixture_photos.py`
程序生成，身份可复现，来源登记在 `LICENSES.md`。**仓库中不出现任何真实照片、
真实人脸、真实 GPS 坐标。**

## 安全

漏洞请走私密通道，不要开公开 issue —— 见 [SECURITY.md](SECURITY.md)。
