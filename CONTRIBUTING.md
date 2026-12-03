# 参与开发（PhotoNest · 本地智能相册）

PhotoNest 是**单机自用**的本地工具：在本机照片库上做人脸聚类、CLIP 语义搜索、
地点轨迹地图。照片与全部索引都在本机，没有任何东西上传云端。
欢迎 issue 与 PR——但请先读下面几条，能省掉来回。

## 红线：真实照片与人脸数据都不得入库

人脸 embedding 是生物特征，本项目红线等级**最高**。仓库里只允许出现：

- **合成人脸**（生成脚本 `tools/make_fixture_faces.py`，基于开源生成模型，批量产出、
  身份可复现）；
- **CC0 / 自有版权的测试照片**（`tests/fixtures/photos/`，每张在 `LICENSES.md` 里登记来源）。

以下内容不要出现在提交、截图、日志粘贴或 issue/PR 正文里：

- 真实照片、真实相册目录结构、EXIF 里的真实 GPS 坐标；
- **人脸 embedding、聚类结果、人脸缩略图**——embedding 可以用于跨库追踪同一个人，
  按照片同等级对待；
- 由真实相册算出来的数字：照片总数、人脸数、聚类数、索引体积；
- `.env`、任何 Key。

`.gitignore` 覆盖了这些**路径**，但它拦不住你手写进文档、注释、提交信息里的**数字**。自查。

## 环境

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

- 最低支持 Python 3.10，CI 跑 3.10 / 3.12 / 3.13。
- 人脸检测与 embedding 用 InsightFace（ONNX），图文向量用 CLIP（ONNX 量化版）。
  **模型权重不进仓库**：首次运行下载到 `~/.cache/photonest/models/`，CI 走缓存层。
- 纯 CPU 可跑；有 GPU 自动加速，但所有功能必须在无 GPU 环境可用。

## 提交前请全跑一遍

```bash
python -m unittest discover -s tests -v     # 与 CI 完全一致的跑法
python -m ruff check .
python -m ruff format --check .
```

- 测试护栏（`tests/_bootstrap.py`）：**默认无条件禁止真实模型下载与网络调用**；
  确实要跑真实模型时显式设 `PHOTONEST_TESTS_ALLOW_MODELS=1`（慢，CI 不跑这条路径，
  本地跑完在 PR 里贴结果）。
- 新增或修改行为都要带回归用例；**隐私相关改动**（缩略图缓存位置、索引落盘、
  回收站策略）请带护栏用例，并说明"把修复还原后哪条用例会变红"。

## 聚类质量基线（本项目的特有门禁）

`tests/fixtures/faces/` 的合成人脸按"已知身份"分组，`test_cluster_quality.py` 断言
HDBSCAN 聚类的 V-measure 下限。改动人脸模型、embedding 维度、聚类参数任一环节，
指标不得劣化；有意的变更导致指标变化时，PR 里贴前后对比表。

**调参哲学**：宁可把同一个人拆成两个簇（用户手动合并，一次点击），
也不要把两个人并成一个簇（用户得逐张挑出来，且挑的过程一直在看陌生人脸）。
所有合并/拆分交互设计服从这条不对称性。

## 索引格式版本

人脸模型、CLIP 模型、向量维度共同构成索引指纹（`index.meta` 的 `index_fingerprint`）。
任一项变化必须 bump `INDEX_FORMAT_VERSION` 并处置旧索引（重建或明确报错），
不许"悄悄兼容"。这类 PR 必须包含：版本号变更、旧索引处置逻辑、指纹隔离测试。

## 代码风格

- 注释写**为什么**，不写"做了什么"——检测置信度阈值、聚类 min_cluster_size 的取舍
  留在注释里。
- 面向用户的文案一律中文，且隐私表述必须与实现一致。
- 提交信息用 `type(scope): 中文摘要`（`feat` / `fix` / `docs` / `test` / `perf` / `refactor`），
  scope 建议 `face` / `clip` / `index` / `cluster` / `map` / `web`。

## 性能底线

- 基准：1 万张 CC0 测试照片，冷启动全量索引 CI 基准机（4 核 CPU）< 40 分钟；
  语义搜索 P95 < 500ms；增量扫描（新增 100 张）< 30 秒。基准脚本在 `tools/benchmark.py`。
- 大图库（10 万张级）必须流式处理：任何时候常驻内存的图片特征不得超过一个批次。
- 正确性 PR 不允许让基准劣化超过 5%；性能 PR 必须贴基准对比。

## 发布流程

打 tag `vX.Y.Z`（必须与 `pyproject.toml` 的 version 一致）→ CI 跑全量单测、
构建 wheel 与 sdist、生成 SHA256SUMS 并**直接发布** Release。不手工上传附件。

## 安全

漏洞请走**私密通道**，不要开公开 issue——见 [`SECURITY.md`](SECURITY.md)。
人脸数据意外外发、缩略图缓存泄露、GPS 信息进入日志这类发现，都属于最高级别安全事件。
