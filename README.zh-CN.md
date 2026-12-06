# PhotoNest · 本地智能相册

[English](README.md) · **简体中文**

PhotoNest 是**单机自用**的本地工具：在本机照片库上做人脸聚类、语义搜索、
地点轨迹地图。照片与全部索引都在本机，没有任何东西上传云端。

## Local Privacy Toolbox 系列

| 项目 | 用途 |
| --- | --- |
| [ChatScope](https://github.com/katsoa-lunta/ChatScope) | 聊天记录导出的语义搜索 |
| [VoiceTrail](https://github.com/katsoa-lunta/VoiceTrail) | 本地语音消息转写与分析 |
| [MineDB](https://github.com/katsoa-lunta/MineDB) | 带 Text2SQL 的个人数据仓库 |
| [GroupGraph](https://github.com/katsoa-lunta/GroupGraph) | 群聊社交图谱分析 |
| [**PhotoNest**](https://github.com/katsoa-lunta/PhotoNest) | **本项目**：本地人脸聚类与照片语义搜索 |
| [MiniMe](https://github.com/katsoa-lunta/MiniMe) | 微调个人聊天风格的数字分身 |

## 合成素材演示

![PhotoNest 合成人脸聚类相册墙与本地语义搜索演示](docs/demo.png)

这张图由项目自己的检测、聚类、V-measure、索引与语义搜索实现生成，
只使用程序生成的合成素材；图中的 V-measure 是生成时的实测值。
运行 `python tools/make_demo_image.py` 可复现（仅合成图片时需要 Pillow）。

## 隐私承诺（与实现严格一致）

- **默认不联网**：核心功能离线可用；测试默认在 socket 层禁止出网，只有显式
  启用真实模型时才允许首次下载公开权重，照片与查询不上传。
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

最低支持 Python 3.10，默认 `local` 后端纯标准库 + numpy 即可跑全部功能。
真实模型依赖按需安装：

```bash
pip install -e ".[face]"          # InsightFace
pip install -e ".[clip]"          # 量化 CLIP
pip install -e ".[face,clip,dev]" # 全部 + 开发工具
```

> Windows 推荐使用 **Python 3.12** 运行真实模型；Python 3.14 的
> onnxruntime 原生 DLL 兼容性不属于 v0.2 的支持目标。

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

> `local` 是面向合成 fixture 与完整离线流程验证的确定性参考/演示实现；
> 真实照片库建议安装并选择 InsightFace 与 CLIP 后端。

真实后端（InsightFace ONNX / CLIP ONNX 量化版）是**可选增强路径**，权重不进仓库：

- `insightface`：`buffalo_l` 的 `det_10g.onnx` 检测 + `w600k_r50.onnx`
  识别，输出检测框、置信度和 512 维 L2 归一化向量。检测与对齐识别一次完成。
- `clip`：`Xenova/clip-vit-base-patch32` 的量化 vision/text ONNX，输出
  512 维图文向量；预处理、tokenizer、推理和归一化都在本机完成。
- 默认模型缓存为 `~/.cache/photonest/models/`（可用
  `PHOTONEST_MODEL_CACHE` 改路径），不会写入仓库或照片目录。
- 首次加载才联网下载：InsightFace 必需 ONNX 通过 HuggingFace 镜像
  `WePrompt/buffalo_l` 获取，已存在官方 GitHub Release 模型包时直接复用；
  CLIP 来自上述 HuggingFace 仓库。`HF_ENDPOINT` 默认设为
  `https://hf-mirror.com`，需要官方端点时可在启动前自行覆盖。

### 启用真实后端

真实模型沿用显式环境护栏，未设环境变量时会在导入/下载前拒绝加载。
PowerShell 示例：

```powershell
$env:PHOTONEST_TESTS_ALLOW_MODELS = "1"

photonest index <照片库> --backend insightface --clip-backend clip
photonest search <照片库> "a red coat" --backend insightface --clip-backend clip
photonest web <照片库> --backend insightface --clip-backend clip
```

`--backend` / `--clip-backend` 默认均为 `local`。`index`、后续 `search` /
`web` 必须选择建立该索引时的同一组后端；真实模型名与向量维度进入
`index_fingerprint`，与 local 索引严格隔离，错用会明确报错，不会混读向量。

**隐私边界不变**：联网只用于下载公开模型；照片像素、face embedding 和查询词
不因真实后端而上传，推理、聚类和索引都留在本机。公开模型缓存不含照片；
库内人脸索引仍是敏感生物特征，不应同步到公开仓库。

**中文查询限制**：当前 CLIP 是原生英文 CLIP，英文查询通常更可靠；v0.2 未接入
多语言 CLIP 变体。中文可分词但语义质量没有保证，建议先用英文描述颜色、
场景和物体。local 占位后端则保留中英文确定性演示能力。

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

测试护栏（`tests/_bootstrap.py`）：默认禁止真实模型下载与网络调用，真实模型
集成测试默认 skip。仅显式设 `PHOTONEST_TESTS_ALLOW_MODELS=1` 时才放行并执行：

```bash
# 推荐在 Python 3.12 环境运行；只使用合成图，不读取真实照片库
PHOTONEST_TESTS_ALLOW_MODELS=1 python -m unittest discover -s tests -p test_real_models.py -v
```

测试素材全部合成：`tools/make_fixture_faces.py` 与 `tools/make_fixture_photos.py`
程序生成，身份可复现，来源登记在 `LICENSES.md`。**仓库中不出现任何真实照片、
真实人脸、真实 GPS 坐标。**

## 安全

漏洞请走私密通道，不要开公开 issue —— 见 [SECURITY.md](SECURITY.md)。

## License

代码使用 [MIT License](LICENSE)；合成测试素材与 Demo 图片的来源和 CC0 许可
单独登记在 [LICENSES.md](LICENSES.md)。
