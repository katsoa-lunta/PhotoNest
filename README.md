# PhotoNest

**A local-first smart photo album. Face clustering + semantic search, zero photos leave your machine.**

[English](README.md) · [简体中文](README.zh-CN.md)

![Python 3.10+](https://img.shields.io/badge/Python-%3E%3D3.10-3776AB?logo=python&logoColor=white)
![MIT License](https://img.shields.io/badge/License-MIT-green)
![Local-first](https://img.shields.io/badge/local--first-offline-6E56CF)

## Part of the Local Privacy Toolbox

| Project | What it does |
| --- | --- |
| [ChatScope](https://github.com/katsoa-lunta/ChatScope) | Semantic search for chat exports. |
| [VoiceTrail](https://github.com/katsoa-lunta/VoiceTrail) | Local voice-message transcription and analysis. |
| [MineDB](https://github.com/katsoa-lunta/MineDB) | Personal data warehouse with Text2SQL. |
| [GroupGraph](https://github.com/katsoa-lunta/GroupGraph) | Group-chat social graph analysis. |
| [**PhotoNest**](https://github.com/katsoa-lunta/PhotoNest) | **This project:** local face clustering and semantic photo search. |
| [MiniMe](https://github.com/katsoa-lunta/MiniMe) | Fine-tune a digital twin of your texting style. |

## See it in action

![PhotoNest demo: six synthetic face clusters and a local semantic search result](docs/demo.png)

The demo is not a mock-up: it runs PhotoNest's own detector, deterministic clusterer, V-measure implementation, indexer and semantic search over **programmatically generated synthetic fixtures**. The V-measure shown in the image is measured at generation time. No real faces, photographs or GPS coordinates are used.

Reproduce it with `python tools/make_demo_image.py` (Pillow is required only for composing the image).

## Why PhotoNest?

- **Offline by default.** The deterministic `local` face and image/text backends need only NumPy, produce reproducible results and require no model download.
- **Real models when you want them.** Optional InsightFace ONNX (`buffalo_l`) face detection/recognition and quantized CLIP ONNX (`Xenova/clip-vit-base-patch32`) run locally.
- **Conservative face clustering.** Complete-linkage clustering would rather split one person than merge two different people. Manual merge and split controls stay in your hands.
- **Useful local album tools.** Semantic search, a self-contained location map, a loopback-only web UI, incremental indexing, controlled thumbnails and trash-based deletion.
- **Streamed indexing.** Image features are processed in bounded batches, including large-library scans.

> The `local` backends are deterministic reference/demo implementations designed for the synthetic fixtures and for validating the complete offline pipeline. For real-world photo libraries, install and select the InsightFace and CLIP backends.

## Privacy by design

- **No cloud processing:** photos, face embeddings and search queries stay on your machine. Inference, clustering and indexing are local for both backend families.
- **Network access is explicit:** core functionality works offline. The test suite blocks sockets by default. Only explicitly enabled real-model setup may download public weights; it never uploads photos or queries.
- **GPS never enters logs:** coordinates may be stored in the private index, while log output passes through a redaction filter.
- **Face embeddings are biometric data:** indexes and thumbnails live under the library's `.photonest/` directory, not in an uncontrolled system cache. Do not publish or sync that directory.
- **Deletion goes to trash:** `photonest trash` moves files into `.photonest/trash/`; it does not permanently delete them.
- **Loopback-only UI:** the self-contained web interface binds to `127.0.0.1`, with no external assets or trackers.
- **Index fingerprint gate:** face model, CLIP model and vector dimensions are fingerprinted. Incompatible indexes are rejected instead of being silently mixed; use `--rebuild` deliberately.

See [SECURITY.md](SECURITY.md) for vulnerability reporting.

## Quick start

PhotoNest requires **Python 3.10+**.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"

photonest index /path/to/photos
photonest search /path/to/photos "ocean"
photonest faces /path/to/photos list
photonest web /path/to/photos --port 8787
```

Install optional real-model backends only when needed:

```bash
pip install -e ".[face]"           # InsightFace
pip install -e ".[clip]"           # Quantized CLIP
pip install -e ".[face,clip,dev]"  # Everything, including development tools
```

> **Windows:** Python 3.12 is recommended for the ONNX-based backends. Python 3.14 `onnxruntime` native-DLL compatibility is outside the v0.2 support target.

## Choose and switch backends

| Capability | `local` (default) | Optional real backend |
| --- | --- | --- |
| Face detection + embedding | Deterministic local detector, 144-dimensional vectors | `insightface`: `buffalo_l`, detector + aligned ArcFace recognition, 512-dimensional vectors |
| Image/text embedding | Deterministic shared 64-dimensional hashing space | `clip`: quantized CLIP ViT-B/32, 512-dimensional vectors |
| Network requirement | None | Public model weights may be downloaded on first use |
| Best for | Offline demos, fixtures, reproducible pipeline checks | Real-world albums and English semantic queries |

Real-model loading has an explicit environment guard. It refuses to import or download model code/weights until `PHOTONEST_TESTS_ALLOW_MODELS=1` is set.

**PowerShell:**

```powershell
$env:PHOTONEST_TESTS_ALLOW_MODELS = "1"

photonest index <library> --backend insightface --clip-backend clip
photonest search <library> "a red coat" --backend insightface --clip-backend clip
photonest web <library> --backend insightface --clip-backend clip
```

**Bash:**

```bash
export PHOTONEST_TESTS_ALLOW_MODELS=1
photonest index <library> --backend insightface --clip-backend clip
photonest search <library> "a red coat" --backend insightface --clip-backend clip
```

Use the **same backend pair** for `index` and every later `search` or `web` invocation. Model names and dimensions are part of `index_fingerprint`, so a local index cannot be silently read as an InsightFace/CLIP index (or vice versa). To change backend families, rebuild explicitly:

```bash
photonest index <library> --backend insightface --clip-backend clip --rebuild
```

Public weights are cached under `~/.cache/photonest/models/` by default; set `PHOTONEST_MODEL_CACHE` to relocate them. InsightFace's required ONNX files are fetched through the configured Hugging Face mirror when absent, and an existing official model bundle is reused. CLIP uses `Xenova/clip-vit-base-patch32`. `HF_ENDPOINT` defaults to `https://hf-mirror.com`; override it before launch if you prefer the official endpoint.

The privacy boundary does not change when real models are enabled: network access is for public model distribution only. The current CLIP model is natively English; English queries are recommended. Multilingual CLIP is not included in v0.2.

## CLI tour

```bash
photonest index <library>                    # Full streamed index; tune with --batch-size
photonest index <library> --rebuild         # Explicitly discard and rebuild the index
photonest search <library> "ocean"          # Semantic search
photonest faces <library> list              # List person clusters
photonest faces <library> merge 1 2         # Merge two person clusters
photonest faces <library> split 1 3 4       # Split faces 3 and 4 out of person 1
photonest map <library> -o map.html         # Self-contained location map
photonest trash <library> <relative-path>   # Move to library trash, never permanent deletion
photonest web <library> --port 8787         # Local UI on 127.0.0.1
```

## Clustering philosophy

**Splitting one person into two clusters is cheap to fix; merging two people into one is expensive and unsettling to fix.** PhotoNest therefore uses conservative complete-linkage: every cross-cluster pair must pass the similarity threshold before a merge. The same asymmetry guides manual merge/split interactions.

## Index format safety

`index.meta.json` stores `index_fingerprint = sha256(face model + CLIP model + vector dimensions)`. A model or dimension change requires an index-format migration or explicit `--rebuild`; silent compatibility is intentionally forbidden. Regression coverage lives in [tests/test_index_fingerprint.py](tests/test_index_fingerprint.py).

## Tests

```bash
python -m unittest discover -s tests -v
python -m ruff check .
python -m ruff format --check .
```

The default suite is offline: [tests/_bootstrap.py](tests/_bootstrap.py) blocks network calls and real-model loading. The two real-model integration tests are skipped unless explicitly enabled:

```bash
# Python 3.12 recommended; uses synthetic images only.
PHOTONEST_TESTS_ALLOW_MODELS=1 python -m unittest discover -s tests -p test_real_models.py -v
```

All test media are generated by [tools/make_fixture_faces.py](tools/make_fixture_faces.py) and [tools/make_fixture_photos.py](tools/make_fixture_photos.py). Their provenance and CC0 status are recorded in [LICENSES.md](LICENSES.md). **The repository contains no real photographs, real faces or real GPS coordinates.**

## Benchmarks

Performance targets for v0.2:

- Cold full index of 10,000 CC0 test photos in under 40 minutes on the four-core CPU reference machine.
- Semantic-search P95 under 500 ms.
- Incremental scan of 100 new photos in under 30 seconds.
- Bounded streaming for 100,000-photo-scale libraries: no more than one batch of decoded image features is resident at once.

Run the small self-check or the full benchmark:

```bash
python tools/benchmark.py --quick
python tools/benchmark.py
```

## License

Code is released under the [MIT License](LICENSE). Synthetic fixture and demo-asset provenance is documented separately in [LICENSES.md](LICENSES.md).
