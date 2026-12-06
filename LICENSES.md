# 测试素材来源登记（LICENSES）

红线：仓库中**不允许**出现真实照片、真实人脸、真实 GPS 坐标。
所有测试素材为程序生成的合成数据，按 CC0（公共领域）处理。

| 路径 | 内容 | 来源 | 许可 |
| --- | --- | --- | --- |
| `tests/fixtures/faces/face_id*.png` | 合成人脸：numpy 程序生成的身份模板图案，种子由 (身份, 序号) 决定，身份可复现 | `tools/make_fixture_faces.py` 自生成 | 自生成，CC0 |
| `tests/fixtures/photos/*.png` | 合成场景照片（ocean/forest/sunset/snow 色块渐变 + 噪声）与含人脸照片；EXIF GPS 为沿赤道网格点的**合成坐标**，不代表真实位置 | `tools/make_fixture_photos.py` 自生成 | 自生成，CC0 |
| `docs/demo.png` | 人脸聚类相册墙与语义搜索演示；仅使用上述合成人脸及临时生成的合成风景图，V-measure 为生成时实测 | `tools/make_demo_image.py` 自生成 | 自生成，CC0 |

重新生成的命令（结果字节级可复现，由 `tests/test_cluster_quality.py`
的 `test_fixture_determinism` 保证）：

```bash
python3 tools/make_fixture_faces.py
python3 tools/make_fixture_photos.py
python3 tools/make_demo_image.py  # 额外需要 Pillow；只读取/生成合成素材
```
