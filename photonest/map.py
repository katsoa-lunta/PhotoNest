"""地点轨迹地图：从 EXIF GPS 生成自包含 HTML。

无 CDN、无外部脚本、无网络请求——SVG 全部内联，离线打开即用。
坐标展示保留两位小数足够看清轨迹，页面不含精确日志输出。
"""

from __future__ import annotations

import html
from pathlib import Path

from .index import IndexStore

_W, _H = 960, 640
_PAD = 60


def render_map(library: str | Path, out_path: str | Path) -> Path:
    """读取索引里的合成 GPS 点，输出自包含 HTML 地图。"""
    store = IndexStore(library)
    store.load_meta()
    photos = [p for p in store.load_photos() if p.get("gps")]
    photos.sort(key=lambda p: (p.get("datetime") or "", p["path"]))
    out_path = Path(out_path)
    out_path.write_text(_render_html(photos), encoding="utf-8")
    return out_path


def _project(lat: float, lon: float, bounds: tuple) -> tuple[float, float]:
    """线性投影到 SVG 坐标：合成坐标都在赤道附近小范围，线性近似足够。"""
    min_lat, max_lat, min_lon, max_lon = bounds
    span_lat = max(max_lat - min_lat, 1e-6)
    span_lon = max(max_lon - min_lon, 1e-6)
    x = _PAD + (lon - min_lon) / span_lon * (_W - 2 * _PAD)
    y = _H - _PAD - (lat - min_lat) / span_lat * (_H - 2 * _PAD)
    return x, y


def _render_html(photos: list[dict]) -> str:
    if photos:
        lats = [p["gps"][0] for p in photos]
        lons = [p["gps"][1] for p in photos]
        bounds = (min(lats), max(lats), min(lons), max(lons))
    else:
        bounds = (0.0, 1.0, 0.0, 1.0)
    points = [_project(p["gps"][0], p["gps"][1], bounds) for p in photos]

    grid = []
    for i in range(1, 5):
        gx = _PAD + i * (_W - 2 * _PAD) / 5
        gy = _PAD + i * (_H - 2 * _PAD) / 5
        grid.append(
            f'<line x1="{gx:.1f}" y1="{_PAD}" x2="{gx:.1f}" y2="{_H - _PAD}" />'
        )
        grid.append(
            f'<line x1="{_PAD}" y1="{gy:.1f}" x2="{_W - _PAD}" y2="{gy:.1f}" />'
        )

    circles = []
    labels = []
    for i, ((x, y), p) in enumerate(zip(points, photos, strict=True)):
        title = html.escape(p["path"])
        dt = html.escape(p.get("datetime") or "未知时间")
        circles.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6">'
            f"<title>{title} · {dt}</title></circle>"
        )
        labels.append(f'<text x="{x + 9:.1f}" y="{y + 4:.1f}">{i + 1}</text>')

    polyline = ""
    if len(points) > 1:
        pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
        polyline = f'<polyline points="{pts}" />'

    return (
        """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>PhotoNest · 地点轨迹地图</title>
<style>
body { margin: 0; font-family: sans-serif; background: #101418; color: #dde3ea; }
h1 { font-size: 18px; padding: 16px 24px 0; }
p.note { font-size: 12px; padding: 0 24px; color: #8a94a3; }
svg { display: block; margin: 16px 24px; background: #1b2530; border-radius: 8px; }
line { stroke: #33414f; stroke-width: 1; }
polyline { fill: none; stroke: #4f8fe8; stroke-width: 2; stroke-dasharray: 6 4; }
circle { fill: #ffb84d; stroke: #101418; stroke-width: 1.5; }
circle:hover { fill: #ff7a4d; }
text { fill: #dde3ea; font-size: 12px; }
</style>
</head>
<body>
<h1>地点轨迹地图（合成测试坐标）</h1>
<p class="note">数据全部来自本机索引，页面无网络请求、无外部资源。
测试坐标为程序生成的合成网格点，不代表真实位置。</p>
"""
        + f"""<svg width="{_W}" height="{_H}" viewBox="0 0 {_W} {_H}">
{chr(10).join(grid)}
{polyline}
{chr(10).join(circles)}
{chr(10).join(labels)}
</svg>
<p class="note">共 {len(photos)} 个定位点，按拍摄时间排序连线。</p>
</body>
</html>
"""
    )
