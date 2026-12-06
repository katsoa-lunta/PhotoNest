"""可选极简本地 Web 界面：http.server，仅绑定 127.0.0.1。

纯本地单机工具，界面只服务本机浏览器；绝不监听外部地址，
也绝不出网。页面无外部资源、无追踪脚本。
"""

from __future__ import annotations

import html
import http.server
import json
from pathlib import Path

from .index import IndexStore, compute_fingerprint
from .search import search

BIND_HOST = "127.0.0.1"  # 红线：仅回环地址


def make_handler(library: Path, face_backend=None, clip_backend=None):
    class PhotoNestHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            # 访问日志静默：URL 里可能带查询词，不落日志更稳妥。
            pass

        def do_GET(self):
            if self.path.startswith("/search?"):
                self._handle_search()
            elif self.path == "/" or self.path.startswith("/?"):
                self._handle_home()
            else:
                self.send_error(404, "Not Found")

        def _handle_home(self):
            store = IndexStore(library)
            persons = store.load_persons()["persons"]
            photos = store.load_photos()
            items = "\n".join(
                f"<li>{html.escape(p['path'])}"
                f"（{html.escape(p.get('datetime') or '未知时间')}）"
                + (f"｜人脸 {len(p['faces'])} 张" if p["faces"] else "")
                + "</li>"
                for p in photos[:200]
            )
            person_items = "\n".join(
                f"<li>人物 #{p['id']}：{len(p['faces'])} 张人脸</li>" for p in persons
            )
            page = _page(
                "PhotoNest · 本地相册",
                f"<h2>照片（共 {len(photos)} 张）</h2><ul>{items}</ul>"
                f"<h2>人物簇（共 {len(persons)} 个）</h2><ul>{person_items}</ul>"
                + _search_form(),
            )
            self._send_html(page)

        def _handle_search(self):
            from urllib.parse import parse_qs, urlparse

            query = parse_qs(urlparse(self.path).query).get("q", [""])[0]
            results = (
                search(
                    library,
                    query,
                    k=10,
                    face_backend=face_backend,
                    clip_backend=clip_backend,
                )
                if query
                else []
            )
            items = "\n".join(
                f"<li>{score:.3f} ｜ {html.escape(rec['path'])}</li>"
                for score, rec in results
            )
            page = _page(
                "搜索结果",
                f"<h2>查询：{html.escape(query)}</h2><ul>{items}</ul>" + _search_form(),
            )
            self._send_html(page)

        def _send_html(self, body: str):
            data = body.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    return PhotoNestHandler


def _search_form() -> str:
    return (
        '<form action="/search" method="get">搜索：'
        '<input name="q"> <button>检索</button></form>'
    )


def _page(title: str, body: str) -> str:
    style = (
        "<style>body{font-family:sans-serif;max-width:860px;margin:24px auto;"
        "padding:0 16px;}h2{font-size:16px;} li{margin:4px 0;}</style>"
    )
    footer = (
        '<hr><p style="color:#888;font-size:12px">'
        "仅绑定 127.0.0.1，页面无外部资源。</p>"
    )
    return (
        '<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">'
        f"<title>{html.escape(title)}</title>{style}</head><body>"
        f"<h1>{html.escape(title)}</h1>{body}{footer}</body></html>"
    )


def create_server(
    library: str | Path,
    port: int = 8787,
    face_backend=None,
    clip_backend=None,
) -> http.server.HTTPServer:
    """创建服务实例（仅绑定 127.0.0.1），交由调用方决定何时 serve。"""
    face = face_backend or _default_face()
    clip = clip_backend or _default_clip()
    store = IndexStore(library)
    store.load_meta(compute_fingerprint(face, clip))
    handler = make_handler(Path(library), face_backend=face, clip_backend=clip)
    server = http.server.HTTPServer((BIND_HOST, port), handler)
    return server


def run_web(
    library: str | Path,
    port: int = 8787,
    face_backend=None,
    clip_backend=None,
) -> None:
    server = create_server(
        library, port, face_backend=face_backend, clip_backend=clip_backend
    )
    host, actual_port = server.server_address
    print(f"本地界面已启动：http://{host}:{actual_port} （仅本机可访问）")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def _default_face():
    from .backends import LocalFaceBackend

    return LocalFaceBackend()


def _default_clip():
    from .backends import LocalClipBackend

    return LocalClipBackend()


def export_persons_json(library: str | Path) -> str:
    """给界面/调试用的人物簇 JSON 导出。"""
    return json.dumps(IndexStore(library).load_persons(), ensure_ascii=False)
