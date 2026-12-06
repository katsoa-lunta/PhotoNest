"""命令行入口：索引 / 搜索 / 人脸聚类 / 地图 / 回收站 / 本地界面。

面向用户的文案一律中文，隐私表述与实现一致。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .backends import (
    CLIP_BACKENDS,
    FACE_BACKENDS,
    make_clip_backend,
    make_face_backend,
)
from .cluster import merge_persons, split_person
from .errors import PhotoNestError
from .index import IndexStore, remove_photo_files
from .map import render_map
from .scanner import Indexer
from .search import search
from .trash import move_to_trash


def _add_backend_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--backend",
        choices=FACE_BACKENDS,
        default="local",
        help="人脸后端：local 离线确定性 / insightface 真实 ONNX（默认 local）",
    )
    parser.add_argument(
        "--clip-backend",
        choices=CLIP_BACKENDS,
        default="local",
        help="图文后端：local 离线确定性 / clip 真实量化 ONNX（默认 local）",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="photonest",
        description="PhotoNest · 本地智能相册（单机自用，照片与索引不出本机）",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="扫描照片库并建立/更新索引")
    p_index.add_argument("library", help="照片库目录")
    p_index.add_argument("--rebuild", action="store_true", help="删除旧索引后重建")
    p_index.add_argument("--batch-size", type=int, default=32, help="流式处理批次大小")
    _add_backend_arguments(p_index)

    p_search = sub.add_parser("search", help="语义搜索（本地确定性或真实 CLIP 向量）")
    p_search.add_argument("library")
    p_search.add_argument("query")
    p_search.add_argument("-k", type=int, default=5, help="返回结果条数")
    _add_backend_arguments(p_search)

    p_faces = sub.add_parser("faces", help="人脸聚类结果查看与合并/拆分")
    p_faces.add_argument("library")
    p_faces.add_argument("action", choices=["list", "merge", "split"])
    p_faces.add_argument(
        "ids", nargs="*", help="merge: 两个人物id；split: 人物id + 人脸id列表"
    )

    p_map = sub.add_parser("map", help="生成地点轨迹地图（自包含 HTML）")
    p_map.add_argument("library")
    p_map.add_argument("-o", "--out", default="map.html")

    p_trash = sub.add_parser("trash", help="把照片移入回收站（不直接删除）")
    p_trash.add_argument("library")
    p_trash.add_argument("photo", help="库内相对路径")

    p_web = sub.add_parser("web", help="启动本地极简界面（仅 127.0.0.1）")
    p_web.add_argument("library")
    p_web.add_argument("--port", type=int, default=8787)
    _add_backend_arguments(p_web)

    return parser


def cmd_index(args) -> int:
    indexer = Indexer(
        args.library,
        face_backend=make_face_backend(args.backend),
        clip_backend=make_clip_backend(args.clip_backend),
        batch_size=args.batch_size,
    )
    try:
        stats = indexer.full_index(rebuild=args.rebuild)
    except PhotoNestError as e:
        print(f"索引失败：{e}", file=sys.stderr)
        return 2
    print(f"索引完成：{stats['photos']} 张照片，{stats['faces']} 张人脸。")
    return 0


def cmd_search(args) -> int:
    try:
        results = search(
            args.library,
            args.query,
            k=args.k,
            face_backend=make_face_backend(args.backend),
            clip_backend=make_clip_backend(args.clip_backend),
        )
    except PhotoNestError as e:
        print(f"搜索失败：{e}", file=sys.stderr)
        return 2
    if not results:
        print("没有匹配结果。")
        return 0
    print(f"查询「{args.query}」的前 {len(results)} 条结果：")
    for score, rec in results:
        print(f"  {score:.3f} ｜ {rec['path']} ｜ {rec.get('datetime') or '未知时间'}")
    return 0


def cmd_faces(args) -> int:
    store = IndexStore(args.library)
    try:
        store.load_meta()
    except PhotoNestError as e:
        print(f"读取索引失败：{e}", file=sys.stderr)
        return 2
    persons = store.load_persons()
    if args.action == "list":
        for p in persons["persons"]:
            print(f"人物 #{p['id']}：{len(p['faces'])} 张人脸 ｜ 人脸id {p['faces']}")
        print("合并示例：photonest faces <库> merge 1 2")
        return 0
    try:
        if args.action == "merge":
            pid_a, pid_b = int(args.ids[0]), int(args.ids[1])
            persons = merge_persons(persons, pid_a, pid_b)
            print(f"已把人物 #{pid_b} 合并进 #{pid_a}。")
        else:
            pid = int(args.ids[0])
            face_ids = [int(x) for x in args.ids[1:]]
            persons = split_person(persons, pid, face_ids)
            print(f"已从人物 #{pid} 拆出 {len(face_ids)} 张人脸。")
    except (ValueError, IndexError) as e:
        print(f"操作失败：{e}", file=sys.stderr)
        return 2
    store.save_persons(persons)
    return 0


def cmd_map(args) -> int:
    try:
        out = render_map(args.library, args.out)
    except PhotoNestError as e:
        print(f"地图生成失败：{e}", file=sys.stderr)
        return 2
    print(f"地图已生成：{out}（自包含 HTML，无外部资源）")
    return 0


def cmd_trash(args) -> int:
    try:
        dest = move_to_trash(Path(args.library), args.photo)
        remove_photo_files(Path(args.library), args.photo)
    except (FileNotFoundError, ValueError) as e:
        print(f"删除失败：{e}", file=sys.stderr)
        return 2
    print(f"已移入回收站：{dest}（可手动捞回；索引中的衍生数据已清理）")
    print("提示：回收站文件仍在本机 .photonest/trash/ 内，如需彻底删除请自行清空。")
    return 0


def cmd_web(args) -> int:
    from .web import run_web

    try:
        run_web(
            args.library,
            args.port,
            face_backend=make_face_backend(args.backend),
            clip_backend=make_clip_backend(args.clip_backend),
        )
    except PhotoNestError as e:
        print(f"启动失败：{e}", file=sys.stderr)
        return 2
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    handlers = {
        "index": cmd_index,
        "search": cmd_search,
        "faces": cmd_faces,
        "map": cmd_map,
        "trash": cmd_trash,
        "web": cmd_web,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
