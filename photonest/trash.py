"""回收站策略：删除一律进回收站目录，绝不直接删文件。

误删恢复是自用工具的刚需；直接 ``unlink`` 不符合本项目
"数据不可逆操作必须可挽回"的默认立场。
"""

from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path

TRASH_DIR_NAME = "trash"


def move_to_trash(library: Path, relpath: str) -> Path:
    """把库内文件移入 ``.photonest/trash/`` 并按日期归档，返回新路径。

    目标重名时追加序号，避免覆盖前一次删除——回收站的语义是
    "还能捞回来"，而不是"更难找到"。
    """
    library = Path(library)
    src = library / relpath
    if not src.exists():
        raise FileNotFoundError(f"文件不存在: {relpath}")
    if TRASH_DIR_NAME in src.parts:
        raise ValueError("文件已在回收站中，不做二次移动")
    day = datetime.now().strftime("%Y%m%d")
    dest_dir = library / ".photonest" / TRASH_DIR_NAME / day
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / src.name
    n = 1
    while dest.exists():
        dest = dest_dir / f"{src.stem}_{n}{src.suffix}"
        n += 1
    shutil.move(str(src), dest)
    return dest
