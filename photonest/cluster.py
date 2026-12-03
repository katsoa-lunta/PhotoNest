"""确定性人脸聚类（纯 numpy，无 sklearn/HDBSCAN 依赖）。

调参哲学：**宁可把同一个人拆成两个簇（用户手动合并一次点击），
也不要把两个人并成一个簇（用户得逐张挑出来，且一直在看陌生人脸）**。
因此合并准则用最保守的 complete-linkage：两个簇里任意一对
人脸的相似度都必须过阈值，才允许合并。所有合并/拆分交互服从
这条不对称性。

确定性保证：边按 (-similarity, i, j) 排序，簇号按簇内最小成员
序号分配，同样输入永远得到同样输出。
"""

from __future__ import annotations

import numpy as np


def deterministic_cluster(vectors: np.ndarray, threshold: float = 0.75) -> np.ndarray:
    """complete-linkage 阈值聚类，返回每个样本的簇标签（0..K-1）。

    threshold=0.75 的取舍：本地后端下同一身份的余弦相似度稳定在
    0.9 以上，跨身份一般在 ±0.15 附近，阈值放在中间并偏严——
    宁拆不并，理由见模块 docstring。
    """
    n = len(vectors)
    if n == 0:
        return np.zeros(0, dtype=int)
    vecs = vectors.astype(np.float64)
    sims = vecs @ vecs.T
    parent = list(range(n))
    members: dict[int, list[int]] = {i: [i] for i in range(n)}

    def find(x: int) -> int:
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    edges = [
        (sims[i, j], i, j)
        for i in range(n)
        for j in range(i + 1, n)
        if sims[i, j] >= threshold
    ]
    edges.sort(key=lambda e: (-e[0], e[1], e[2]))
    for _, i, j in edges:
        ri, rj = find(i), find(j)
        if ri == rj:
            continue
        # complete-linkage：跨簇所有成员对都必须过阈值
        ok = all(sims[a, b] >= threshold for a in members[ri] for b in members[rj])
        if ok:
            parent[rj] = ri
            members[ri].extend(members[rj])
            del members[rj]

    # 簇号确定性：按簇内最小成员序号排序后编号
    roots = sorted({find(i) for i in range(n)}, key=lambda r: min(members[r]))
    label_of = {root: idx for idx, root in enumerate(roots)}
    return np.array([label_of[find(i)] for i in range(n)], dtype=int)


def v_measure(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    """V-measure：homogeneity 与 completeness 的调和均值。

    不依赖 sklearn，自己实现以便离线测试。
    """
    n = len(labels_true)
    if n == 0:
        return 1.0
    pairs: dict[tuple[int, int], int] = {}
    true_counts: dict[int, int] = {}
    pred_counts: dict[int, int] = {}
    for t, p in zip(labels_true, labels_pred, strict=True):
        t, p = int(t), int(p)
        pairs[(t, p)] = pairs.get((t, p), 0) + 1
        true_counts[t] = true_counts.get(t, 0) + 1
        pred_counts[p] = pred_counts.get(p, 0) + 1

    mi = 0.0
    for (t, p), c in pairs.items():
        mi += (c / n) * np.log((c * n) / (true_counts[t] * pred_counts[p]))

    h_true = -sum((c / n) * np.log(c / n) for c in true_counts.values())
    h_pred = -sum((c / n) * np.log(c / n) for c in pred_counts.values())

    homogeneity = 1.0 if h_true == 0 else mi / h_true
    completeness = 1.0 if h_pred == 0 else mi / h_pred
    if homogeneity + completeness == 0:
        return 0.0
    return 2.0 * homogeneity * completeness / (homogeneity + completeness)


def merge_persons(persons: dict, pid_a: int, pid_b: int) -> dict:
    """合并两个人物簇：pid_b 的所有人脸并入 pid_a。

    合并是安全的便宜操作（宁拆不并的"并"侧由用户一次点击完成），
    因此交互上提供一键合并。
    """
    persons = _validate_persons(persons)
    a = _find_person(persons, pid_a)
    b = _find_person(persons, pid_b)
    a["faces"] = sorted(set(a["faces"]) | set(b["faces"]))
    persons["persons"] = [p for p in persons["persons"] if p["id"] != pid_b]
    return persons


def split_person(persons: dict, pid: int, face_ids: list[int]) -> dict:
    """从人物簇中拆出指定人脸，组成新簇。

    拆分是昂贵操作（逐张确认），实现上要求显式给出人脸 id 列表，
    绝不做"自动均分"之类的隐式拆分。
    """
    persons = _validate_persons(persons)
    p = _find_person(persons, pid)
    remaining = sorted(set(p["faces"]) - set(face_ids))
    moved = sorted(set(face_ids) & set(p["faces"]))
    if not moved:
        raise ValueError("拆分列表为空：没有可移动的人脸")
    if not remaining:
        raise ValueError("不能把人全部拆走：至少保留一张人脸在原簇")
    p["faces"] = remaining
    persons["persons"].append({"id": persons["next_id"], "faces": moved})
    persons["next_id"] += 1
    return persons


def _validate_persons(persons: dict) -> dict:
    if "persons" not in persons or "next_id" not in persons:
        raise ValueError("persons 结构缺字段")
    return persons


def _find_person(persons: dict, pid: int) -> dict:
    for p in persons["persons"]:
        if p["id"] == pid:
            return p
    raise ValueError(f"人物簇不存在: {pid}")
