"""全局最小费用流关联（Zhang, Li, Nevatia 2008 风格）。

与逐帧匈牙利/贪心不同，这里把整段序列建成一张流网络，一次性求全局最优的
跨帧路径覆盖：每个检测拆成 u_i / v_i 两点，检测边容量 1；链接边 v_i -> u_j
允许跨多帧（间隔 <= mcf_max_link_gap），受同标签 + 几何门 + 匹配阈值约束。

费用（全部 <= 0，即“奖励”）：
  检测边 u_i->v_i : -score_i      （覆盖一个检测的奖励，置信度越高奖励越大）
  链接边 v_i->u_j : -s_ij         （相似度越高越倾向连接）
  进入 source->u_i: 0             （仅 score >= init_score_threshold 的检测可进入）
  离开 v_i->sink  : 0
  回流 sink->source: 0            （构成循环流，流量自由）

所有费用非正 => 最优流覆盖全部“可进入”检测，并在全局最大化链接总相似度，
等价于 DAG 上的最大权路径覆盖。低分检测（low<=score<init）没有进入边，只能
被链接找回，与逐帧两阶段语义一致。

求解用 scipy.optimize.linprog(method="highs")。节点-弧关联矩阵全幺模(TU)，
右端项与上下界均为整数 => LP 最优基本解整数，四舍五入即得整数流。
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from video_hsg.schemas import EntityTrack, FrameEntity, FrameGraph
from video_hsg.tracking.geometry import pairwise_center, pairwise_iou, pairwise_size
from video_hsg.tracking.tracker import (
    COMPONENT_KEYS,
    _create_track,
    _finish_stats,
    _update_track,
    hierarchy_similarity,
    jaccard,
)


def _entity_similarity(
    left: FrameEntity,
    right: FrameEntity,
    iou: float,
    center: float,
    size: float,
    cfg: dict,
) -> tuple[float, dict]:
    attr = jaccard(left.attr_tokens, right.attr_tokens) if float(cfg["weight_attribute"]) > 0 else 0.0
    hier = hierarchy_similarity(left, right) if float(cfg["weight_hierarchy"]) > 0 else 0.0
    rel = jaccard(left.relation_signature, right.relation_signature) if float(cfg["weight_relation"]) > 0 else 0.0
    total = (
        float(cfg["weight_iou"]) * iou
        + float(cfg["weight_center"]) * center
        + float(cfg["weight_size"]) * size
        + float(cfg["weight_label"]) * 1.0
        + float(cfg["weight_attribute"]) * attr
        + float(cfg["weight_hierarchy"]) * hier
        + float(cfg["weight_relation"]) * rel
    )
    comps = {
        "iou": iou, "center": center, "size": size, "label": 1.0,
        "attribute": attr, "hierarchy": hier, "relation": rel,
    }
    return total, comps


def _candidate_links(frames: list[FrameGraph], entities: list[FrameEntity],
                     index_of: dict[int, int], cfg: dict, gap: int):
    """枚举所有满足门控的跨帧候选链接 (i_global, j_global, total, comps)。

    Seules les détections éligibles (score >= low, présentes dans index_of) participent
    au réseau ; les détections sous le seuil low en sont exclues, comme dans index_of.
    Énumération vectorisée (mêmes formules, somme float64) ; sémantique calculée
    uniquement sur les paires valides et court-circuitée si tous les contextes sont vides.
    """
    center_gate = float(cfg["center_gate"])
    min_iou = float(cfg["min_iou_gate"])
    threshold = float(cfg["match_threshold"])
    sigma = float(cfg["center_sigma"])
    w_iou = float(cfg["weight_iou"])
    w_center = float(cfg["weight_center"])
    w_size = float(cfg["weight_size"])
    w_label = float(cfg["weight_label"])
    w_attr = float(cfg["weight_attribute"])
    w_hier = float(cfg["weight_hierarchy"])
    w_rel = float(cfg["weight_relation"])
    use_attr = w_attr > 0
    use_hier = w_hier > 0
    use_rel = w_rel > 0
    links = []
    by_frame = [[e for e in frame.entities if id(e) in index_of] for frame in frames]
    for t in range(len(frames)):
        left = by_frame[t]
        if not left:
            continue
        boxes_a = np.asarray([e.bbox for e in left], dtype=np.float32)
        labels_a = np.array([e.canonical_label for e in left], dtype=object)
        sem_left = any(e.attr_tokens or e.relation_signature or e.parent_canonical or e.child_canonicals for e in left)
        for g in range(1, gap + 1):
            u = t + g
            if u >= len(frames):
                break
            right = by_frame[u]
            if not right:
                continue
            boxes_b = np.asarray([e.bbox for e in right], dtype=np.float32)
            iou = pairwise_iou(boxes_a, boxes_b)
            distance, center = pairwise_center(boxes_a, boxes_b, frames[u].width, frames[u].height, sigma)
            size = pairwise_size(boxes_a, boxes_b)
            labels_b = np.array([e.canonical_label for e in right], dtype=object)
            valid = (labels_a[:, None] == labels_b[None, :]) & ((distance < center_gate) | (iou >= min_iou))
            iou64 = iou.astype(np.float64)
            center64 = center.astype(np.float64)
            size64 = size.astype(np.float64)
            attr = np.zeros_like(iou64)
            hier = np.zeros_like(iou64)
            rel = np.zeros_like(iou64)
            if use_attr or use_hier or use_rel:
                sem_right = any(e.attr_tokens or e.relation_signature or e.parent_canonical or e.child_canonicals for e in right)
                if sem_left or sem_right:
                    vi, vj = np.where(valid)
                    for ii, jj in zip(vi.tolist(), vj.tolist()):
                        le = left[ii]
                        re = right[jj]
                        if use_attr:
                            attr[ii, jj] = jaccard(le.attr_tokens, re.attr_tokens)
                        if use_hier:
                            hier[ii, jj] = hierarchy_similarity(le, re)
                        if use_rel:
                            rel[ii, jj] = jaccard(le.relation_signature, re.relation_signature)
            total = (
                w_iou * iou64 + w_center * center64 + w_size * size64
                + w_label * valid.astype(np.float64)
                + w_attr * attr + w_hier * hier + w_rel * rel
            )
            li, lj = np.where(valid & (total >= threshold))
            for ii, jj in zip(li.tolist(), lj.tolist()):
                comps = {
                    "iou": float(iou[ii, jj]), "center": float(center[ii, jj]), "size": float(size[ii, jj]),
                    "label": 1.0, "attribute": float(attr[ii, jj]), "hierarchy": float(hier[ii, jj]),
                    "relation": float(rel[ii, jj]),
                }
                links.append((index_of[id(left[ii])], index_of[id(right[jj])], float(total[ii, jj]), comps))
    return links


def track_frames_global_mcf(frames: list[FrameGraph], cfg: dict, progress: bool = False):
    for frame in frames:
        for entity in frame.entities:
            entity.track_id = None

    low_th = float(cfg["low_score_threshold"])
    init_th = float(cfg["init_score_threshold"])
    min_hits = int(cfg["min_confirm_hits"])
    gap = int(cfg.get("mcf_max_link_gap", 3))

    entities: list[FrameEntity] = []
    index_of: dict[int, int] = {}
    for frame in frames:
        for entity in frame.entities:
            if entity.score >= low_th:
                index_of[id(entity)] = len(entities)
                entities.append(entity)
    n = len(entities)
    if n == 0:
        return [], _finish_stats({"n": 0, "total": 0.0, **{k: 0.0 for k in COMPONENT_KEYS}})

    links = _candidate_links(frames, entities, index_of, cfg, gap)
    if progress:
        print(f"  global MCF: {n} detections, {len(links)} candidate links (gap<={gap})", flush=True)

    # 节点编号: source=0, sink=1, u_i=2+2i, v_i=3+2i
    source, sink = 0, 1
    num_nodes = 2 + 2 * n
    tails: list[int] = []
    heads: list[int] = []
    costs: list[float] = []
    caps: list[float] = []
    edge_kind: list[tuple] = []  # ("enter"/"det"/"exit"/"link"/"return", payload)

    def add_edge(a: int, b: int, cost: float, cap: float, kind: tuple):
        tails.append(a); heads.append(b); costs.append(cost); caps.append(cap); edge_kind.append(kind)

    add_edge(sink, source, 0.0, float(n), ("return", None))
    eligible = [i for i, e in enumerate(entities) if e.score >= init_th]
    for i in eligible:
        add_edge(source, 2 + 2 * i, 0.0, 1.0, ("enter", i))
    for i, e in enumerate(entities):
        add_edge(2 + 2 * i, 3 + 2 * i, -float(e.score), 1.0, ("det", i))
        add_edge(3 + 2 * i, sink, 0.0, 1.0, ("exit", i))
    for (i, j, total, _comps) in links:
        add_edge(3 + 2 * i, 2 + 2 * j, -float(total), 1.0, ("link", (i, j)))

    m = len(tails)
    tails_arr = np.asarray(tails, dtype=np.int64)
    heads_arr = np.asarray(heads, dtype=np.int64)
    rows = np.concatenate([tails_arr, heads_arr])
    cols = np.concatenate([np.arange(m), np.arange(m)])
    data = np.concatenate([-np.ones(m), np.ones(m)])
    incidence = coo_matrix((data, (rows, cols)), shape=(num_nodes, m)).tocsr()
    bounds = [(0.0, cap) for cap in caps]

    result = linprog(np.asarray(costs, dtype=np.float64), A_eq=incidence,
                     b_eq=np.zeros(num_nodes), bounds=bounds, method="highs")
    if not result.success:
        raise RuntimeError(f"Global min-cost flow failed: {result.message}")
    flow = np.rint(result.x).astype(np.int64)
    if np.any(flow < 0) or np.any(flow > np.asarray(caps, dtype=np.int64)):
        raise RuntimeError("Global min-cost flow produced out-of-bounds integer flow")
    if np.any(incidence.dot(flow) != 0):
        raise RuntimeError("Global min-cost flow integer solution violates conservation")

    successor: dict[int, int] = {}
    link_comps: dict[int, dict] = {}
    link_total: dict[int, float] = {}
    start: set[int] = set()
    covered = np.zeros(n, dtype=bool)
    for e in range(m):
        if flow[e] <= 0:
            continue
        kind, payload = edge_kind[e]
        if kind == "det":
            covered[payload] = True
        elif kind == "enter":
            start.add(payload)
        elif kind == "link":
            i, j = payload
            successor[i] = j
    for (i, j, total, comps) in links:
        if i in successor and successor[i] == j:
            link_comps[i] = comps
            link_total[i] = total

    stats = {"n": 0, "total": 0.0, **{k: 0.0 for k in COMPONENT_KEYS}}
    tracks: list[EntityTrack] = []
    ordered_starts = sorted(start, key=lambda i: (entities[i].frame_id, entities[i].local_index))
    for number, head in enumerate(ordered_starts, start=1):
        chain = [head]
        cur = head
        while cur in successor:
            cur = successor[cur]
            chain.append(cur)
        track = _create_track(number, entities[chain[0]], min_hits)
        for prev, nxt in zip(chain, chain[1:]):
            _update_track(track, entities[nxt], link_total[prev], min_hits)
            comps = link_comps[prev]
            stats["n"] += 1
            stats["total"] += link_total[prev]
            for key in COMPONENT_KEYS:
                stats[key] += comps[key]
        tracks.append(track)

    return tracks, _finish_stats(stats)