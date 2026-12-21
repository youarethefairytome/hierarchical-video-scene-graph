"""跨帧实体关联。

默认 V1 使用 IoU、中心、尺度、类别，加上属性、层次和关系邻域，分配用匈牙利算法。
也支持贪心、最小费用流和卡尔曼运动预测实验。轨迹状态是 tentative / confirmed / lost / removed。
高分检测先匹配，低分检测只用来找回已有轨迹，这是 ByteTrack 的两阶段。
被移除的已确认轨迹可以在短间隔后恢复，这是 OC-SORT 式的观测恢复。
"""

from __future__ import annotations

from collections import defaultdict
from collections import deque

import numpy as np
from scipy.optimize import linear_sum_assignment

from video_hsg.schemas import EntityTrack, FrameEntity, FrameGraph, Observation
from video_hsg.tracking.geometry import pairwise_center, pairwise_iou, pairwise_size

COMPONENT_KEYS = ("iou", "center", "size", "label", "attribute", "hierarchy", "relation")
ASSOCIATION_STRATEGIES = ("hungarian", "greedy", "min_cost_flow", "kalman_reid", "min_cost_flow_global")


def jaccard(left, right) -> float:
    if not left or not right:
        return 0.0
    left_set = set(left)
    right_set = set(right)
    union = left_set | right_set
    if not union:
        return 0.0
    return len(left_set & right_set) / len(union)


def hierarchy_similarity(track: EntityTrack, entity: FrameEntity) -> float:
    parts: list[float] = []
    if track.parent_canonical and entity.parent_canonical:
        parts.append(1.0 if track.parent_canonical == entity.parent_canonical else 0.0)
    if track.child_canonicals and entity.child_canonicals:
        parts.append(jaccard(track.child_canonicals, entity.child_canonicals))
    if not parts:
        return 0.0
    return sum(parts) / len(parts)


def score_matrices(
    tracks: list[EntityTrack],
    entities: list[FrameEntity],
    frame: FrameGraph,
    cfg: dict,
    predicted_boxes: list[list[float]] | None = None,
):
    count_t = len(tracks)
    count_e = len(entities)
    scores = np.zeros((count_t, count_e), dtype=np.float32)
    components = {key: np.zeros((count_t, count_e), dtype=np.float32) for key in COMPONENT_KEYS}
    if count_t == 0 or count_e == 0:
        return scores, components

    if predicted_boxes is not None and len(predicted_boxes) != count_t:
        raise ValueError("predicted_boxes must contain one box per track")
    boxes_t = np.asarray(
        predicted_boxes if predicted_boxes is not None else [track.observations[-1].bbox for track in tracks],
        dtype=np.float32,
    )
    boxes_e = np.asarray([entity.bbox for entity in entities], dtype=np.float32)
    iou = pairwise_iou(boxes_t, boxes_e)
    distance, center = pairwise_center(boxes_t, boxes_e, frame.width, frame.height, cfg["center_sigma"])
    size = pairwise_size(boxes_t, boxes_e)

    w_iou = float(cfg["weight_iou"])
    w_center = float(cfg["weight_center"])
    w_size = float(cfg["weight_size"])
    w_label = float(cfg["weight_label"])
    w_attr = float(cfg["weight_attribute"])
    w_hier = float(cfg["weight_hierarchy"])
    w_rel = float(cfg["weight_relation"])
    center_gate = float(cfg["center_gate"])
    min_iou = float(cfg["min_iou_gate"])

    # Version vectorisée (mêmes formules, somme en float64 puis cast float32 comme l'original).
    labels_t = np.array([track.canonical_label for track in tracks], dtype=object)
    labels_e = np.array([entity.canonical_label for entity in entities], dtype=object)
    label_match = labels_t[:, None] == labels_e[None, :]
    valid = label_match & ((distance < center_gate) | (iou >= min_iou))

    iou64 = iou.astype(np.float64)
    center64 = center.astype(np.float64)
    size64 = size.astype(np.float64)
    attr = np.zeros((count_t, count_e), dtype=np.float64)
    hier = np.zeros((count_t, count_e), dtype=np.float64)
    rel = np.zeros((count_t, count_e), dtype=np.float64)
    use_attr = w_attr > 0
    use_hier = w_hier > 0
    use_rel = w_rel > 0
    if use_attr or use_hier or use_rel:
        has_semantic = any(
            t.recent_attr_tokens or t.relation_signature or t.parent_canonical or t.child_canonicals
            for t in tracks
        ) or any(
            e.attr_tokens or e.relation_signature or e.parent_canonical or e.child_canonicals
            for e in entities
        )
        if has_semantic:
            vi, vj = np.where(valid)
            for i, j in zip(vi.tolist(), vj.tolist()):
                track = tracks[i]
                entity = entities[j]
                if use_attr:
                    attr[i, j] = jaccard(track.recent_attr_tokens, entity.attr_tokens)
                if use_hier:
                    hier[i, j] = hierarchy_similarity(track, entity)
                if use_rel:
                    rel[i, j] = jaccard(track.relation_signature, entity.relation_signature)

    total = (
        w_iou * iou64
        + w_center * center64
        + w_size * size64
        + w_label * label_match.astype(np.float64)
        + w_attr * attr
        + w_hier * hier
        + w_rel * rel
    )
    validf = valid.astype(np.float64)
    scores = (total * validf).astype(np.float32)
    components["iou"] = (iou64 * validf).astype(np.float32)
    components["center"] = (center64 * validf).astype(np.float32)
    components["size"] = (size64 * validf).astype(np.float32)
    components["label"] = valid.astype(np.float32)
    components["attribute"] = (attr * validf).astype(np.float32)
    components["hierarchy"] = (hier * validf).astype(np.float32)
    components["relation"] = (rel * validf).astype(np.float32)
    return scores, components


def _greedy_pairs(scores: np.ndarray, threshold: float) -> list[tuple[int, int]]:
    candidates = [
        (float(scores[row, col]), row, col)
        for row, col in zip(*np.where(scores >= threshold))
    ]
    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
    used_rows: set[int] = set()
    used_cols: set[int] = set()
    pairs = []
    for _score, row, col in candidates:
        if row in used_rows or col in used_cols:
            continue
        used_rows.add(row)
        used_cols.add(col)
        pairs.append((row, col))
    return pairs


def _add_flow_edge(graph: list[list[list[float | int]]], start: int, end: int, cost: float):
    forward: list[float | int] = [end, len(graph[end]), 1, cost]
    reverse: list[float | int] = [start, len(graph[start]), 0, -cost]
    graph[start].append(forward)
    graph[end].append(reverse)
    return forward


def _min_cost_flow_pairs(scores: np.ndarray, threshold: float) -> list[tuple[int, int]]:
    track_count, entity_count = scores.shape
    source = 0
    first_track = 1
    first_entity = first_track + track_count
    sink = first_entity + entity_count
    graph: list[list[list[float | int]]] = [[] for _ in range(sink + 1)]

    for row in range(track_count):
        _add_flow_edge(graph, source, first_track + row, 0.0)
    for col in range(entity_count):
        _add_flow_edge(graph, first_entity + col, sink, 0.0)

    match_edges = []
    for row in range(track_count):
        for col in range(entity_count):
            score = float(scores[row, col])
            if score >= threshold:
                edge = _add_flow_edge(graph, first_track + row, first_entity + col, -score)
                match_edges.append((row, col, edge))

    while True:
        distances = [float("inf")] * len(graph)
        previous: list[tuple[int, int] | None] = [None] * len(graph)
        queued = [False] * len(graph)
        distances[source] = 0.0
        queue = deque([source])
        queued[source] = True

        while queue:
            node = queue.popleft()
            queued[node] = False
            for edge_index, edge in enumerate(graph[node]):
                target, _reverse_index, capacity, cost = edge
                if int(capacity) <= 0:
                    continue
                next_distance = distances[node] + float(cost)
                if next_distance >= distances[int(target)] - 1e-12:
                    continue
                distances[int(target)] = next_distance
                previous[int(target)] = (node, edge_index)
                if not queued[int(target)]:
                    queue.append(int(target))
                    queued[int(target)] = True

        if previous[sink] is None:
            break
        node = sink
        while node != source:
            parent, edge_index = previous[node]
            edge = graph[parent][edge_index]
            reverse_index = int(edge[1])
            edge[2] = int(edge[2]) - 1
            graph[node][reverse_index][2] = int(graph[node][reverse_index][2]) + 1
            node = parent

    return [(row, col) for row, col, edge in match_edges if int(edge[2]) == 0]


def _association_pairs(scores: np.ndarray, threshold: float, strategy: str) -> list[tuple[int, int]]:
    if strategy == "greedy":
        return _greedy_pairs(scores, threshold)
    if strategy == "min_cost_flow":
        return _min_cost_flow_pairs(scores, threshold)
    if strategy not in ("hungarian", "kalman_reid"):
        raise ValueError(f"Unknown association strategy: {strategy}")

    cost = np.full(scores.shape, 1e3, dtype=np.float64)
    valid = scores >= threshold
    cost[valid] = 1.0 - scores[valid]
    if not np.any(valid):
        return []
    rows, cols = linear_sum_assignment(cost)
    return [
        (int(row), int(col))
        for row, col in zip(rows, cols)
        if scores[row, col] >= threshold
    ]


def associate(
    tracks: list[EntityTrack],
    entities: list[FrameEntity],
    frame: FrameGraph,
    cfg: dict,
    strategy: str = "hungarian",
    predicted_boxes: list[list[float]] | None = None,
):
    if not tracks or not entities:
        return []
    scores, components = score_matrices(tracks, entities, frame, cfg, predicted_boxes)
    threshold = float(cfg["match_threshold"])
    matches = []
    solver = "hungarian" if strategy == "kalman_reid" else strategy
    for row, col in _association_pairs(scores, threshold, solver):
        comps = {key: float(components[key][row, col]) for key in COMPONENT_KEYS}
        matches.append((int(row), int(col), float(scores[row, col]), comps))
    return matches


def _bbox_measurement(bbox: list[float]) -> np.ndarray:
    x1, y1, x2, y2 = (float(value) for value in bbox)
    return np.asarray([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], dtype=np.float64)


def _measurement_bbox(measurement: np.ndarray) -> list[float]:
    center_x, center_y, width, height = measurement
    return [
        float(center_x - width / 2),
        float(center_y - height / 2),
        float(center_x + width / 2),
        float(center_y + height / 2),
    ]


def _kalman_initialize(bbox: list[float], frame_id: int):
    mean = np.zeros(8, dtype=np.float64)
    mean[:4] = _bbox_measurement(bbox)
    covariance = np.diag([25.0, 25.0, 25.0, 25.0, 100.0, 100.0, 100.0, 100.0])
    return mean, covariance, frame_id


def _kalman_predict(mean: np.ndarray, covariance: np.ndarray, delta: int):
    transition = np.eye(8, dtype=np.float64)
    transition[:4, 4:] = np.eye(4, dtype=np.float64) * delta
    process_noise = np.diag([4.0, 4.0, 4.0, 4.0, 16.0, 16.0, 16.0, 16.0]) * delta
    return transition @ mean, transition @ covariance @ transition.T + process_noise


def _kalman_update(state, bbox: list[float], frame_id: int):
    mean, covariance, last_frame = state
    if frame_id > last_frame:
        mean, covariance = _kalman_predict(mean, covariance, frame_id - last_frame)
    observation = np.zeros((4, 8), dtype=np.float64)
    observation[:, :4] = np.eye(4, dtype=np.float64)
    measurement_noise = np.eye(4, dtype=np.float64) * 25.0
    innovation_covariance = observation @ covariance @ observation.T + measurement_noise
    gain = np.linalg.solve(innovation_covariance, observation @ covariance).T
    innovation = _bbox_measurement(bbox) - observation @ mean
    mean = mean + gain @ innovation
    residual = np.eye(8, dtype=np.float64) - gain @ observation
    covariance = residual @ covariance @ residual.T + gain @ measurement_noise @ gain.T
    return mean, covariance, frame_id


def _update_track(track: EntityTrack, entity: FrameEntity, match_score: float | None, min_hits: int):
    track.observations.append(
        Observation(
            frame_id=entity.frame_id,
            local_index=entity.local_index,
            local_name=entity.local_name,
            bbox=list(entity.bbox),
            score=entity.score,
            attribute_text=entity.attribute_text,
            match_score=match_score,
        )
    )
    track.end_frame = entity.frame_id
    track.hits += 1
    track.missed_count = 0
    track.status = "confirmed" if track.hits >= min_hits else "tentative"
    if entity.attribute_text and entity.attribute_text not in track.attributes:
        track.attributes.append(entity.attribute_text)
        track.attributes = track.attributes[-8:]
    track.attr_history.append(set(entity.attr_tokens))
    track.attr_history = track.attr_history[-3:]
    tokens: set[str] = set()
    for part in track.attr_history:
        tokens |= part
    track.recent_attr_tokens = tokens
    track.parent_canonical = entity.parent_canonical
    track.child_canonicals = frozenset(entity.child_canonicals)
    track.relation_signature = frozenset(entity.relation_signature)
    entity.track_id = track.track_id


def _create_track(number: int, entity: FrameEntity, min_hits: int) -> EntityTrack:
    track = EntityTrack(
        track_id=f"track_{number:05d}",
        canonical_label=entity.canonical_label,
        raw_label=entity.label,
        status="tentative",
        start_frame=entity.frame_id,
        end_frame=entity.frame_id,
        observations=[],
    )
    _update_track(track, entity, None, min_hits)
    return track


def _mark_missed(track: EntityTrack, cfg: dict):
    track.missed_count += 1
    if track.hits < int(cfg["min_confirm_hits"]):
        if track.missed_count > int(cfg["tentative_max_missed"]):
            track.status = "removed"
        else:
            track.status = "lost"
        return
    track.status = "lost"
    if track.missed_count > int(cfg["max_missed_frames"]):
        track.status = "removed"


def _revive(
    tracks: list[EntityTrack],
    entities: list[FrameEntity],
    frame: FrameGraph,
    cfg: dict,
    strategy: str,
    predicted_by_track: dict[str, list[float]],
):
    gap = int(cfg["revive_max_gap"])
    if gap <= 0 or not entities:
        return []
    min_hits = int(cfg["min_confirm_hits"])
    candidates = [
        track
        for track in tracks
        if track.status == "removed"
        and track.hits >= min_hits
        and 0 < frame.frame_id - track.end_frame <= gap
    ]
    if not candidates:
        return []
    revived_cfg = dict(cfg)
    revived_cfg["match_threshold"] = float(cfg["revive_min_score"])
    predicted = (
        [predicted_by_track[track.track_id] for track in candidates]
        if strategy == "kalman_reid" and all(track.track_id in predicted_by_track for track in candidates)
        else None
    )
    matches = associate(candidates, entities, frame, revived_cfg, strategy, predicted)
    return [(candidates[ti], entities[ei], total, comps) for ti, ei, total, comps in matches]


def _accumulate(stats: dict, total: float, comps: dict):
    stats["n"] += 1
    stats["total"] += total
    for key in COMPONENT_KEYS:
        stats[key] += comps[key]


def _finish_stats(stats: dict) -> dict:
    count = int(stats["n"])
    finished = {"accepted_matches": count}
    for key in list(COMPONENT_KEYS) + ["total"]:
        finished[f"mean_{key}"] = round(stats[key] / count, 3) if count else 0.0
    return finished


def track_frames(
    frames: list[FrameGraph],
    cfg: dict,
    progress: bool = False,
    strategy: str = "hungarian",
):
    if strategy not in ASSOCIATION_STRATEGIES:
        raise ValueError(f"Unknown association strategy: {strategy}")
    if strategy == "min_cost_flow_global":
        from video_hsg.tracking.global_mcf import track_frames_global_mcf

        return track_frames_global_mcf(frames, cfg, progress)
    for frame in frames:
        for entity in frame.entities:
            entity.track_id = None

    tracks: list[EntityTrack] = []
    next_id = 1
    min_hits = int(cfg["min_confirm_hits"])
    high_th = float(cfg["high_score_threshold"])
    low_th = float(cfg["low_score_threshold"])
    init_th = float(cfg["init_score_threshold"])
    stats = defaultdict(float)
    kalman_states = {}
    use_kalman = strategy == "kalman_reid" and bool(cfg.get("kalman_use_prediction", True))

    for frame in frames:
        if progress and frame.frame_id % 200 == 0:
            print(f"  tracking frame {frame.frame_id}/{len(frames)}", flush=True)
        active = [track for track in tracks if track.status in ("tentative", "confirmed", "lost")]
        predicted_by_track = {}
        if use_kalman:
            revive_gap = int(cfg["revive_max_gap"])
            revive_candidates = [
                track
                for track in tracks
                if track.status == "removed"
                and track.hits >= min_hits
                and 0 < frame.frame_id - track.end_frame <= revive_gap
            ]
            prediction_tracks = active + revive_candidates
            prediction_ids = {track.track_id for track in prediction_tracks}
            for track_id in list(kalman_states):
                if track_id not in prediction_ids:
                    del kalman_states[track_id]
            for track in prediction_tracks:
                state = kalman_states.get(track.track_id)
                if state is None:
                    continue
                mean, covariance, last_frame = state
                delta = max(frame.frame_id - last_frame, 1)
                mean, covariance = _kalman_predict(mean, covariance, delta)
                kalman_states[track.track_id] = (mean, covariance, frame.frame_id)
                predicted_by_track[track.track_id] = _measurement_bbox(mean[:4])
        high = [entity for entity in frame.entities if entity.score >= high_th]
        low = [entity for entity in frame.entities if low_th <= entity.score < high_th]
        matched_entity_ids: set[int] = set()
        matched_track_ids: set[str] = set()

        active_boxes = (
            [predicted_by_track[track.track_id] for track in active]
            if use_kalman
            else None
        )
        for ti, ei, total, comps in associate(active, high, frame, cfg, strategy, active_boxes):
            matched_track = active[ti]
            _update_track(matched_track, high[ei], total, min_hits)
            if use_kalman:
                kalman_states[matched_track.track_id] = _kalman_update(
                    kalman_states[matched_track.track_id], high[ei].bbox, frame.frame_id
                )
            _accumulate(stats, total, comps)
            matched_entity_ids.add(id(high[ei]))
            matched_track_ids.add(matched_track.track_id)

        remaining = [track for track in active if track.track_id not in matched_track_ids]
        remaining_boxes = (
            [predicted_by_track[track.track_id] for track in remaining]
            if use_kalman
            else None
        )
        for ti, ei, total, comps in associate(remaining, low, frame, cfg, strategy, remaining_boxes):
            matched_track = remaining[ti]
            _update_track(matched_track, low[ei], total, min_hits)
            if use_kalman:
                kalman_states[matched_track.track_id] = _kalman_update(
                    kalman_states[matched_track.track_id], low[ei].bbox, frame.frame_id
                )
            _accumulate(stats, total, comps)
            matched_entity_ids.add(id(low[ei]))
            matched_track_ids.add(matched_track.track_id)

        pending = [
            entity
            for entity in high + low
            if id(entity) not in matched_entity_ids and entity.score >= init_th
        ]
        for track, entity, total, comps in _revive(
            tracks, pending, frame, cfg, strategy, predicted_by_track
        ):
            _update_track(track, entity, total, min_hits)
            if use_kalman:
                kalman_states[track.track_id] = _kalman_update(
                    kalman_states[track.track_id], entity.bbox, frame.frame_id
                )
            _accumulate(stats, total, comps)
            matched_entity_ids.add(id(entity))
            matched_track_ids.add(track.track_id)

        for entity in pending:
            if id(entity) in matched_entity_ids:
                continue
            track = _create_track(next_id, entity, min_hits)
            tracks.append(track)
            if use_kalman:
                kalman_states[track.track_id] = _kalman_initialize(entity.bbox, frame.frame_id)
            next_id += 1

        for track in active:
            if track.track_id not in matched_track_ids:
                _mark_missed(track, cfg)

    if strategy == "kalman_reid":
        tracks = _stitch_kalman_tracks(frames, tracks, cfg, min_hits)
    return tracks, _finish_stats(stats)


def _stitch_kalman_tracks(
    frames: list[FrameGraph],
    tracks: list[EntityTrack],
    cfg: dict,
    min_hits: int,
) -> list[EntityTrack]:
    """Kalman+ReID 的轨迹级重连：对局部卡尔曼跟踪产生的碎片轨迹做一次全局语义重连。

    与逐帧关联共享同一套几何、类别、属性、层次和关系权重，但在轨迹尾部与另一条
    轨迹头部之间联合比较；几何位置使用尾部速度外推，属性使用轨迹近期属性 token，
    层次与关系使用轨迹尾部观测。用最大权一对一匹配把碎片串成更长的轨迹。
    """
    if len(tracks) < 2:
        return tracks
    max_gap = int(cfg.get("kalman_stitch_gap", 4))
    if max_gap <= 0:
        return tracks
    use_context = bool(cfg.get("kalman_stitch_context", True))
    frame_by_id = {frame.frame_id: frame for frame in frames}
    entity_by_key: dict[tuple[int, int], FrameEntity] = {}
    for frame in frames:
        for entity in frame.entities:
            entity_by_key[(frame.frame_id, entity.local_index)] = entity

    def head_entity(track: EntityTrack) -> FrameEntity | None:
        return entity_by_key.get((track.observations[0].frame_id, track.observations[0].local_index))

    # 仅比较时间上前后相邻的轨道：前一条轨迹的尾观测 -> 后一条轨迹的头观测
    ordered = sorted(enumerate(tracks), key=lambda item: (item[1].start_frame, item[1].track_id))
    candidates: list[tuple[int, int, float]] = []
    for left_pos, (left_idx, left) in enumerate(ordered):
        if not left.observations:
            continue
        left_last = left.observations[-1]
        left_bbox = [float(value) for value in left_last.bbox]
        # 用尾部最近两次观测估计速度，做 mild 外推（相机运动存在，速度权重取 0.5）
        if len(left.observations) >= 2:
            prev = left.observations[-2]
            delta_frames = max(left_last.frame_id - prev.frame_id, 1)
            vx = ((left_last.bbox[0] + left_last.bbox[2]) - (prev.bbox[0] + prev.bbox[2])) / (2 * delta_frames)
            vy = ((left_last.bbox[1] + left_last.bbox[3]) - (prev.bbox[1] + prev.bbox[3])) / (2 * delta_frames)
            vw = ((left_last.bbox[2] - left_last.bbox[0]) - (prev.bbox[2] - prev.bbox[0])) / delta_frames
            vh = ((left_last.bbox[3] - left_last.bbox[1]) - (prev.bbox[3] - prev.bbox[1])) / delta_frames
        else:
            vx = vy = vw = vh = 0.0
        for right_pos in range(left_pos + 1, len(ordered)):
            right_idx, right = ordered[right_pos]
            if not right.observations:
                continue
            gap = right.start_frame - left.end_frame
            if gap <= 0:
                continue
            if gap > max_gap:
                break
            if left.canonical_label != right.canonical_label:
                continue
            right_head = head_entity(right)
            if right_head is None:
                continue
            # 外推框（系数 0.5 抑制长间隔漂移）
            shift = gap * float(cfg.get("kalman_stitch_velocity", 0.5))
            dx, dy, dw, dh = vx * shift, vy * shift, vw * shift, vh * shift
            pred = [
                left_bbox[0] + dx,
                left_bbox[1] + dy,
                left_bbox[2] + dx + dw,
                left_bbox[3] + dy + dh,
            ]
            frame = frame_by_id[right.start_frame]
            boxes_a = np.asarray([pred], dtype=np.float32)
            boxes_b = np.asarray([right_head.bbox], dtype=np.float32)
            iou = float(pairwise_iou(boxes_a, boxes_b)[0, 0])
            distance, center = pairwise_center(boxes_a, boxes_b, frame.width, frame.height, cfg["center_sigma"])
            center_value = float(center[0, 0])
            center_distance = float(distance[0, 0])
            size = float(pairwise_size(boxes_a, boxes_b)[0, 0])
            if not ((center_distance < float(cfg["center_gate"])) or (iou >= float(cfg["min_iou_gate"]))):
                continue
            attr = jaccard(left.recent_attr_tokens, right_head.attr_tokens) if use_context and float(cfg["weight_attribute"]) > 0 else 0.0
            hier = 0.0
            if use_context and float(cfg["weight_hierarchy"]) > 0:
                parts = []
                if left.parent_canonical and right_head.parent_canonical:
                    parts.append(1.0 if left.parent_canonical == right_head.parent_canonical else 0.0)
                if left.child_canonicals and right_head.child_canonicals:
                    parts.append(jaccard(left.child_canonicals, right_head.child_canonicals))
                hier = sum(parts) / len(parts) if parts else 0.0
            rel = jaccard(left.relation_signature, right_head.relation_signature) if use_context and float(cfg["weight_relation"]) > 0 else 0.0
            total = (
                float(cfg["weight_iou"]) * iou
                + float(cfg["weight_center"]) * center_value
                + float(cfg["weight_size"]) * size
                + float(cfg["weight_label"]) * 1.0
                + float(cfg["weight_attribute"]) * attr
                + float(cfg["weight_hierarchy"]) * hier
                + float(cfg["weight_relation"]) * rel
            )
            if total >= float(cfg["match_threshold"]):
                candidates.append((left_idx, right_idx, total))
    if not candidates:
        return tracks
    rows = sorted({item[0] for item in candidates})
    cols = sorted({item[1] for item in candidates})
    if not rows or not cols:
        return tracks
    row_pos = {value: index for index, value in enumerate(rows)}
    col_pos = {value: index for index, value in enumerate(cols)}
    cost = np.zeros((len(rows), len(cols)), dtype=np.float64)
    edge_score = {}
    for left_idx, right_idx, total in candidates:
        cost[row_pos[left_idx], col_pos[right_idx]] = -total
        edge_score[(left_idx, right_idx)] = total
    matched_rows, matched_cols = linear_sum_assignment(cost)
    successor: dict[int, int] = {}
    for row, col in zip(matched_rows.tolist(), matched_cols.tolist()):
        left_idx, right_idx = rows[row], cols[col]
        if (left_idx, right_idx) in edge_score:
            successor[left_idx] = right_idx
    if not successor:
        return tracks
    predecessors = {value: key for key, value in successor.items()}
    chains: list[list[int]] = []
    visited: set[int] = set()
    for idx in range(len(tracks)):
        if idx in predecessors or idx in visited:
            continue
        chain = [idx]
        visited.add(idx)
        cur = idx
        while cur in successor:
            nxt = successor[cur]
            if nxt in visited:
                break
            chain.append(nxt)
            visited.add(nxt)
            cur = nxt
        chains.append(chain)
    for idx in range(len(tracks)):
        if idx not in visited:
            chains.append([idx])
    chains.sort(key=lambda chain: (tracks[chain[0]].start_frame, tracks[chain[0]].track_id))
    old_to_new: dict[str, str] = {}
    merged_tracks: list[EntityTrack] = []
    for number, chain in enumerate(chains, start=1):
        members = [tracks[index] for index in chain]
        base = members[0]
        observations = []
        for member in members:
            observations.extend(member.observations)
        observations.sort(key=lambda obs: (obs.frame_id, obs.local_index))
        attributes: list[str] = []
        for member in members:
            for text in member.attributes:
                if text and text not in attributes:
                    attributes.append(text)
        attributes = attributes[-8:]
        attr_history: list[set[str]] = []
        for member in members:
            attr_history.extend(member.attr_history[-3:])
        attr_history = attr_history[-3:]
        recent_tokens: set[str] = set()
        for part in attr_history:
            recent_tokens |= part
        last = members[-1]
        track = EntityTrack(
            track_id=f"track_{number:05d}",
            canonical_label=base.canonical_label,
            raw_label=base.raw_label,
            status="confirmed" if len(observations) >= min_hits else "tentative",
            start_frame=observations[0].frame_id,
            end_frame=observations[-1].frame_id,
            observations=observations,
        )
        track.hits = len(observations)
        track.missed_count = 0
        track.attributes = attributes
        track.attr_history = attr_history
        track.recent_attr_tokens = recent_tokens
        track.parent_canonical = last.parent_canonical
        track.child_canonicals = last.child_canonicals
        track.relation_signature = last.relation_signature
        merged_tracks.append(track)
        for member in members:
            old_to_new[member.track_id] = track.track_id
    for frame in frames:
        for entity in frame.entities:
            if entity.track_id in old_to_new:
                entity.track_id = old_to_new[entity.track_id]
    return merged_tracks


def assign_parent_tracks(frames: list[FrameGraph], tracks: list[EntityTrack]):
    from collections import Counter

    votes: dict[str, Counter] = defaultdict(Counter)
    by_id = {track.track_id: track for track in tracks}
    for frame in frames:
        index_to_track = {entity.local_index: entity.track_id for entity in frame.entities}
        name_to_index = {entity.local_name: entity.local_index for entity in frame.entities}
        for entity in frame.entities:
            if not entity.track_id or not entity.parent_local_name:
                continue
            parent_index = name_to_index.get(entity.parent_local_name)
            if parent_index is None:
                continue
            parent_track = index_to_track.get(parent_index)
            if parent_track and parent_track != entity.track_id:
                votes[entity.track_id][parent_track] += 1
    for track_id, counter in votes.items():
        if counter and track_id in by_id:
            by_id[track_id].parent_track_id = counter.most_common(1)[0][0]


def assign_relation_tracks(frames: list[FrameGraph]):
    for frame in frames:
        for relation in frame.relations:
            relation.subject_track_id = frame.entities[relation.subject_index].track_id
            relation.object_track_id = frame.entities[relation.object_index].track_id
