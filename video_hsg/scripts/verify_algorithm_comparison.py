"""复核「算法比较」表：用原始 HSGG 帧重跑四种关联策略，逐项对比 algorithm_comparison.json。

用法（项目根目录 venv 已激活）：
    python scripts/verify_algorithm_comparison.py
可选 --scene / --saved 指定数据目录与待核对的结果文件。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from video_hsg.config import load_config
from video_hsg.io.reader import load_frames
from video_hsg.pipeline import ASSOCIATION_METHODS, _association_links, _metrics
from video_hsg.tracking.tracker import track_frames

FIELDS = (
    "tracks",
    "confirmed",
    "mean_length",
    "median_length",
    "max_length",
    "singleton_ratio",
    "observations",
    "accepted_matches",
    "mean_iou",
    "mean_center",
    "mean_size",
    "mean_label",
    "mean_attribute",
    "mean_hierarchy",
    "mean_relation",
    "mean_total",
    "link_disagreements",
    "link_disagreement_percent",
)


def main():
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="复核算法比较表")
    parser.add_argument(
        "--scene",
        type=Path,
        default=ROOT.parent / "计算机图形学" / "HSGG_NAVQA_JSON" / "hsgg_navqa_seq0_every10_full",
    )
    parser.add_argument(
        "--saved",
        type=Path,
        default=ROOT / "processed" / "navqa_seq0" / "algorithm_comparison.json",
    )
    args = parser.parse_args()

    config = load_config()
    cfg = config["tracking"]
    frames, warnings, name_mismatches = load_frames(args.scene.resolve(), config)
    detections = sum(len(frame.entities) for frame in frames)
    scores = [entity.score for frame in frames for entity in frame.entities]
    low_th = float(cfg["low_score_threshold"])
    init_th = float(cfg["init_score_threshold"])
    ignored = sum(1 for score in scores if score < low_th)
    match_only = sum(1 for score in scores if low_th <= score < init_th)
    print(f"frames={len(frames)} detections={detections} warnings={len(warnings)} name_mismatches={name_mismatches}")
    print(f"score < {low_th}: {ignored} 个检测完全不参与跟踪")
    print(f"{low_th} <= score < {init_th}: {match_only} 个检测只用于找回已有轨迹，不能新建轨迹")
    print(f"score >= {init_th}: {detections - ignored - match_only} 个检测可新建轨迹")

    saved_rows = json.loads(args.saved.read_text(encoding="utf-8"))
    saved = {row["strategy"]: row for row in saved_rows}
    for strategy, ref in saved.items():
        assert ref["observations"] == ref["tracks"] + ref["accepted_matches"], (
            f"{strategy}: observations != tracks + accepted_matches"
        )
    print("存档内部一致性: observations == tracks + accepted_matches 全部成立")

    baseline_links = None
    all_ok = True
    for label, strategy in ASSOCIATION_METHODS:
        tracks, stats = track_frames(frames, cfg, strategy=strategy)
        row = _metrics(tracks, stats)
        links = _association_links(tracks)
        if strategy == "hungarian":
            baseline_links = links
        union = baseline_links | links
        differences = baseline_links.symmetric_difference(links)
        row["link_disagreements"] = len(differences)
        row["link_disagreement_percent"] = round(len(differences) / len(union) * 100, 1) if union else 0.0
        ref = saved.get(strategy, {})
        diffs = [f"{key}: 重算={row.get(key)} 存档={ref.get(key)}" for key in FIELDS if row.get(key) != ref.get(key)]
        all_ok = all_ok and not diffs
        status = "OK  " if not diffs else "DIFF"
        print(
            f"[{status}] {label}: tracks={row['tracks']} confirmed={row['confirmed']} "
            f"accepted={row['accepted_matches']} diff={row['link_disagreements']} ({row['link_disagreement_percent']}%)"
        )
        for item in diffs:
            print(f"       {item}")

    print("结论:", "重算结果与存档完全一致" if all_ok else "存在差异，见上方 DIFF 行")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()