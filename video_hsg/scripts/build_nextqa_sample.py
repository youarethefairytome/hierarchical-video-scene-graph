"""从 NExT-QA val 公开标注中按题型分层抽取 300 道题，生成配置 configs/nextqa_val_sample300.json。

数据来源：
  https://github.com/doc-doc/NExT-QA  dataset/nextqa/val.csv
  （项目内保存为 data/nextqa/val.csv，共 570 个视频、4996 道题）

只保留本地 HSGG 场景图帧数 >= min_frames 的视频（默认 10 帧），保证每段视频有足够的图覆盖；
按 8 个题型（CW/TN/CH/TC/DO/DL/DC/TP）分层，配额按题量比例用最大余数法分配，seed 固定。
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TAR = ROOT.parent / "HSGG_NEXTQA_JSON" / "hsgg_every30_outputs.tar.gz"
FRAME_PATTERN = re.compile(
    r"hsgg_every30_(?:first|second)_half_default_hsgg/(\d+)_(\d+)/frame_scene_graphs/frame_(\d+)_([0-9.]+)s\.json")
TYPE_ORDER = ["CW", "TN", "CH", "TC", "DO", "DL", "DC", "TP"]


def frame_index(tar_path: Path) -> dict[str, list[dict]]:
    index: dict[str, list[dict]] = defaultdict(list)
    with tarfile.open(tar_path, "r:gz") as archive:
        for name in archive.getnames():
            match = FRAME_PATTERN.fullmatch(name)
            if match:
                index[match.group(2)].append({"source_frame": int(match.group(3)), "seconds": float(match.group(4))})
    for frames in index.values():
        frames.sort(key=lambda item: item["source_frame"])
    return index


def quotas(counts: dict[str, int], total: int) -> dict[str, int]:
    population = sum(counts.values())
    exact = {key: total * counts[key] / population for key in TYPE_ORDER}
    result = {key: int(exact[key]) for key in TYPE_ORDER}
    remainder = total - sum(result.values())
    ranking = sorted(TYPE_ORDER, key=lambda key: (exact[key] - result[key], counts[key]), reverse=True)
    for key in ranking[:remainder]:
        result[key] += 1
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--val", type=Path, default=ROOT / "data" / "nextqa" / "val.csv")
    parser.add_argument("--tar", type=Path, default=TAR)
    parser.add_argument("--out", type=Path, default=ROOT / "configs" / "nextqa_val_sample300.json")
    parser.add_argument("--size", type=int, default=300)
    parser.add_argument("--min-frames", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20261221)
    args = parser.parse_args()

    index = frame_index(args.tar)
    with args.val.open(encoding="utf-8") as handle:
        raw_rows = list(csv.DictReader(handle))
    grouped: dict[str, list[dict]] = defaultdict(list)
    meta = {}
    for row in raw_rows:
        video = row["video"]
        frames = index.get(video, [])
        if len(frames) < args.min_frames:
            continue
        meta.setdefault(video, {"width": int(row["width"]), "height": int(row["height"]),
                                "frame_count": int(row["frame_count"])})
        grouped[row["type"]].append(row)
    counts = {key: len(grouped[key]) for key in TYPE_ORDER if grouped[key]}
    allocation = quotas(counts, args.size)
    rng = random.Random(args.seed)
    sampled = []
    for type_code in TYPE_ORDER:
        pool = sorted(grouped.get(type_code, []), key=lambda row: (row["video"], int(row["qid"])))
        chosen = rng.sample(pool, allocation[type_code])
        chosen.sort(key=lambda row: (row["video"], int(row["qid"])))
        for row in chosen:
            options = [row[f"a{index_}"] for index_ in range(5)]
            answer_index = int(row["answer"])
            sampled.append({
                "id": f"{row['video']}_{row['qid']}",
                "video": row["video"],
                "qid": row["qid"],
                "type": row["type"],
                "question": row["question"],
                "options": options,
                "answer_index": answer_index,
                "answer_letter": "ABCDE"[answer_index],
                "answer_text": options[answer_index],
                "width": meta[row["video"]]["width"],
                "height": meta[row["video"]]["height"],
                "frame_count": meta[row["video"]]["frame_count"],
                "graph_frames": len(index[row["video"]]),
            })
    sampled.sort(key=lambda item: (TYPE_ORDER.index(item["type"]), item["video"], int(item["qid"])))
    config = {
        "dataset": "NExT-QA",
        "variant": "val",
        "source_url": "https://github.com/doc-doc/NExT-QA/blob/main/dataset/nextqa/val.csv",
        "val_rows": len(raw_rows),
        "val_videos": len({row["video"] for row in raw_rows}),
        "min_frames": args.min_frames,
        "usable_videos": len(meta),
        "usable_questions": sum(counts.values()),
        "usable_type_counts": counts,
        "sample_size": len(sampled),
        "seed": args.seed,
        "strategy": f"按 8 个题型分层随机抽样，配额按各题型题量比例用最大余数法分配；仅保留本地 HSGG 帧数 >= {args.min_frames} 的视频",
        "type_counts": dict(Counter(item["type"] for item in sampled)),
        "scene_count": len({item["video"] for item in sampled}),
        "questions": sampled,
    }
    args.out.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    print("usable_videos", len(meta), "usable_questions", sum(counts.values()), "usable_types", counts)
    print("allocation", allocation, "sampled", len(sampled), "scenes", config["scene_count"])
    print("sample type counts", config["type_counts"])


if __name__ == "__main__":
    main()
