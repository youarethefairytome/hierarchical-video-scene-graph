"""只重算「算法比较」并回填 scene_bundle.json / algorithm_comparison.json / summary.json。

不重建消融、时间关系、Neo4j 等无关产物；主轨迹（默认 Hungarian）保持不变。
用法（venv 已激活，项目根目录）：
    python scripts/regenerate_algorithm_comparison.py
可选 --scene 指定含 frame_scene_graphs 的原始 HSGG 目录。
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
from video_hsg.pipeline import _algorithm_comparison_text, _run_algorithm_comparison


def main():
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="重算算法比较并回填 bundle")
    parser.add_argument(
        "--scene", type=Path,
        default=ROOT.parent / "计算机图形学" / "HSGG_NAVQA_JSON" / "hsgg_navqa_seq0_every10_full",
    )
    parser.add_argument(
        "--out", type=Path, default=ROOT / "processed" / "navqa_seq0",
    )
    args = parser.parse_args()

    config = load_config()
    frames, _warnings, _mismatches = load_frames(args.scene.resolve(), config)
    print(f"loaded frames={len(frames)} detections={sum(len(f.entities) for f in frames)}", flush=True)

    rows = _run_algorithm_comparison(frames, config["tracking"])
    text = _algorithm_comparison_text(rows)

    bundle_path = args.out / "scene_bundle.json"
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    bundle["algorithm_comparison"] = rows
    bundle.setdefault("summary", {})["algorithm_comparison_text"] = text

    bundle_path.write_text(json.dumps(bundle, ensure_ascii=False), encoding="utf-8")
    (args.out / "algorithm_comparison.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out / "summary.json").write_text(
        json.dumps({"meta": bundle.get("meta", {}), "summary": bundle["summary"]}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    columns = ["algorithm", "detection_count", "observations", "tracks", "confirmed",
               "mean_length", "singleton_ratio", "accepted_matches",
               "link_disagreements", "link_disagreement_percent", "runtime_median_seconds"]
    print("\t".join(columns), flush=True)
    for row in rows:
        print("\t".join(str(row.get(c, "")) for c in columns), flush=True)
    print("\n回填完成:", bundle_path, flush=True)


if __name__ == "__main__":
    main()