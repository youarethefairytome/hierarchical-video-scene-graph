"""在 NExT-QA 关键帧索引上做文本检索（标签/属性/关系词匹配）。

读取 data/nextqa/keyframe_index.json，对查询词按标签精确命中、标签部分命中、属性/关系文本命中加权打分，
返回 Top-K 关键帧的时间戳、源帧号、图片路径与标签。

用法：
    python scripts/search_nextqa_keyframes.py --query "man golf swing club" --top-k 5
    python scripts/search_nextqa_keyframes.py --video 2535384528 --query "golf" --top-k 3
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STOPWORDS = {"the", "a", "an", "is", "are", "was", "were", "of", "to", "in", "on", "at", "and", "or", "with",
             "what", "who", "where", "why", "how", "does", "do", "did", "this", "that", "for", "from", "by"}


def tokens(query: str) -> list[str]:
    return [token for token in re.findall(r"[a-z0-9]+", query.lower()) if token not in STOPWORDS and len(token) > 1]


def main() -> None:
    parser = argparse.ArgumentParser(description="NExT-QA 关键帧文本检索")
    parser.add_argument("--index", type=Path, default=ROOT / "data" / "nextqa" / "keyframe_index.json")
    parser.add_argument("--video", default="", help="只检索指定视频 ID；留空检索全部")
    parser.add_argument("--query", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:  # noqa: BLE001
                pass
    index = json.loads(args.index.read_text(encoding="utf-8"))
    terms = tokens(args.query)
    if not terms:
        raise SystemExit("查询词为空")
    scored = []
    for video_id, payload in index.get("videos", {}).items():
        if args.video and video_id != args.video:
            continue
        for keyframe in payload.get("keyframes", []):
            labels = [str(label).lower() for label in keyframe.get("labels", [])]
            text = str(keyframe.get("text", "")).lower()
            score = 0.0
            matched = set()
            for term in terms:
                if term in labels:
                    score += 3.0
                    matched.add(term)
                elif any(term in label for label in labels):
                    score += 2.0
                    matched.add(term)
                elif term in text:
                    score += 1.0
                    matched.add(term)
            if score > 0:
                scored.append((score, len(matched), video_id, keyframe))
    scored.sort(key=lambda item: (-item[0], -item[1], item[2], item[3].get("source_frame", 0)))
    print(f"query={args.query!r} terms={terms} hits={len(scored)} top={args.top_k}")
    for score, matched_count, video_id, keyframe in scored[: args.top_k]:
        labels = ", ".join(keyframe.get("labels", [])[:12])
        print(f"{video_id} frame={keyframe.get('frame_id')} source_frame={keyframe.get('source_frame')} "
              f"seconds={keyframe.get('seconds')} score={score:.1f} matched={matched_count} image={keyframe.get('image')}")
        print(f"    labels: {labels}")


if __name__ == "__main__":
    main()
