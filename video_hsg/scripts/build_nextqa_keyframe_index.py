"""为 NExT-QA val 抽样视频抽取 HSGG 采样帧对应的原始视频关键帧，并建立图文检索索引。

对 configs/nextqa_val_sample300.json 涉及到的 231 个视频：
1. 读取 processed/nextqa/<video_id>/hungarian/scene_bundle.json 的采样帧（source_frame、实体标签/属性/关系）；
2. 用 OpenCV 按源帧号从 data/nextqa/videos/<video_id>.mp4 抽取关键帧，保存为
   data/nextqa/keyframes/<video_id>/<source_frame>.jpg；
3. 写出每个视频的索引 data/nextqa/keyframe_index/<video_id>.json 与汇总
   data/nextqa/keyframe_index.json，记录时间戳、关键帧路径和文本标签，供文本检索/可视化使用。

用法：
    python scripts/build_nextqa_keyframe_index.py --workers 4
    python scripts/build_nextqa_keyframe_index.py --limit 3
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FRAME_PATTERN = re.compile(r"frame_(\d+)_([0-9.]+)s")


def _frame_text(frame: dict) -> tuple[list[str], str]:
    entities = frame.get("entities") or []
    labels = []
    parts = []
    for entity in entities:
        label = str(entity.get("canonical_label") or entity.get("local_name") or "").strip()
        if label:
            labels.append(label)
            parts.append(label)
        attributes = str(entity.get("attribute_text") or "").strip()
        if attributes:
            parts.append(attributes)
        parent = str(entity.get("parent_local_name") or "").strip()
        if parent:
            parts.append(parent)
        children = entity.get("child_local_names") or []
        if children:
            parts.append(" ".join(str(child) for child in children))
    relations = frame.get("relations") or []
    for relation in relations:
        if isinstance(relation, dict):
            predicate = str(relation.get("predicate") or "").strip()
            if predicate:
                parts.append(predicate)
    return sorted(set(labels)), " ; ".join(parts)


def process_video(video_id: str, args: argparse.Namespace, lock: threading.Lock) -> dict:
    bundle_path = args.cache / video_id / "hungarian" / "scene_bundle.json"
    video_path = args.videos / f"{video_id}.mp4"
    if not bundle_path.is_file():
        return {"video_id": video_id, "status": "missing_bundle"}
    if not video_path.is_file():
        return {"video_id": video_id, "status": "missing_video"}
    import cv2

    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    video_meta = json.loads((args.cache / video_id / "video.json").read_text(encoding="utf-8"))
    fps = float(video_meta.get("fps", 25.0))
    folder = args.out / video_id
    folder.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"video_id": video_id, "status": "open_failed"}
    actual_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    entries = []
    saved = 0
    skipped = 0
    for frame in bundle.get("frames", []):
        source_frame = int(frame.get("source_frame", 0))
        frame_id = frame.get("frame_id")
        image_path = folder / f"{source_frame:06d}.jpg"
        labels, text = _frame_text(frame)
        seconds = round(source_frame / fps, 3) if fps else float(frame.get("seconds", 0.0))
        if not image_path.is_file():
            cap.set(cv2.CAP_PROP_POS_FRAMES, source_frame)
            ok, image = cap.read()
            if not ok or image is None:
                skipped += 1
                continue
            # OpenCV 的 imwrite 在 Windows 非 ASCII 路径下可能静默失败，改用 imencode + 字节写入
            encoded_ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, args.quality])
            if not encoded_ok:
                skipped += 1
                continue
            image_path.write_bytes(encoded.tobytes())
            saved += 1
        entries.append({
            "frame_id": frame_id,
            "source_frame": source_frame,
            "seconds": seconds,
            "image": str(image_path.relative_to(ROOT)).replace("\\", "/"),
            "labels": labels,
            "text": text,
        })
    cap.release()
    payload = {
        "video_id": video_id,
        "source_video": str(video_path.relative_to(ROOT)).replace("\\", "/"),
        "fps": fps,
        "frame_count": actual_frames,
        "keyframes": entries,
    }
    target = args.index_dir / f"{video_id}.json"
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    with lock:
        print(f"[{video_id}] keyframes={len(entries)} saved={saved} skipped={skipped} frames={actual_frames}", flush=True)
    return {"video_id": video_id, "status": "ok", "keyframes": len(entries), "saved": saved}


def main() -> None:
    parser = argparse.ArgumentParser(description="抽取 NExT-QA 抽样视频关键帧并建立检索索引")
    parser.add_argument("--questions", type=Path, default=ROOT / "configs" / "nextqa_val_sample300.json")
    parser.add_argument("--videos", type=Path, default=ROOT / "data" / "nextqa" / "videos")
    parser.add_argument("--cache", type=Path, default=ROOT / "processed" / "nextqa")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "nextqa" / "keyframes")
    parser.add_argument("--index-dir", type=Path, default=ROOT / "data" / "nextqa" / "keyframe_index")
    parser.add_argument("--index", type=Path, default=ROOT / "data" / "nextqa" / "keyframe_index.json")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--quality", type=int, default=85)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:  # noqa: BLE001
                pass
    sample = json.loads(args.questions.read_text(encoding="utf-8"))
    video_ids = sorted({item["video"] for item in sample["questions"]})
    if args.limit > 0:
        video_ids = video_ids[: args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    args.index_dir.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    started = time.perf_counter()
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(process_video, video_id, args, lock): video_id for video_id in video_ids}
        for future in as_completed(futures):
            results.append(future.result())
    combined = {}
    for video_id in video_ids:
        path = args.index_dir / f"{video_id}.json"
        if path.is_file():
            combined[video_id] = json.loads(path.read_text(encoding="utf-8"))
    args.index.write_text(json.dumps({"video_count": len(combined), "keyframe_count": sum(len(v.get("keyframes", [])) for v in combined.values()),
                                      "videos": combined}, ensure_ascii=False), encoding="utf-8")
    ok = [item for item in results if item.get("status") == "ok"]
    failed = [item for item in results if item.get("status") != "ok"]
    print(f"done ok={len(ok)}/{len(video_ids)} failed={len(failed)} keyframes={sum(item.get('keyframes', 0) for item in ok)} "
          f"index={args.index} elapsed={round(time.perf_counter() - started, 1)}s", flush=True)
    for item in failed[:10]:
        print("  FAILED", item, flush=True)


if __name__ == "__main__":
    main()
