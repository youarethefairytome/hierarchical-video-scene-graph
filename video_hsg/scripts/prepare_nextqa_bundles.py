"""为 NExT-QA val 抽样题涉及到的场景构建四种关联算法的场景图包缓存。

读取 configs/nextqa_val_sample300.json，定位 HSGG_NEXTQA_JSON 解压后的场景目录
（hsgg_every30_*_half_default_hsgg/<index>_<video_id>），对每个场景分别用
hungarian / greedy / min_cost_flow_global / kalman_reid 构建完整场景图
（轨迹、时间关系、事件、Clip），缓存到 processed/nextqa/<video_id>/<strategy>/scene_bundle.json。

NExT-QA 源视频 25fps，帧文件名 frame_000030_0001.200s.json 中的前一个数字是源帧号；
视频宽高与 frame_count 读取自 data/nextqa/val.csv。不重新运行 HSGG 单帧识别。

用法：
    python scripts/prepare_nextqa_bundles.py
    python scripts/prepare_nextqa_bundles.py --rebuild
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import io
import json
import re
import sys
import time
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from video_hsg.config import load_config
from video_hsg.pipeline import build_scene

NEXTQA_ROOT = ROOT.parent / "HSGG_NEXTQA_JSON"
CACHE_ROOT = ROOT / "processed" / "nextqa"
STRATEGIES = ("hungarian", "greedy", "min_cost_flow_global", "kalman_reid")
FPS = 25.0
FRAME_PATTERN = re.compile(r"frame_(\d+)_([0-9.]+)s")


def scene_index(root: Path) -> dict[str, Path]:
    index = {}
    for folder in root.rglob("frame_scene_graphs"):
        scene_dir = folder.parent
        match = re.fullmatch(r"(\d+)_(\d+)", scene_dir.name)
        if match:
            index[match.group(2)] = scene_dir
    return index


def video_meta(val_csv: Path) -> dict[str, dict]:
    with val_csv.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    meta = {}
    for row in rows:
        meta.setdefault(row["video"], {"width": int(row["width"]), "height": int(row["height"]),
                                       "frame_count": int(row["frame_count"])})
    return meta


def scene_video(video_id: str, scene_dir: Path, meta: dict) -> dict:
    files = sorted((scene_dir / "frame_scene_graphs").glob("*.json"))
    sources = []
    seconds = []
    ratios = []
    for file in files:
        match = FRAME_PATTERN.fullmatch(file.stem)
        if match:
            source_frame = int(match.group(1))
            timestamp = float(match.group(2))
            sources.append(source_frame)
            seconds.append(timestamp)
            if source_frame > 0 and timestamp > 0:
                ratios.append(source_frame / timestamp)
    # NExT-QA 各视频实际 fps 不同（例如 25 / 29.97），帧文件名里的秒数可用于反推真实 fps
    fps = round(median(ratios), 3) if ratios else FPS
    max_source = max(sources) if sources else len(files) * 30
    duration = round(max(seconds), 3) if seconds else round(max_source / fps, 3)
    width = meta.get(video_id, {}).get("width", 640)
    height = meta.get(video_id, {}).get("height", 480)
    return {
        "id": f"nextqa_{video_id}",
        "title": f"NExT-QA val {video_id}",
        "duration": duration,
        "fps": fps,
        "frames": len(files),
        "graph_frame_mapping": "source_frame",
        "sha256": hashlib.sha256(f"nextqa_{video_id}".encode("utf-8")).hexdigest(),
        "width": width,
        "height": height,
        "dataset": "NExT-QA",
        "video_id": video_id,
        "source_fps": fps,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="构建 NExT-QA val 抽样场景的四算法场景图缓存")
    parser.add_argument("--questions", type=Path, default=ROOT / "configs" / "nextqa_val_sample300.json")
    parser.add_argument("--val", type=Path, default=ROOT / "data" / "nextqa" / "val.csv")
    parser.add_argument("--root", type=Path, default=NEXTQA_ROOT)
    parser.add_argument("--cache", type=Path, default=CACHE_ROOT)
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--strategies", nargs="+", default=list(STRATEGIES), choices=list(STRATEGIES))
    parser.add_argument("--override", nargs="*", default=[], metavar="KEY=VALUE",
                        help="消融用 tracking 配置覆盖，例如 kalman_stitch_gap=0 kalman_stitch_context=false")
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:  # noqa: BLE001
                pass
    sample = json.loads(args.questions.read_text(encoding="utf-8"))
    video_ids = sorted({q["video"] for q in sample["questions"]})
    index = scene_index(args.root)
    meta = video_meta(args.val)
    missing = [video_id for video_id in video_ids if video_id not in index]
    if missing:
        raise SystemExit(f"缺少 {len(missing)} 个场景目录，例如: {missing[:3]}")
    print(f"videos={len(video_ids)} found={len(index)} cache={args.cache}", flush=True)
    started = time.perf_counter()
    built_scenes = 0
    built_bundles = 0
    for video_id in video_ids:
        scene_dir = index[video_id]
        video = scene_video(video_id, scene_dir, meta)
        folder = args.cache / video_id
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "video.json").write_text(json.dumps(video, ensure_ascii=False, indent=2), encoding="utf-8")
        needed = [s for s in args.strategies if args.rebuild or not (folder / s / "scene_bundle.json").is_file()]
        if not needed:
            continue
        built_scenes += 1
        for strategy in needed:
            config = load_config()
            for item in args.override:
                key, _, raw_value = item.partition("=")
                lowered = raw_value.strip().lower()
                if lowered in ("true", "false"):
                    value = lowered == "true"
                else:
                    try:
                        value = int(raw_value)
                    except ValueError:
                        try:
                            value = float(raw_value)
                        except ValueError:
                            value = raw_value
                config["tracking"][key.strip()] = value
            config["paths"]["scene_dir"] = str(scene_dir)
            config["image"] = {"width": video["width"], "height": video["height"]}
            config["paths"]["output_dir"] = str(folder / strategy)
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                bundle = build_scene(config, ablation=False, write=False, strategy=strategy)
            bundle.setdefault("meta", {})["video_id"] = video_id
            bundle["meta"]["dataset"] = "NExT-QA"
            bundle["meta"]["source_video_id"] = video_id
            target = folder / strategy / "scene_bundle.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(bundle, ensure_ascii=False), encoding="utf-8")
            built_bundles += 1
        summary = bundle.get("summary", {})
        print(f"[{built_scenes}/{len(video_ids)}] {video_id} frames={video['frames']} tracks={summary.get('tracks')} "
              f"rels={summary.get('relation_count')} events={summary.get('event_count')} clips={summary.get('clip_count')}",
              flush=True)
    print(f"done scenes_built={built_scenes} bundles_built={built_bundles} "
          f"elapsed={round(time.perf_counter() - started, 1)}s", flush=True)


if __name__ == "__main__":
    main()
