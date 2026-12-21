"""为 OpenEQA 抽样题涉及到的场景构建四种关联算法的场景图包缓存。

读取 configs/openeqa_public_sample300.json，定位 HSGG_OPENEQA_JSON 解压后的场景目录，
对每个场景分别用 hungarian / greedy / min_cost_flow_global / kalman_reid 构建完整
场景图（轨迹、时间关系、事件、Clip），缓存到 processed/openeqa/<scene>/<strategy>/scene_bundle.json。

不重新运行 HSGG 单帧识别，只读取已有 frame_scene_graphs JSON。

用法：
    python scripts/prepare_openeqa_bundles.py
    python scripts/prepare_openeqa_bundles.py --rebuild
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from video_hsg.config import load_config
from video_hsg.pipeline import build_scene

OPENEQA_ROOT = ROOT.parent / "HSGG_OPENEQA_JSON"
CACHE_ROOT = ROOT / "processed" / "openeqa"
STRATEGIES = ("hungarian", "greedy", "min_cost_flow_global", "kalman_reid")
DATASET_IMAGE = {"hm3d-v0": (1920, 1080), "scannet-v0": (1296, 968)}
FPS = 30.0


def scene_index(root: Path) -> dict[str, Path]:
    index = {}
    for folder in root.rglob("frame_scene_graphs"):
        scene_dir = folder.parent
        parts = scene_dir.parts
        for i, part in enumerate(parts[:-1]):
            if part in DATASET_IMAGE:
                index[f"{part}/{parts[i + 1]}"] = scene_dir
                break
    return index


def scene_video(episode: str, scene_dir: Path) -> dict:
    files = sorted((scene_dir / "frame_scene_graphs").glob("*.json"))
    sources = []
    for file in files:
        match = re.fullmatch(r"(\d+)-rgb", file.stem)
        if match:
            sources.append(int(match.group(1)))
    width, height = DATASET_IMAGE[episode.split("/", 1)[0]]
    max_source = max(sources) if sources else len(files) * 2
    return {
        "id": episode,
        "title": episode,
        "duration": round(max_source / FPS, 3),
        "fps": FPS,
        "frames": len(files),
        "graph_frame_mapping": "source_frame",
        "sha256": hashlib.sha256(episode.encode("utf-8")).hexdigest(),
        "width": width,
        "height": height,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="构建 OpenEQA 抽样场景的四算法场景图缓存")
    parser.add_argument("--questions", type=Path, default=ROOT / "configs" / "openeqa_public_sample300.json")
    parser.add_argument("--root", type=Path, default=OPENEQA_ROOT)
    parser.add_argument("--cache", type=Path, default=CACHE_ROOT)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:  # noqa: BLE001
                pass
    sample = json.loads(args.questions.read_text(encoding="utf-8"))
    episodes = sorted({q["episode_history"] for q in sample["questions"]})
    index = scene_index(args.root)
    missing = [episode for episode in episodes if episode not in index]
    if missing:
        raise SystemExit(f"缺少 {len(missing)} 个场景目录，例如: {missing[:3]}")
    print(f"episodes={len(episodes)} found={len(index)} cache={args.cache}", flush=True)
    started = time.perf_counter()
    built_scenes = 0
    built_bundles = 0
    for episode in episodes:
        scene_dir = index[episode]
        video = scene_video(episode, scene_dir)
        safe = episode.replace("/", "__")
        folder = args.cache / safe
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "video.json").write_text(json.dumps(video, ensure_ascii=False, indent=2), encoding="utf-8")
        needed = [s for s in STRATEGIES if args.rebuild or not (folder / s / "scene_bundle.json").is_file()]
        if not needed:
            continue
        built_scenes += 1
        for strategy in needed:
            config = load_config()
            config["paths"]["scene_dir"] = str(scene_dir)
            config["image"] = {"width": video["width"], "height": video["height"]}
            config["paths"]["output_dir"] = str(folder / strategy)
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                bundle = build_scene(config, ablation=False, write=False, strategy=strategy)
            bundle.setdefault("meta", {})["episode_history"] = episode
            bundle["meta"]["video_id"] = episode
            target = folder / strategy / "scene_bundle.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(bundle, ensure_ascii=False), encoding="utf-8")
            built_bundles += 1
        summary = bundle.get("summary", {})
        print(f"[{built_scenes}/{len(episodes)}] {episode} frames={video['frames']} tracks={summary.get('tracks')} "
              f"rels={summary.get('relation_count')} events={summary.get('event_count')} clips={summary.get('clip_count')}",
              flush=True)
    print(f"done scenes_built={built_scenes} bundles_built={built_bundles} "
          f"elapsed={round(time.perf_counter() - started, 1)}s", flush=True)


if __name__ == "__main__":
    main()
