"""批量下载 NExT-QA val 全部原始视频（570 个）到 data/nextqa/videos。

下载源：https://huggingface.co/datasets/shuzhig/nextgqa/resolve/main/videos/{video_id}.mp4
支持断点续传（已存在且可被 OpenCV 打开的视频跳过）、代理槽轮换重试、部分文件校验，
并把每个视频的大小、分辨率、帧数与使用的代理记录到 data/nextqa/download_manifest.json。

用法：
    python scripts/download_nextqa_videos.py
    python scripts/download_nextqa_videos.py --workers 8 --proxies 18009,18007,18010
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE_URL = "https://huggingface.co/datasets/shuzhig/nextgqa/resolve/main/videos/{video_id}.mp4"
DEFAULT_PROXIES = ["18009", "18007", "18010", "18011", "18012", "18013", "18014", "18008", "7890"]


def _video_ok(path: Path) -> dict | None:
    """用 OpenCV 验证 mp4 可打开，返回帧数/宽高。"""
    try:
        import cv2
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            return None
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        cap.release()
        if frames <= 0 or width <= 0 or height <= 0:
            return None
        return {"frames": frames, "width": width, "height": height, "fps": round(fps, 3)}
    except Exception:  # noqa: BLE001
        return None


def _download_one(video_id: str, dest: Path, proxies: list[str], max_attempts: int) -> dict:
    target = dest / f"{video_id}.mp4"
    existing = _video_ok(target) if target.is_file() and target.stat().st_size > 1024 else None
    if existing:
        return {"video_id": video_id, "status": "existing", "size": target.stat().st_size, "proxy": "", **existing}
    tmp = dest / f"{video_id}.mp4.part"
    url = BASE_URL.format(video_id=video_id)
    errors = []
    for attempt in range(max_attempts):
        proxy = proxies[attempt % len(proxies)]
        if tmp.exists():
            tmp.unlink()
        command = [
            "curl.exe", "-sS", "-L", "--fail", "--connect-timeout", "20", "--max-time", "360",
            "-x", f"http://127.0.0.1:{proxy}", "-o", str(tmp), url,
        ]
        started = time.perf_counter()
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=380)
        except subprocess.TimeoutExpired:
            errors.append(f"{proxy}:timeout")
            continue
        if result.returncode != 0 or not tmp.is_file() or tmp.stat().st_size < 1024:
            errors.append(f"{proxy}:rc={result.returncode}:{result.stderr.strip()[:120]}")
            continue
        info = _video_ok(tmp)
        if not info:
            errors.append(f"{proxy}:cv2-open-failed")
            continue
        tmp.replace(target)
        elapsed = round(time.perf_counter() - started, 2)
        return {"video_id": video_id, "status": "downloaded", "size": target.stat().st_size,
                "proxy": proxy, "elapsed": elapsed, **info}
    return {"video_id": video_id, "status": "failed", "size": tmp.stat().st_size if tmp.exists() else 0,
            "proxy": "", "error": "; ".join(errors[-4:])}


def main() -> None:
    parser = argparse.ArgumentParser(description="下载 NExT-QA val 全部原始视频")
    parser.add_argument("--val", type=Path, default=ROOT / "data" / "nextqa" / "val.csv")
    parser.add_argument("--dest", type=Path, default=ROOT / "data" / "nextqa" / "videos")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data" / "nextqa" / "download_manifest.json")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--proxies", default=",".join(DEFAULT_PROXIES))
    parser.add_argument("--max-attempts", type=int, default=6)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:  # noqa: BLE001
                pass
    with args.val.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    video_ids = sorted({row["video"] for row in rows})
    if args.limit > 0:
        video_ids = video_ids[: args.limit]
    proxies = [p.strip() for p in args.proxies.split(",") if p.strip()]
    args.dest.mkdir(parents=True, exist_ok=True)
    manifest = {}
    if args.manifest.is_file():
        try:
            manifest = json.loads(args.manifest.read_text(encoding="utf-8")).get("videos", {})
        except ValueError:
            manifest = {}
    lock = threading.Lock()
    started_all = time.perf_counter()
    print(f"[start] videos={len(video_ids)} workers={args.workers} proxies={len(proxies)} dest={args.dest}", flush=True)

    def persist():
        payload = {"source": "https://huggingface.co/datasets/shuzhig/nextgqa",
                   "url_template": BASE_URL, "video_count": len(video_ids),
                   "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "videos": manifest}
        args.manifest.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")

    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_download_one, vid, args.dest, proxies, args.max_attempts): vid for vid in video_ids}
        for future in as_completed(futures):
            record = future.result()
            with lock:
                manifest[record["video_id"]] = record
                done += 1
                if done % 10 == 0 or done == len(video_ids) or record["status"] == "failed":
                    persist()
            status = record["status"]
            if status == "failed":
                print(f"[{done}/{len(video_ids)}] {record['video_id']} FAILED {record.get('error', '')[:200]}", flush=True)
            elif status == "downloaded":
                if done % 5 == 0 or done == len(video_ids):
                    print(f"[{done}/{len(video_ids)}] {record['video_id']} size={record['size'] / 1e6:.1f}MB "
                          f"frames={record.get('frames')} proxy={record['proxy']} elapsed={record.get('elapsed')}s", flush=True)
    persist()
    ok = sum(1 for record in manifest.values() if record["status"] in ("downloaded", "existing"))
    failed = [record for record in manifest.values() if record["status"] == "failed"]
    total_mb = sum(record.get("size", 0) for record in manifest.values()) / 1e6
    print(f"[done] ok={ok}/{len(video_ids)} failed={len(failed)} total={total_mb:.1f}MB "
          f"elapsed={round(time.perf_counter() - started_all, 1)}s", flush=True)
    for record in failed:
        print(f"  FAILED {record['video_id']} {record.get('error', '')[:200]}", flush=True)


if __name__ == "__main__":
    main()
