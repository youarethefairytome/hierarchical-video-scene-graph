"""Évalue les 4 stratégies d'association sur KITTI tracking (détections publiques Regionlets).

Protocole « given detections » :
  - détections publiques Regionlets (training/det_02), classes Car / Van / Pedestrian ;
  - confiance = sigmoid(marge SVM brute) ; seuils adaptés (les seuils HSGG ne s'appliquent
    pas aux marges SVM) : high=init=0.10, low=0.03, match_threshold conservé ;
  - le contexte hiérarchique/attributs/relations est absent (détections MOT standard) :
    on évalue donc le cœur d'association géométrie+label, pas la méthode hiérarchique complète ;
  - GT officiel (training/label_02) + seqmap généré ; évaluation TrackEval (HOTA/CLEAR/Identity).

Usage (venv activé, depuis video_hsg) :
    python scripts/eval_kitti_tracking.py
Options : --sequences 0000 0001 ...  --strategies hungarian ...  --high 0.1 --low 0.03
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes
import json
import math
import numpy as np
import shutil
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from video_hsg.config import load_config
from video_hsg.io.reader import make_local_names
from video_hsg.normalize.labels import canonical_label
from video_hsg.schemas import FrameEntity, FrameGraph
from video_hsg.tracking.tracker import ASSOCIATION_STRATEGIES, track_frames
from concurrent.futures import ProcessPoolExecutor, as_completed

KEEP_CLASSES = {"Car", "Van", "Pedestrian"}
STRATEGY_LABELS = {
    "hungarian": "Hungarian",
    "greedy": "Greedy",
    "min_cost_flow_global": "MCF-global",
    "kalman_reid": "Kalman+ReID",
}


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _scalar(v):
    """HOTA/DetA/AssA = vecteurs sur 19 seuils IoU -> moyenne ; IDF1/MOTA scalaires."""
    if v is None:
        return None
    a = np.asarray(v, dtype=np.float64)
    return float(a.mean()) if a.size else None


class _PMC(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.wintypes.DWORD), ("PageFaultCount", ctypes.wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _rss_bytes() -> int:
    pmc = _PMC()
    pmc.cb = ctypes.sizeof(_PMC)
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
    k32.K32GetProcessMemoryInfo.argtypes = [
        ctypes.wintypes.HANDLE, ctypes.POINTER(_PMC), ctypes.wintypes.DWORD
    ]
    handle = k32.GetCurrentProcess()
    ok = k32.K32GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb)
    return int(pmc.WorkingSetSize) if ok else 0


class MemSampler:
    """Échantillonne le working set du processus (overhead négligeable, vs tracemalloc ~19x)."""

    def __init__(self, interval: float = 0.02):
        self.interval = interval
        self.peak = 0
        self._stop = False
        self._thread = None

    def __enter__(self):
        self.peak = _rss_bytes()
        self._stop = False

        def run():
            while not self._stop:
                self.peak = max(self.peak, _rss_bytes())
                time.sleep(self.interval)

        self._thread = threading.Thread(target=run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop = True
        if self._thread:
            self._thread.join()


def load_seq(kitti_root: Path, seq: str):
    gt_file = kitti_root / "training" / "label_02" / f"{seq}.txt"
    det_file = kitti_root / "training" / "det_02" / f"{seq}.txt"
    gt_rows = [l.split() for l in gt_file.read_text().splitlines() if l.strip()]
    det_rows = [l.split() for l in det_file.read_text().splitlines() if l.strip()]
    num_frames = max([int(r[0]) for r in gt_rows] + [int(r[0]) for r in det_rows]) + 1
    width = math.ceil(max(float(r[8]) for r in det_rows)) + 1
    height = math.ceil(max(float(r[9]) for r in det_rows)) + 1

    by_frame: dict[int, list] = {t: [] for t in range(num_frames)}
    for r in det_rows:
        cls = r[2]
        if cls not in KEEP_CLASSES:
            continue
        t = int(r[0])
        by_frame[t].append((cls, [float(r[6]), float(r[7]), float(r[8]), float(r[9])], sigmoid(float(r[17]))))

    frames = []
    for t in range(num_frames):
        dets = by_frame[t]
        labels = [d[0] for d in dets]
        names = make_local_names(labels)
        entities = []
        for idx, (cls, bbox, conf) in enumerate(dets):
            entities.append(FrameEntity(
                frame_id=t, local_index=idx, local_name=names[idx], label=cls,
                canonical_label=canonical_label(cls), bbox=bbox, score=conf,
            ))
        frames.append(FrameGraph(
            frame_id=t, source_frame=t, key=f"{seq}_{t}", image_path="",
            width=width, height=height, entities=entities, relations=[],
        ))
    return frames, num_frames, gt_file


def export_tracks(tracks, path: Path):
    lines = []
    for track in tracks:
        tid = int(track.track_id.split("_")[1])
        cls = track.raw_label
        for obs in track.observations:
            l, t, r, b = obs.bbox
            lines.append(
                f"{obs.frame_id} {tid} {cls} 0 0 0 {l:.2f} {t:.2f} {r:.2f} {b:.2f} "
                f"-1 -1 -1 -1000 -1000 -1000 -10 {obs.score:.4f}"
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _run_job(payload):
    """Worker (processus séparé) : une séquence × une stratégie. Indépendant → parallélisable."""
    seq, strategy, kitti_root, trk_fol, high, low = payload
    frames, num_frames, _gt = load_seq(Path(kitti_root), seq)
    cfg = dict(load_config()["tracking"])
    cfg["high_score_threshold"] = high
    cfg["init_score_threshold"] = high
    cfg["low_score_threshold"] = low
    with MemSampler() as mem:
        t0 = time.perf_counter()
        tracks, _stats = track_frames(frames, cfg, strategy=strategy)
        dt = time.perf_counter() - t0
    export_tracks(tracks, Path(trk_fol) / strategy / "data" / f"{seq}.txt")
    return seq, strategy, dt, mem.peak / 1e6, num_frames


def main():
    for stream in (sys.stdout, sys.stderr):
        rc = getattr(stream, "reconfigure", None)
        if rc:
            rc(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser()
    parser.add_argument("--kitti-root", type=Path, default=ROOT / "data" / "kitti_tracking")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "kitti_tracking" / "trackeval")
    parser.add_argument("--sequences", nargs="*", default=None)
    parser.add_argument("--strategies", nargs="*", default=list(STRATEGY_LABELS))
    parser.add_argument("--high", type=float, default=0.10)
    parser.add_argument("--low", type=float, default=0.03)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    kitti_root = args.kitti_root
    gt_src = kitti_root / "training" / "label_02"
    seqs = args.sequences or sorted(p.stem for p in gt_src.glob("*.txt"))
    strategies = [s for s in args.strategies if s in ASSOCIATION_STRATEGIES]

    gt_fol = args.out / "gt" / "kitti" / "kitti_2d_box_train"
    trk_fol = args.out / "trackers" / "kitti" / "kitti_2d_box_train"
    (gt_fol / "label_02").mkdir(parents=True, exist_ok=True)

    for seq in seqs:
        shutil.copyfile(gt_src / f"{seq}.txt", gt_fol / "label_02" / f"{seq}.txt")

    timing = {s: {"seconds": 0.0, "peak_mb": 0.0} for s in strategies}
    seq_lengths = {}
    jobs = [(seq, s, str(kitti_root), str(trk_fol), args.high, args.low)
            for seq in seqs for s in strategies]
    done = 0
    wall0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(_run_job, j) for j in jobs]
        for fut in as_completed(futures):
            seq, strategy, dt, peak, num_frames = fut.result()
            seq_lengths[seq] = num_frames
            timing[strategy]["seconds"] += dt
            timing[strategy]["peak_mb"] = max(timing[strategy]["peak_mb"], peak)
            done += 1
            print(f"[{done}/{len(jobs)}] seq {seq} {strategy}: {dt:.2f}s peak={peak:.0f}MB", flush=True)
    wall = time.perf_counter() - wall0
    print(f"tracking wall time: {wall:.1f}s ({args.workers} workers)", flush=True)

    seqmap = gt_fol / "evaluate_tracking.seqmap.training"
    seqmap.write_text("".join(f"{s} 0 0 {seq_lengths[s]}\n" for s in seqs), encoding="utf-8")

    dataset_config = {
        "GT_FOLDER": str(gt_fol),
        "TRACKERS_FOLDER": str(trk_fol),
        "OUTPUT_FOLDER": str(args.out / "results"),
        "TRACKERS_TO_EVAL": strategies,
        "CLASSES_TO_EVAL": ["car", "pedestrian"],
        "SPLIT_TO_EVAL": "training",
        "TRACKER_SUB_FOLDER": "data",
        "PRINT_CONFIG": False,
    }
    eval_config = {
        "USE_PARALLEL": True, "NUM_PARALLEL_CORES": args.workers,
        "PRINT_RESULTS": False, "PRINT_CONFIG": False,
        "OUTPUT_SUMMARY": True, "OUTPUT_DETAILED": False, "PLOT_CURVES": False,
        "TIME_PROGRESS": False, "DISPLAY_LESS_PROGRESS": True,
    }
    import trackeval

    dataset = trackeval.datasets.Kitti2DBox(dataset_config)
    evaluator = trackeval.Evaluator(eval_config)
    metrics = [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(), trackeval.metrics.Identity()]
    out = evaluator.evaluate([dataset], metrics)
    if isinstance(out, tuple):
        out = out[0]
    res = out[dataset.get_name()]

    report = {"sequences": seqs, "timing": timing, "wall_seconds": wall, "results": {}}
    print("\n=== KITTI tracking (Regionlets public detections, sigmoid confidence) ===")
    header = f"{'strategy':<14}{'class':<12}{'HOTA':>8}{'DetA':>8}{'AssA':>8}{'IDF1':>8}{'MOTA':>8}{'sec':>9}{'peakMB':>9}"
    print(header)
    for strategy in strategies:
        report["results"][strategy] = {}
        node = res.get(strategy)
        if not node:
            print(f"{STRATEGY_LABELS[strategy]:<14} EVAL FAILED")
            continue
        for cls in ["car", "pedestrian"]:
            comb = node["COMBINED_SEQ"].get(cls, {})
            hota = comb.get("HOTA", {})
            clear = comb.get("CLEAR", {})
            ident = comb.get("Identity", {})
            row = {
                "HOTA": _scalar(hota.get("HOTA")), "DetA": _scalar(hota.get("DetA")),
                "AssA": _scalar(hota.get("AssA")),
                "IDF1": _scalar(ident.get("IDF1")), "MOTA": _scalar(clear.get("MOTA")),
            }
            report["results"][strategy][cls] = row
            fmt = lambda v: f"{v:8.2f}" if isinstance(v, (int, float)) else f"{'-':>8}"
            print(f"{STRATEGY_LABELS[strategy]:<14}{cls:<12}{fmt(row['HOTA'])}{fmt(row['DetA'])}"
                  f"{fmt(row['AssA'])}{fmt(row['IDF1'])}{fmt(row['MOTA'])}"
                  f"{timing[strategy]['seconds']:9.2f}{timing[strategy]['peak_mb']:9.1f}")

    report_path = args.out / "kitti_eval_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nreport: {report_path}")


if __name__ == "__main__":
    main()