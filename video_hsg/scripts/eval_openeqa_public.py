"""OpenEQA 公开题库（按类别分层抽样 300 题）上的四算法场景图问答评测。

题目与官方答案来自公开数据集 OpenEQA v0（facebookresearch/open-eqa）：
  https://github.com/facebookresearch/open-eqa/blob/main/data/open-eqa-v0.json
  configs/openeqa_public_sample300.json（seed=20261221，按 7 个 category 分层配额抽样）

1. 用与 eval_qa_algorithms.py 相同的四种关联算法场景图包与问答流程回答 300 题 × 4 算法；
2. 按 OpenEQA 官方 LLM-Match 规则打分：官方 mmbench / mmbench-extra 提示词（1–5 分），
   最终归一化分数 = 100 * (clip(score, 1, 5) - 1) / 4；
3. 同时统计工具调用次数、get_frame 次数、LLM 调用次数、耗时、tokens、失败率，
   以及各 category、HM3D/ScanNet 的分数拆分。

用法（项目根目录）：
    python scripts/eval_openeqa_public.py --workers 20
    python scripts/eval_openeqa_public.py --limit 4 --workers 20   # 冒烟测试
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import threading
import time
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_qa_algorithms import (
    DEFAULT_STRATEGIES,
    STRATEGY_LABELS,
    TOOL_NAMES,
    _load_model_config,
    _mean,
    _percentile,
    _run_question,
)
from video_hsg.analysis import request_analysis
from video_hsg.graph_analysis import GraphTools

CACHE_ROOT = ROOT / "processed" / "openeqa"

# 与官方 open-eqa prompts/mmbench.txt 完全一致（1–5 分制）
MMBENCH_PROMPT = """You are an AI assistant who will help me to evaluate the response given the question and the correct answer.
To mark a response, you should output a single integer between 1 and 5 (including 1, 5).
5 means that the response perfectly matches the answer.
1 means that the response is completely different from the answer.

Example 1:
Question: Is it overcast?
Answer: no
Response: yes
Your mark: 1

Example 2:
Question: Who is standing at the table?
Answer: woman
Response: Jessica
Your mark: 3

Example 3:
Question: Are there drapes to the right of the bed?
Answer: yes
Response: yes
Your mark: 5

Your Turn:
Question: {question}
Answer: {answer}
Response: {prediction}
"""

# 与官方 open-eqa prompts/mmbench-extra.txt 完全一致（含 extra_answers 的题目使用）
MMBENCH_EXTRA_PROMPT = """You are an AI assistant who will help me to evaluate the response given the question, the correct answer, and extra answers that are also correct.
To mark a response, you should output a single integer between 1 and 5 (including 1, 5).
5 means that the response perfectly matches the answer or any of the extra answers.
1 means that the response is completely different from the answer and all of the extra answers.

Example 1:
Question: Is it overcast?
Answer: no
Extra Answers: ['doesn't look like it', 'no',' it's sunny']
Response: yes
Your mark: 1

Example 2:
Question: Who is standing at the table?
Answer: woman
Extra Answers: ['a woman', 'a lady', 'woman']
Response: Jessica
Your mark: 3

Example 3:
Question: Are there drapes to the right of the bed?
Answer: yes
Extra Answers: ['yes, there are drapes', 'yeah', 'the drapes are to the right of the king bed']
Response: yes
Your mark: 5

Your Turn:
Question: {question}
Answer: {answer}
Extra Answers: {extra_answers}
Response: {prediction}
"""


class _SceneStub:
    """只提供 GraphTools 需要的只读 bundle / video 接口。"""

    def __init__(self, bundle: dict, video: dict):
        self.session = SimpleNamespace(bundle=bundle)
        self.video = video
        self.has_graph = True


class BundleCache:
    """按 (episode, strategy) 懒加载场景图包，LRU 限制内存占用。"""

    def __init__(self, root: Path, max_items: int = 12):
        self.root = root
        self.max_items = max_items
        self._lock = threading.Lock()
        self._cache: OrderedDict[tuple[str, str], tuple[GraphTools, dict]] = OrderedDict()

    def path(self, episode: str, strategy: str) -> Path:
        return self.root / episode.replace("/", "__") / strategy / "scene_bundle.json"

    def video_path(self, episode: str) -> Path:
        return self.root / episode.replace("/", "__") / "video.json"

    def _load(self, episode: str, strategy: str) -> tuple[GraphTools, dict]:
        bundle_path = self.path(episode, strategy)
        if not bundle_path.is_file():
            raise FileNotFoundError(f"缺少场景图包缓存: {bundle_path}（请先运行 prepare_openeqa_bundles.py）")
        video = json.loads(self.video_path(episode).read_text(encoding="utf-8"))
        bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
        return GraphTools(_SceneStub(bundle, video)), video

    def get(self, episode: str, strategy: str) -> tuple[GraphTools, dict]:
        key = (episode, strategy)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
            item = self._load(episode, strategy)
            self._cache[key] = item
            while len(self._cache) > self.max_items:
                self._cache.popitem(last=False)
            return item


def _preprocess_prediction(answer: str) -> str:
    """与官方 evaluate-predictions.py 一致的预测预处理：截掉最后一个句号之后的内容。

    官方规则直接对英文句子末尾的 "." 使用 rfind；中文回答里的秒数/坐标小数（如 0.467 秒）
    也含 "."，直接套用会把回答截断在第一个小数处。这里只把位于句末的 ASCII 句号视为截断点：
    句号后面是空白或结尾，且不处在两个数字之间。中文句号“。”不参与截断。
    """
    if not answer:
        return ""
    end_idx = -1
    for index, char in enumerate(answer):
        if char != ".":
            continue
        prev_char = answer[index - 1] if index > 0 else ""
        next_char = answer[index + 1] if index + 1 < len(answer) else ""
        if prev_char.isdigit() and next_char.isdigit():
            continue
        if next_char and not next_char.isspace():
            continue
        end_idx = index
    if end_idx >= 0 and end_idx + 1 < len(answer):
        return answer[: end_idx + 1]
    return answer


def _parse_mark(text: str) -> int | None:
    """与官方 llm_match.parse_score 等价的解析，并兼容模型附带简短说明的输出。"""
    text = (text or "").strip()
    if text.isdigit():
        value = int(text)
        return value if 1 <= value <= 5 else None
    marker = "Your mark:"
    start = text.find(marker)
    if start >= 0:
        tail = text[start + len(marker):].strip()
        match = re.match(r"[1-5]\b", tail)
        if match:
            return int(match.group(0))
    numbers = re.findall(r"(?<![0-9])([1-5])(?![0-9])", text)
    if len(numbers) == 1:
        return int(numbers[0])
    return None


def _llm_match_score(item: dict, prediction: str, model_cfg: dict, state: dict) -> dict:
    """按官方 1–5 分 LLM-Match 规则打分；失败重试一次，仍失败记为 judge_error。"""
    extra = item.get("extra_answers") if isinstance(item.get("extra_answers"), list) else None
    template = MMBENCH_EXTRA_PROMPT if extra else MMBENCH_PROMPT
    prompt = template.format(
        question=item["question"],
        answer=item["answer"],
        prediction=prediction[:6000],
        extra_answers=extra,
    )
    last_error = ""
    for attempt in range(4):
        try:
            payload = {
                "model": model_cfg["model"],
                "stream": False,
                "temperature": 0,
                "messages": [{"role": "user", "content": prompt}],
            }
            response = request_analysis(model_cfg["endpoint"], model_cfg["key"], payload)
            with state["lock"]:
                state["judge_calls"] += 1
            content = response["choices"][0]["message"].get("content") or ""
            mark = _parse_mark(content)
            if mark is None:
                raise ValueError(f"无法从裁判输出解析 1–5 分: {content[:200]!r}")
            return {"score": mark, "raw_output": content[:200], "error": ""}
        except Exception as error:  # noqa: BLE001
            last_error = f"{type(error).__name__}: {error}"
            if attempt < 3:
                time.sleep(2.0 * (2 ** attempt))
    return {"score": 1, "raw_output": "", "error": last_error or "裁判失败"}


def _category_order(rows: list[dict]) -> list[str]:
    preferred = [
        "object localization", "object state recognition", "attribute recognition",
        "object recognition", "functional reasoning", "spatial understanding", "world knowledge",
    ]
    present = {row["category"] for row in rows}
    ordered = [c for c in preferred if c in present]
    ordered += sorted(present - set(ordered))
    return ordered


def _aggregate(records: list[dict]) -> dict:
    total = len(records)
    completed = [r for r in records if not r["error"]]
    scored = [r for r in records if r.get("score") is not None]
    marks = [r["score"] for r in scored]
    normalized = [100.0 * (min(5, max(1, m)) - 1) / 4 for m in marks]
    dist = Counter(marks)
    return {
        "total": total,
        "completed": len(completed),
        "failures": total - len(completed),
        "scored": len(scored),
        "judge_errors": sum(1 for r in records if (r.get("judge") or {}).get("error")),
        "normalized_score": round(statistics.fmean(normalized), 2) if normalized else None,
        "raw_mean_score": round(statistics.fmean(marks), 3) if marks else None,
        "good_rate": round(sum(1 for m in marks if m >= 4) / len(marks), 4) if marks else None,
        "exact_rate": round(sum(1 for m in marks if m == 5) / len(marks), 4) if marks else None,
        "score_distribution": {str(k): dist.get(k, 0) for k in (1, 2, 3, 4, 5)},
    }


def _summarize(strategy: str, records: list[dict], bundle_meta: dict, rows: list[dict]) -> dict:
    completed = [r for r in records if not r["error"]]
    counts = [r["tool_counts"] for r in completed]
    tool_name_avg = {name: round(_mean([c.get(name, 0) for c in counts]), 3) for name in TOOL_NAMES}
    overall = _aggregate(records)
    by_category = {}
    for category in _category_order(rows):
        subset = [r for r in records if r["category"] == category]
        by_category[category] = _aggregate(subset)
    by_dataset = {}
    for dataset in ("hm3d-v0", "scannet-v0"):
        subset = [r for r in records if r["episode"].startswith(dataset + "/")]
        if subset:
            by_dataset[dataset] = _aggregate(subset)
    return {
        "strategy": strategy,
        "label": STRATEGY_LABELS.get(strategy, strategy),
        "bundle": bundle_meta,
        **overall,
        "total_tool_calls": sum(r["tool_calls"] for r in completed),
        "avg_tool_calls": round(_mean([r["tool_calls"] for r in completed]), 3),
        "tool_name_avg": tool_name_avg,
        "total_get_frame_calls": sum(r["get_frame_calls"] for r in completed),
        "avg_get_frame_calls": round(_mean([r["get_frame_calls"] for r in completed]), 3),
        "get_frame_question_rate": round(sum(1 for r in completed if r["get_frame_calls"] > 0) / len(completed), 3)
        if completed else 0.0,
        "avg_llm_calls": round(_mean([r["llm_calls"] for r in completed]), 3),
        "total_llm_calls": sum(r["llm_calls"] for r in completed),
        "avg_tool_errors": round(_mean([r["tool_errors"] for r in completed]), 3),
        "invalid_tool_calls": sum(r["invalid_tool_calls"] for r in completed),
        "avg_latency_seconds": round(_mean([r["latency_seconds"] for r in completed]), 3),
        "median_latency_seconds": round(statistics.median([r["latency_seconds"] for r in completed]), 3)
        if completed else 0.0,
        "p95_latency_seconds": _percentile([r["latency_seconds"] for r in completed], 0.95),
        "avg_prompt_tokens": round(_mean([r["usage"].get("prompt_tokens", 0) for r in completed]), 1),
        "avg_completion_tokens": round(_mean([r["usage"].get("completion_tokens", 0) for r in completed]), 1),
        "avg_total_tokens": round(_mean([r["usage"].get("total_tokens", 0) for r in completed]), 1),
        "category_scores": by_category,
        "dataset_scores": by_dataset,
    }


def _write_report(out_dir: Path, summary: dict, rows: list[dict], runs: list[dict]) -> None:
    lines = []
    lines.append("# OpenEQA 公开题库（分层抽样 300 题）四算法场景图问答评测报告")
    lines.append("")
    lines.append(f"- 数据集：{summary['dataset']}（{summary['variant']}，source sha256 `{summary['source_sha256']}`）")
    lines.append(f"- 来源：{summary['source_url']}")
    lines.append(f"- 抽样：{summary['sampling']}（seed={summary['seed']}）；总题数 {summary['total_questions']}，抽样 {summary['question_count']} 题，覆盖 {summary['scene_count']} 个场景")
    lines.append(f"- 算法数：{summary['algorithm_count']}，并行：{summary['workers']}，每题最大检索轮数：{summary['search_rounds']}")
    lines.append(f"- 模型：`{summary['model']}`，生成时间：{summary['generated_at']}，总耗时：{summary['wall_seconds']} 秒（问答 {summary['qa_wall_seconds']} 秒，判分 {summary['judge_wall_seconds']} 秒）")
    lines.append(f"- 流程：{summary['protocol']}")
    lines.append(f"- 判分：{summary['scoring']}")
    lines.append("")
    lines.append("## 总分（OpenEQA 官方 LLM-Match，0–100）")
    lines.append("")
    lines.append("| 算法 | 完成/总数 | 归一化分数 | 原始均分 (1–5) | 好答案率 (≥4) | 完全匹配率 (=5) | 分数分布 1/2/3/4/5 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | --- |")
    for a in summary["algorithms"]:
        dist = a["score_distribution"]
        lines.append(
            f"| {a['label']} | {a['completed']}/{a['total']} | {a['normalized_score']} | {a['raw_mean_score']} | "
            f"{a['good_rate'] * 100:.1f}% | {a['exact_rate'] * 100:.1f}% | "
            f"{dist['1']}/{dist['2']}/{dist['3']}/{dist['4']}/{dist['5']} |"
        )
    lines.append("")
    lines.append("## 按类别（category）归一化分数")
    lines.append("")
    header = "| 类别 | 题数 | " + " | ".join(a["label"] for a in summary["algorithms"]) + " |"
    lines.append(header)
    lines.append("| --- | ---: | " + " | ".join("---:" for _ in summary["algorithms"]) + " |")
    for category in summary["categories"]:
        cells = []
        for a in summary["algorithms"]:
            value = a["category_scores"][category]["normalized_score"]
            cells.append("—" if value is None else f"{value:.1f}")
        lines.append(f"| {category} | {summary['category_counts'][category]} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("## 按数据源归一化分数")
    lines.append("")
    header = "| 数据源 | 题数 | " + " | ".join(a["label"] for a in summary["algorithms"]) + " |"
    lines.append(header)
    lines.append("| --- | ---: | " + " | ".join("---:" for _ in summary["algorithms"]) + " |")
    for dataset, count in summary["dataset_counts"].items():
        cells = []
        for a in summary["algorithms"]:
            value = a["dataset_scores"].get(dataset, {}).get("normalized_score")
            cells.append("—" if value is None else f"{value:.1f}")
        lines.append(f"| {dataset} | {count} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("## 工具与调用指标")
    lines.append("")
    lines.append("| 算法 | 平均工具调用 | search_graph | get_node | get_frame | graph_overview | 平均 get_frame | get_frame 总次数 | 含 get_frame 题占比 | 平均 LLM 调用 | 平均耗时 s | P95 耗时 s | 平均 tokens | 失败题数 | 裁判失败 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for a in summary["algorithms"]:
        avg = a["tool_name_avg"]
        lines.append(
            f"| {a['label']} | {a['avg_tool_calls']} | {avg['search_graph']} | {avg['get_node']} | {avg['get_frame']} | {avg['graph_overview']} | "
            f"{a['avg_get_frame_calls']} | {a['total_get_frame_calls']} | {a['get_frame_question_rate'] * 100:.0f}% | "
            f"{a['avg_llm_calls']} | {a['avg_latency_seconds']} | {a['p95_latency_seconds']} | {int(a['avg_total_tokens'])} | "
            f"{a['failures']} | {a['judge_errors']} |"
        )
    lines.append("")
    lines.append("## 分题结果（分数 1–5）")
    lines.append("")
    strategies = [a["strategy"] for a in summary["algorithms"]]
    lines.append("| 序号 | 类别 | 场景 | 问题 | " + " | ".join(a["label"] for a in summary["algorithms"]) + " |")
    lines.append("| ---: | --- | --- | --- | " + " | ".join("---:" for _ in strategies) + " |")
    by_key = {(r["strategy"], r["question_id"]): r for r in runs}
    for index, row in enumerate(rows, 1):
        cells = []
        for strategy in strategies:
            record = by_key.get((strategy, row["question_id"]))
            if record is None:
                cells.append("—")
            elif record["error"]:
                cells.append("运行失败")
            elif record.get("score") is None:
                cells.append("未判分")
            else:
                cells.append(str(record["score"]))
        question_short = row["question"].replace("|", "\\|")
        lines.append(f"| {index} | {row['category']} | {row['episode_history']} | {question_short} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("## 口径说明")
    lines.append("")
    for note in summary["notes"]:
        lines.append(f"- {note}")
    lines.append("")
    (out_dir / "qa_openeqa_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenEQA 公开题库（分层 300 题）的四算法场景图问答评测")
    parser.add_argument("--questions", type=Path, default=ROOT / "configs" / "openeqa_public_sample300.json")
    parser.add_argument("--model-config", type=Path, default=ROOT.parent / "config.toml")
    parser.add_argument("--strategies", nargs="+", default=list(DEFAULT_STRATEGIES), choices=list(STRATEGY_LABELS))
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--search-rounds", type=int, default=3)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--retries", type=int, default=3, help="瞬时接口错误（429/5xx/超时）的重试次数")
    parser.add_argument("--cache-items", type=int, default=12)
    parser.add_argument("--out", type=Path, default=ROOT / "processed" / "openeqa_public_sample300")
    parser.add_argument("--compact-out", type=Path, default=ROOT / "eval_results" / "openeqa_public_sample300_eval.json")
    parser.add_argument("--resume-raw", action="store_true", help="若已有回答问题明细则跳过问答阶段，只补判分")
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:  # noqa: BLE001
                pass

    source = json.loads(args.questions.read_text(encoding="utf-8"))
    rows = list(source["questions"])
    if args.limit > 0:
        rows = rows[: args.limit]
    model_cfg = _load_model_config(args.model_config)
    out_dir = args.out.resolve()
    raw_root = out_dir / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    for strategy in args.strategies:
        (raw_root / strategy).mkdir(parents=True, exist_ok=True)

    cache = BundleCache(CACHE_ROOT, args.cache_items)
    episodes = sorted({row["episode_history"] for row in rows})
    missing = [ep for ep in episodes for strategy in args.strategies if not cache.path(ep, strategy).is_file()]
    if missing:
        raise SystemExit(f"缺少 {len(missing)} 个场景图包缓存，例如: {missing[:3]}（请先运行 prepare_openeqa_bundles.py）")
    print(f"[ready] {len(rows)} 题 × {len(args.strategies)} 算法，{len(episodes)} 个场景，缓存已就绪", flush=True)

    # 任务按场景聚合排列，worker 以 FIFO 取任务，保证 BundleCache 命中率
    tasks = []
    rows_by_episode: dict[str, list[dict]] = {}
    for row in rows:
        rows_by_episode.setdefault(row["episode_history"], []).append(row)
    for episode in episodes:
        for strategy in args.strategies:
            for row in rows_by_episode[episode]:
                tasks.append((strategy, row))
    total_tasks = len(tasks)

    def task_runner(strategy: str, row: dict) -> dict:
        question = {
            "id": row["question_id"],
            "category": row["category"],
            "question": row["question"],
            "reference": row["answer"],
            "judge_note": "",
            "keyword_groups": None,
        }
        base_graph, video = cache.get(row["episode_history"], strategy)
        record = _run_question(strategy, question, base_graph, video, model_cfg, raw_root / strategy,
                               args.search_rounds, retries=args.retries)
        record["episode"] = row["episode_history"]
        return record

    started_judge = time.perf_counter()
    raw_results_path = out_dir / "qa_raw_results.json"
    runs: list[dict] | None = None
    previous_qa_wall = 0.0
    if args.resume_raw and raw_results_path.is_file():
        loaded = json.loads(raw_results_path.read_text(encoding="utf-8"))
        runs = loaded.get("runs") if isinstance(loaded, dict) else None
        if runs and len(runs) == total_tasks:
            print(f"[resume] 复用已有问答明细 {raw_results_path}（{len(runs)} 条）", flush=True)
            previous_qa_wall = float(loaded.get("qa_wall_seconds", 0.0) or 0.0)
            if previous_qa_wall <= 0.0 and (out_dir / "qa_public_results.json").is_file():
                try:
                    previous_summary = json.loads((out_dir / "qa_public_results.json").read_text(encoding="utf-8")).get("summary", {})
                    previous_qa_wall = float(previous_summary.get("qa_wall_seconds", 0.0) or 0.0)
                except (OSError, ValueError):
                    previous_qa_wall = 0.0
        else:
            runs = None
    qa_started = time.perf_counter()
    if runs is None:
        runs = []
        print(f"[run] {total_tasks} 个任务（{len(rows)} 题 × {len(args.strategies)} 算法），并发 {args.workers}", flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(task_runner, strategy, row): (strategy, row) for strategy, row in tasks}
            done = 0
            for future in as_completed(futures):
                strategy, row = futures[future]
                try:
                    record = future.result()
                except Exception as error:  # noqa: BLE001
                    record = {
                        "strategy": strategy, "strategy_label": STRATEGY_LABELS.get(strategy, strategy),
                        "question_id": row["question_id"], "category": row["category"], "question": row["question"],
                        "answer": "", "node_ids": [], "error": f"{type(error).__name__}: {error}",
                        "tool_counts": {}, "tool_calls": 0, "get_frame_calls": 0, "tool_errors": 0,
                        "invalid_tool_calls": 0, "tool_sequence": [], "llm_calls": 0, "latency_seconds": 0.0,
                        "usage": {}, "raw_file": "", "episode": row["episode_history"],
                    }
                runs.append(record)
                done += 1
                print(f"[{done}/{total_tasks}] {strategy} {record['question_id'][:8]} {row['category'][:18]} "
                      f"{'FAIL' if record['error'] else 'OK'} tools={record['tool_calls']} "
                      f"get_frame={record['get_frame_calls']} latency={record['latency_seconds']}s", flush=True)
        qa_wall = time.perf_counter() - qa_started
        raw_results_path.write_text(json.dumps({"questions": rows, "runs": runs, "qa_wall_seconds": round(qa_wall, 2)},
                                               ensure_ascii=False), encoding="utf-8")
        print(f"[run] 问答阶段完成，耗时 {qa_wall:.1f}s，已保存 {raw_results_path}", flush=True)
    else:
        qa_wall = previous_qa_wall

    row_map = {row["question_id"]: row for row in rows}

    # 判分阶段：逐条带缓存，支持断点续判
    scores_path = out_dir / "judge_scores.json"
    existing_scores = {}
    if scores_path.is_file():
        try:
            existing_scores = json.loads(scores_path.read_text(encoding="utf-8"))
        except ValueError:
            existing_scores = {}
    score_lock = threading.Lock()
    state = {"lock": threading.Lock(), "judge_calls": 0, "saved": len(existing_scores)}
    pending = [r for r in runs if f"{r['strategy']}::{r['question_id']}" not in existing_scores]
    print(f"[score] 开始按 OpenEQA 官方 LLM-Match 判分：总 {len(runs)} 条，待判 {len(pending)} 条，复用 {len(runs) - len(pending)} 条", flush=True)

    def judge_worker(record: dict) -> tuple[str, dict]:
        row = row_map[record["question_id"]]
        if record.get("error"):
            return f"{record['strategy']}::{record['question_id']}", {
                "strategy": record["strategy"], "question_id": record["question_id"],
                "score": 1, "raw_output": "", "error": "", "run_failed": True,
                "prediction": "", "reason": "问答运行失败，按最低分 1 计",
            }
        prediction = _preprocess_prediction(record.get("answer") or "")
        judged = _llm_match_score(row, prediction, model_cfg, state)
        return f"{record['strategy']}::{record['question_id']}", {
            "strategy": record["strategy"], "question_id": record["question_id"],
            **judged, "run_failed": False, "prediction": prediction, "reason": "",
        }

    judge_started = time.perf_counter()
    if pending:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(judge_worker, record): record for record in pending}
            done = 0
            for future in as_completed(futures):
                key, judged = future.result()
                with score_lock:
                    existing_scores[key] = judged
                    done += 1
                    if done % 25 == 0 or done == len(pending):
                        scores_path.write_text(json.dumps(existing_scores, ensure_ascii=False, indent=1), encoding="utf-8")
                        print(f"[score] {done}/{len(pending)} 判分完成（LLM 调用 {state['judge_calls']} 次）", flush=True)
    judge_wall = time.perf_counter() - judge_started

    for record in runs:
        key = f"{record['strategy']}::{record['question_id']}"
        judged = existing_scores.get(key) or {"score": None, "error": "未判分", "reason": "未判分"}
        record["score"] = judged.get("score")
        record["judge"] = {
            "raw_output": judged.get("raw_output", ""), "error": judged.get("error", ""),
            "run_failed": judged.get("run_failed", False), "reason": judged.get("reason", ""),
            "prediction": judged.get("prediction", ""),
        }

    order = {row["question_id"]: index for index, row in enumerate(rows)}
    runs.sort(key=lambda r: (args.strategies.index(r["strategy"]), order[r["question_id"]]))

    bundle_meta = {}
    for strategy in args.strategies:
        stats = {"scenes": len(episodes), "tracks_total": 0, "relations_total": 0, "events_total": 0, "clips_total": 0, "frames_total": 0}
        for episode in episodes:
            path = cache.path(episode, strategy)
            bundle = json.loads(path.read_text(encoding="utf-8"))
            summary = bundle.get("summary", {})
            stats["frames_total"] += summary.get("frame_count", 0) or 0
            stats["tracks_total"] += summary.get("tracks", 0) or 0
            stats["relations_total"] += summary.get("relation_count", 0) or 0
            stats["events_total"] += summary.get("event_count", 0) or 0
            stats["clips_total"] += summary.get("clip_count", 0) or 0
        bundle_meta[strategy] = stats

    algorithms = [
        _summarize(strategy, [r for r in runs if r["strategy"] == strategy], bundle_meta[strategy], rows)
        for strategy in args.strategies
    ]
    categories = _category_order(rows)
    category_counts = {c: sum(1 for row in rows if row["category"] == c) for c in categories}
    dataset_counts = dict(Counter(row["episode_history"].split("/", 1)[0] for row in rows))
    summary = {
        "dataset": source.get("dataset", "OpenEQA"),
        "variant": source.get("variant", ""),
        "source_url": source.get("source_url", ""),
        "source_sha256": source.get("source_sha256", ""),
        "sampling": source.get("strategy", ""),
        "seed": source.get("seed"),
        "total_questions": source.get("total_questions", 0),
        "scene_count": len(episodes),
        "model": model_cfg["model"],
        "endpoint": model_cfg["endpoint"],
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "workers": args.workers,
        "question_count": len(rows),
        "algorithm_count": len(args.strategies),
        "search_rounds": args.search_rounds,
        "wall_seconds": round(qa_wall + judge_wall, 2),
        "qa_wall_seconds": round(qa_wall, 2),
        "judge_wall_seconds": round(judge_wall, 2),
        "judge_calls": state["judge_calls"],
        "category_counts": category_counts,
        "dataset_counts": dataset_counts,
        "categories": categories,
        "protocol": (
            "沿用四算法场景图问答流程：同一模型 deepseek-v4.1-flash、temperature=0、每题新建 GraphTools 并从零检索、"
            "最多 3 轮检索（每轮最多 2 个有效工具调用）、最后无工具 JSON 回答（answer + node_ids）；"
            "统计工具调用时不计自动附加的初始 graph_overview 概览。"
        ),
        "scoring": (
            "按 OpenEQA 官方 LLM-Match 口径：有 extra_answers 的题使用官方 mmbench-extra 提示词，其余使用官方 mmbench 提示词，"
            "由同一模型裁判给出 1–5 分；预测按官方 evaluate-predictions.py 规则截掉最后一个句末句号之后的内容"
            "（只识别句末 ASCII 句号，避免把中文回答里的秒数/坐标小数误当句号截断）；"
            "最终归一化分数 = 100 * (clip(score,1,5)-1)/4，即 1 分=0、2 分=25、3 分=50、4 分=75、5 分=100。"
            "问答运行失败按最低分 1 计（0 分）。"
        ),
        "notes": [
            "题目、官方答案与 extra_answers 全部来自公开数据集 OpenEQA v0，未使用自造或改动后的题目/答案。",
            "样本为按 7 个 category 分层配额（按各类题量比例、最大余数法分配）随机抽取的 300 题（seed=20261221），覆盖 130 个场景（HM3D 99 题、ScanNet 201 题）。",
            "本评测的 LLM 裁判使用同一本地模型 deepseek-v4.1-flash、temperature=0（官方默认 gpt-4-1106-preview、temperature=0.2），因此分数只用于四种算法之间的相对比较。",
            "初始 graph_overview 工具调用不计入平均工具调用与 get_frame 次数；工具调用次数包含模型请求但被拒绝的调用（超出每轮 2 个上限或参数非法）。",
            "OpenEQA 原题面向第一视角视频/连续帧理解，本地场景图来自 HSGG 每 2 帧采样的单帧场景图，部分题目所需细节（小物体文字、房间连通性、远近方位）可能不在图节点中。",
            "tool/get_frame/LLM 调用/耗时/tokens 只在成功完成的问答上统计；归一化分数以全部 300 题为分母（运行失败按 0 分）。",
        ],
        "algorithms": algorithms,
    }
    _write_report(out_dir, summary, rows, runs)
    (out_dir / "qa_public_results.json").write_text(
        json.dumps({"summary": summary, "questions": rows, "runs": runs}, ensure_ascii=False, indent=2), encoding="utf-8")

    compact_path = args.compact_out.resolve()
    compact_path.parent.mkdir(parents=True, exist_ok=True)
    matrix = []
    for index, row in enumerate(rows, 1):
        per_strategy = {}
        for strategy in args.strategies:
            match = next((r for r in runs if r["strategy"] == strategy and r["question_id"] == row["question_id"]), None)
            if match is None:
                per_strategy[strategy] = None
                continue
            per_strategy[strategy] = {
                "score": match.get("score"),
                "normalized": None if match.get("score") is None else round(100.0 * (min(5, max(1, match["score"])) - 1) / 4, 1),
                "error": match.get("error", ""),
                "judge_error": (match.get("judge") or {}).get("error", ""),
                "answer": match.get("answer", ""),
                "tool_calls": match.get("tool_calls", 0),
                "get_frame_calls": match.get("get_frame_calls", 0),
            }
        matrix.append({
            "index": index, "id": row["question_id"], "category": row["category"],
            "episode": row["episode_history"], "question": row["question"],
            "answer": row["answer"], "extra_answers": row.get("extra_answers"),
            "results": per_strategy,
        })
    compact = {
        "summary": summary,
        "categories": categories,
        "category_counts": category_counts,
        "matrix": matrix,
    }
    compact_path.write_text(json.dumps(compact, ensure_ascii=False, indent=2), encoding="utf-8")

    print("", flush=True)
    print("算法\t完成\t归一化分\t原始均分\t≥4率\t=5率\t平均工具\tavg_get_frame\tavg_LLM\tavg耗时\ttokens\t失败\t裁判失败", flush=True)
    for a in algorithms:
        print(
            f"{a['label']}\t{a['completed']}/{a['total']}\t{a['normalized_score']}\t{a['raw_mean_score']}\t"
            f"{(a['good_rate'] or 0) * 100:.1f}%\t{(a['exact_rate'] or 0) * 100:.1f}%\t{a['avg_tool_calls']}\t"
            f"{a['avg_get_frame_calls']}\t{a['avg_llm_calls']}\t{a['avg_latency_seconds']}\t"
            f"{int(a['avg_total_tokens'])}\t{a['failures']}\t{a['judge_errors']}", flush=True)
    print("", flush=True)
    print(f"结果已保存: {out_dir / 'qa_public_results.json'}", flush=True)
    print(f"报告: {out_dir / 'qa_openeqa_report.md'}", flush=True)
    print(f"紧凑结果: {compact_path}", flush=True)


if __name__ == "__main__":
    main()
