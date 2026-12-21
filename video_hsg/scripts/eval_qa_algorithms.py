"""四种跨帧关联算法的场景图问答对比评测。

对同一份只读 HSGG 单帧图分别用 hungarian / greedy / min_cost_flow_global / kalman_reid
构建完整场景图包（轨迹、时间关系、事件、Clip），再用同一模型、同一问答流程、
同一套问题独立问答，并按指标汇总对比：准确度、工具调用次数、get_frame 次数、
LLM 调用次数、耗时与 token 消耗等。

模型与接口从工作区根目录的 config.toml 读取；不修改任何已有演示数据。

用法（项目根目录）：
    python scripts/eval_qa_algorithms.py                 # 四种算法 × 全部题目
    python scripts/eval_qa_algorithms.py --limit 4       # 冒烟测试
    python scripts/eval_qa_algorithms.py --workers 12    # 并发数（默认 12）
"""

from __future__ import annotations

import argparse
import copy
import json
import statistics
import sys
import threading
import time
import tomllib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from video_hsg.analysis import AnalysisWorkspace, endpoint_url, request_analysis
from video_hsg.config import load_config
from video_hsg.graph_analysis import TOOLS, GraphTools, run_graph_analysis
from video_hsg.pipeline import build_scene
from video_hsg.question_answering import (
    QA_FINAL_PROMPT,
    QA_SYSTEM_PROMPT,
    final_question_payload,
    parse_answer,
)

STRATEGY_LABELS = {
    "hungarian": "Hungarian + 层次上下文",
    "greedy": "Greedy Matching + 层次上下文",
    "min_cost_flow_global": "Min-Cost Flow 全局 + 层次上下文",
    "kalman_reid": "Kalman + ReID + Hungarian",
}
DEFAULT_STRATEGIES = ("hungarian", "greedy", "min_cost_flow_global", "kalman_reid")
TOOL_NAMES = ("search_graph", "get_node", "get_frame", "graph_overview")

JUDGE_SYSTEM_PROMPT = """你是严格的视频场景图问答评测裁判。你只根据提供的题目、参考答案和评分要点判断候选回答是否正确，不使用外部知识，也不猜测未提供的信息。
判定规则：
1. 候选回答在关键事实上与参考答案一致即判 correct=true，措辞、顺序、详略可以不同。
2. 数值或时间允许合理的四舍五入和“约”的表述（例如 8.38≈8.4、49–60 秒），但明显错误或缺少关键数值判 false。
3. 候选回答缺少关键要点、答非所问，或包含与参考答案矛盾的关键陈述，判 false。
4. 候选回答补充参考答案之外的细节，只要不与参考答案冲突，不因此扣分。
5. 忽略引用编号、Markdown、重复或冗余解释。
只输出一个 JSON 对象：{"correct": true 或 false, "reason": "简短中文理由"}，不要输出其他内容。"""


def _load_model_config(path: Path) -> dict:
    with path.open("rb") as handle:
        data = tomllib.load(handle)
    model = str(data.get("model") or "").strip()
    base_url = str(data.get("base_url") or "").strip()
    key = str(data.get("api_key") or "").strip()
    if not model or not base_url or not key:
        raise ValueError(f"模型配置不完整（需要 model / base_url / api_key）: {path}")
    return {"model": model, "endpoint": endpoint_url(base_url), "key": key, "raw": data}


def _ensure_strategy_bundle(strategy: str, rebuild: bool) -> Path:
    folder = ROOT / "processed" / "navqa_seq0" / "strategies" / strategy
    path = folder / "scene_bundle.json"
    if rebuild or not path.is_file():
        cfg = load_config()
        cfg["paths"]["output_dir"] = str(folder)
        print(f"[build] strategy={strategy} -> {folder}", flush=True)
        build_scene(cfg, ablation=False, write=True, strategy=strategy)
    return path


class _SceneStub:
    """只提供 GraphTools 需要的只读 bundle / video 接口。"""

    def __init__(self, bundle: dict, video: dict):
        self.session = SimpleNamespace(bundle=bundle)
        self.video = video
        self.has_graph = True


def _make_send(endpoint: str, key: str, state: dict):
    def send(_endpoint, _key, payload):
        state["llm_calls"] += 1
        body = dict(payload)
        body.setdefault("temperature", 0)
        return request_analysis(endpoint, key, body)

    return send


TRANSIENT_API_MARKERS = ("HTTP 429", "HTTP 500", "HTTP 502", "HTTP 503", "HTTP 504",
                         "接口连接失败或超时", "接口响应不是 JSON")


def _is_transient_error(message: str) -> bool:
    return any(marker in (message or "") for marker in TRANSIENT_API_MARKERS)


def _saved_trace(raw_file: Path) -> list:
    """读取失败请求已保存的图检索证据，供重试时直接复用。"""
    if not raw_file.is_file():
        return []
    try:
        raw = json.loads(raw_file.read_text(encoding="utf-8"))
    except ValueError:
        return []
    trace = raw.get("graph_trace") if isinstance(raw, dict) else None
    return trace if isinstance(trace, list) and len(trace) > 1 else []


def _run_question(strategy: str, question: dict, base_graph: GraphTools, video: dict,
                  model_cfg: dict, raw_dir: Path, search_rounds: int, retries: int = 0) -> dict:
    raw_file = raw_dir / f"{question['id']}.json"
    request = {
        "endpoint": model_cfg["endpoint"],
        "model": model_cfg["model"],
        "prompt": question["question"],
        "max_tokens": None,
        "search_rounds": search_rounds,
        "input_mode": "scene_graph_qa",
        "graph_sha256": base_graph.fingerprint,
        "qa_context": {},
        "qa_protocol": "graph-qa-v1",
        "system_prompt": QA_SYSTEM_PROMPT,
        "final_system_prompt": QA_FINAL_PROMPT,
        "tools": TOOLS,
    }
    state = {"llm_calls": 0}
    send = _make_send(model_cfg["endpoint"], model_cfg["key"], state)
    started = time.perf_counter()
    attempts = max(0, int(retries)) + 1
    error_message = ""
    for attempt in range(attempts):
        graph = copy.copy(base_graph)
        graph.seen = set()
        record = {
            "strategy": strategy,
            "strategy_label": STRATEGY_LABELS.get(strategy, strategy),
            "question_id": question["id"],
            "category": question.get("category", ""),
            "question": question["question"],
            "answer": "",
            "node_ids": [],
            "error": "",
            "tool_counts": {},
            "tool_calls": 0,
            "get_frame_calls": 0,
            "tool_errors": 0,
            "invalid_tool_calls": 0,
            "tool_sequence": [],
            "llm_calls": 0,
            "latency_seconds": 0.0,
            "usage": {},
            "raw_file": str(raw_file.relative_to(ROOT)),
        }
        resume = None
        if attempt > 0:
            saved = _saved_trace(raw_file)
            if saved:
                resume = {"trace": saved, "source": str(raw_file.relative_to(ROOT))}
        try:
            content, trace, usage = run_graph_analysis(
                graph, request, model_cfg["key"], send, raw_file,
                QA_SYSTEM_PROMPT, resume=resume, final_builder=final_question_payload, early_parser=parse_answer,
            )
            parsed = parse_answer(content)
            if any(node_id not in graph.seen for node_id in parsed["node_ids"]):
                raise ValueError("回答引用了未检索的节点")
            record["answer"] = parsed["answer"]
            record["node_ids"] = parsed["node_ids"]
            model_trace = [entry for entry in trace[1:] if isinstance(entry, dict)]
            counts = Counter()
            for entry in model_trace:
                name = str(entry.get("tool") or "unknown")
                counts[name] += 1
                if name not in TOOL_NAMES:
                    record["invalid_tool_calls"] += 1
                result = entry.get("result")
                if isinstance(result, dict) and result.get("error"):
                    record["tool_errors"] += 1
            record["tool_counts"] = dict(counts)
            record["tool_sequence"] = [str(entry.get("tool") or "unknown") for entry in model_trace]
            record["tool_calls"] = len(model_trace)
            record["get_frame_calls"] = counts.get("get_frame", 0)
            record["usage"] = {k: v for k, v in (usage or {}).items()
                               if isinstance(v, (int, float)) and not isinstance(v, bool)}
            record["llm_calls"] = state["llm_calls"]
            record["latency_seconds"] = round(time.perf_counter() - started, 3)
            return record
        except Exception as error:  # noqa: BLE001 - 单题失败记为失败样本，不中断整批评测
            error_message = f"{type(error).__name__}: {error}"
            if not _is_transient_error(error_message) or attempt + 1 >= attempts:
                record["error"] = error_message
                record["llm_calls"] = state["llm_calls"]
                record["latency_seconds"] = round(time.perf_counter() - started, 3)
                return record
            # 瞬时接口错误（429/5xx/超时）：退避后重试，优先复用已保存的检索证据
            time.sleep(min(30.0, 3.0 * (2 ** attempt)))
    record["error"] = error_message
    record["latency_seconds"] = round(time.perf_counter() - started, 3)
    return record


def _extract_json(text: str) -> dict:
    text = (text or "").strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    try:
        return json.loads(text)
    except ValueError:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            return json.loads(text[start:end + 1])
        raise


def _judge_record(record: dict, question: dict, model_cfg: dict, workers_state: dict) -> dict:
    if record["error"]:
        return {"correct": False, "reason": "问答运行失败，按错误计", "judge_error": ""}
    user_content = (
        f"题目：{question['question']}\n"
        f"参考答案：{question['reference']}\n"
        f"评分要点：{question.get('judge_note') or '关键事实与参考答案一致即可'}\n"
        f"候选回答：{record['answer'][:6000]}\n"
    )
    last_error = ""
    for attempt in range(2):
        try:
            payload = {
                "model": model_cfg["model"],
                "stream": False,
                "temperature": 0,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                ],
            }
            response = request_analysis(model_cfg["endpoint"], model_cfg["key"], payload)
            with workers_state["lock"]:
                workers_state["judge_calls"] += 1
            content = response["choices"][0]["message"].get("content") or ""
            parsed = _extract_json(content)
            if not isinstance(parsed.get("correct"), bool):
                raise ValueError("裁判未返回布尔 correct")
            return {"correct": parsed["correct"], "reason": str(parsed.get("reason") or ""),
                    "judge_error": ""}
        except Exception as error:  # noqa: BLE001
            last_error = f"{type(error).__name__}: {error}"
    return {"correct": False, "reason": "裁判调用失败，按错误计", "judge_error": last_error}


def _keyword_ok(answer: str, groups) -> bool | None:
    if not groups:
        return None
    text = (answer or "").lower()
    return all(any(option.lower() in text for option in group) for group in groups)


def _mean(values):
    values = [v for v in values if isinstance(v, (int, float))]
    return round(statistics.fmean(values), 3) if values else 0.0


def _percentile(values, q):
    values = sorted(v for v in values if isinstance(v, (int, float)))
    if not values:
        return 0.0
    index = min(len(values) - 1, max(0, round(q * (len(values) - 1))))
    return round(values[index], 3)


def _summarize(strategy: str, records: list[dict], orders: list[str], bundle_meta: dict) -> dict:
    total = len(records)
    completed = [r for r in records if not r["error"]]
    correct = [r for r in records if (r.get("judge") or {}).get("correct")]
    judged = [r for r in records if r.get("judge") is not None]
    category_stats: dict[str, dict] = {}
    for record in records:
        bucket = category_stats.setdefault(record["category"], {"total": 0, "correct": 0})
        bucket["total"] += 1
        if (record.get("judge") or {}).get("correct"):
            bucket["correct"] += 1
    for bucket in category_stats.values():
        bucket["accuracy"] = round(bucket["correct"] / bucket["total"], 3) if bucket["total"] else 0.0
    keyword_records = [r for r in records if r.get("keyword_ok") is not None]
    counts = [r["tool_counts"] for r in completed]
    tool_name_avgs = {
        name: round(_mean([c.get(name, 0) for c in counts]), 3) for name in TOOL_NAMES
    }
    return {
        "strategy": strategy,
        "label": STRATEGY_LABELS.get(strategy, strategy),
        "bundle": bundle_meta,
        "total": total,
        "completed": len(completed),
        "failures": total - len(completed),
        "judged": len(judged),
        "correct": len(correct),
        "accuracy": round(len(correct) / total, 4) if total else 0.0,
        "accuracy_completed": round(len(correct) / len(completed), 4) if completed else 0.0,
        "keyword_total": len(keyword_records),
        "keyword_pass": sum(1 for r in keyword_records if r["keyword_ok"]),
        "keyword_pass_rate": round(sum(1 for r in keyword_records if r["keyword_ok"]) / len(keyword_records), 4)
        if keyword_records else None,
        "total_tool_calls": sum(r["tool_calls"] for r in completed),
        "avg_tool_calls": round(_mean([r["tool_calls"] for r in completed]), 3),
        "tool_name_avg": tool_name_avgs,
        "total_get_frame_calls": sum(r["get_frame_calls"] for r in completed),
        "avg_get_frame_calls": round(_mean([r["get_frame_calls"] for r in completed]), 3),
        "get_frame_question_rate": round(
            sum(1 for r in completed if r["get_frame_calls"] > 0) / len(completed), 3
        ) if completed else 0.0,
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
        "avg_node_ids": round(_mean([len(r.get("node_ids") or []) for r in completed]), 2),
        "judge_errors": sum(1 for r in records if r.get("judge") and r["judge"].get("judge_error")),
        "category_accuracy": category_stats,
        "question_order": orders,
    }


def _write_report(out_dir: Path, summary: dict, questions: list[dict], runs: list[dict]) -> None:
    path = out_dir / "qa_eval_results.json"
    path.write_text(json.dumps({"summary": summary, "questions": questions, "runs": runs},
                               ensure_ascii=False, indent=2), encoding="utf-8")

    lines = []
    lines.append("# 四算法场景图问答评测报告")
    lines.append("")
    lines.append(f"- 模型：`{summary['model']}`，API：`{summary['endpoint']}`")
    lines.append(f"- 题目数：{summary['question_count']}，算法数：{summary['algorithm_count']}，并发：{summary['workers']}")
    lines.append(f"- 生成时间：{summary['generated_at']}")
    lines.append(f"- 问答流程：{summary['protocol']}")
    lines.append("")
    lines.append("## 汇总")
    lines.append("")
    lines.append("| 算法 | 轨迹 | 关系 | 事件 | 完成/总数 | 准确度 | 关键词复核 | 平均工具调用 | 平均 get_frame | 含 get_frame 比例 | 平均 LLM 调用 | 平均耗时 s | 平均 tokens |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in summary["algorithms"]:
        meta = row["bundle"]
        kw = "—" if row["keyword_pass_rate"] is None else f"{row['keyword_pass']}/{row['keyword_total']} ({row['keyword_pass_rate']*100:.1f}%)"
        lines.append(
            f"| {row['label']} | {meta['tracks']} | {meta['relations']} | {meta['events']} | "
            f"{row['completed']}/{row['total']} | {row['accuracy']*100:.1f}% | {kw} | "
            f"{row['avg_tool_calls']} | {row['avg_get_frame_calls']} | {row['get_frame_question_rate']*100:.0f}% | "
            f"{row['avg_llm_calls']} | {row['avg_latency_seconds']} | {int(row['avg_total_tokens'])} |"
        )
    lines.append("")
    lines.append("## 工具调用构成（每题平均）")
    lines.append("")
    lines.append("| 算法 | search_graph | get_node | get_frame | graph_overview | 工具调用合计 | 工具报错 | 失败题数 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in summary["algorithms"]:
        avg = row["tool_name_avg"]
        lines.append(
            f"| {row['label']} | {avg['search_graph']} | {avg['get_node']} | {avg['get_frame']} | "
            f"{avg['graph_overview']} | {row['avg_tool_calls']} | {row['avg_tool_errors']} | {row['failures']} |"
        )
    lines.append("")
    lines.append("## 分题判定矩阵")
    lines.append("")
    header = "| 题号 | 类别 | " + " | ".join(row["label"] for row in summary["algorithms"]) + " |"
    lines.append(header)
    lines.append("| --- | --- | " + " | ".join("---" for _ in summary["algorithms"]) + " |")
    by_key = {(r["strategy"], r["question_id"]): r for r in runs}
    strategies = [row["strategy"] for row in summary["algorithms"]]
    for question in questions:
        cells = []
        for strategy in strategies:
            record = by_key.get((strategy, question["id"])) or {}
            judge = record.get("judge") or {}
            mark = "✓" if judge.get("correct") else "✗"
            if record.get("error"):
                mark += " (运行失败)"
            cells.append(mark)
        lines.append(f"| {question['id']} | {question['category']} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("## 口径说明")
    lines.append("")
    for note in summary["notes"]:
        lines.append(f"- {note}")
    lines.append("")
    (out_dir / "qa_eval_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="四种关联算法的场景图问答对比评测")
    parser.add_argument("--questions", type=Path, default=ROOT / "configs" / "navqa_seq0_qa.json")
    parser.add_argument("--model-config", type=Path, default=ROOT.parent / "config.toml")
    parser.add_argument("--strategies", nargs="+", default=list(DEFAULT_STRATEGIES),
                        choices=list(STRATEGY_LABELS))
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--search-rounds", type=int, default=3)
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 题，用于冒烟测试")
    parser.add_argument("--rebuild", action="store_true", help="强制重建四种算法的场景图包")
    parser.add_argument("--out", type=Path, default=ROOT / "processed" / "navqa_qa")
    parser.add_argument("--compact-out", type=Path, default=ROOT / "eval_results" / "navqa_seq0_qa_eval.json",
                        help="供界面展示的紧凑结果文件")
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:  # noqa: BLE001
                pass
    if args.workers < 1:
        raise SystemExit("--workers 必须为正整数")

    questions = json.loads(args.questions.read_text(encoding="utf-8"))["questions"]
    if args.limit > 0:
        questions = questions[:args.limit]
    model_cfg = _load_model_config(args.model_config)
    out_dir = args.out.resolve()
    raw_root = out_dir / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)

    workspace = AnalysisWorkspace(ROOT)
    video = workspace.video("navqa_seq0")
    if not video:
        raise SystemExit("工作区中未找到 navqa_seq0 视频登记信息")

    # 先准备四个算法包，再并行跑问答。
    base_graphs: dict[str, GraphTools] = {}
    bundle_meta: dict[str, dict] = {}
    for strategy in args.strategies:
        bundle_path = _ensure_strategy_bundle(strategy, args.rebuild)
        bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
        scene = _SceneStub(bundle, dict(video))
        base_graphs[strategy] = GraphTools(scene)
        summary = bundle.get("summary", {})
        bundle_meta[strategy] = {
            "path": str(bundle_path.relative_to(ROOT)),
            "frames": summary.get("frame_count"),
            "tracks": summary.get("tracks"),
            "relations": summary.get("relation_count"),
            "events": summary.get("event_count"),
            "clips": summary.get("clip_count"),
        }
        strategy_raw = raw_root / strategy
        strategy_raw.mkdir(parents=True, exist_ok=True)
        print(f"[ready] {strategy}: tracks={summary.get('tracks')} relations={summary.get('relation_count')} "
              f"events={summary.get('event_count')} clips={summary.get('clip_count')}", flush=True)

    tasks = [(strategy, question) for strategy in args.strategies for question in questions]
    total_tasks = len(tasks)
    done = 0
    lock = threading.Lock()
    runs: list[dict] = []
    started_all = time.perf_counter()
    print(f"[run] {total_tasks} 个问答任务，并发 {args.workers}，模型 {model_cfg['model']}", flush=True)

    def worker(strategy: str, question: dict) -> dict:
        return _run_question(strategy, question, base_graphs[strategy], video, model_cfg,
                             raw_root / strategy, args.search_rounds)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(worker, strategy, question): (strategy, question) for strategy, question in tasks}
        for future in as_completed(futures):
            strategy, question = futures[future]
            try:
                record = future.result()
            except Exception as error:  # noqa: BLE001
                record = {
                    "strategy": strategy, "strategy_label": STRATEGY_LABELS.get(strategy, strategy),
                    "question_id": question["id"], "category": question.get("category", ""),
                    "question": question["question"], "answer": "", "node_ids": [],
                    "error": f"{type(error).__name__}: {error}", "tool_counts": {}, "tool_calls": 0,
                    "get_frame_calls": 0, "tool_errors": 0, "invalid_tool_calls": 0,
                    "tool_sequence": [], "llm_calls": 0, "latency_seconds": 0.0, "usage": {},
                    "raw_file": "",
                }
            with lock:
                done += 1
                runs.append(record)
            status = "FAIL" if record["error"] else "OK"
            print(f"[{done}/{total_tasks}] {strategy} {question['id']} {status} "
                  f"tools={record['tool_calls']} get_frame={record['get_frame_calls']} "
                  f"latency={record['latency_seconds']}s error={record['error'][:120]}", flush=True)

    # 先用答案做确定性关键词复核，再调用裁判模型。
    question_map = {question["id"]: question for question in questions}
    for record in runs:
        record["keyword_ok"] = _keyword_ok(record["answer"], question_map[record["question_id"]].get("keyword_groups"))

    judge_state = {"lock": threading.Lock(), "judge_calls": 0}
    print(f"[judge] 开始评测 {len(runs)} 条回答...", flush=True)

    def judge_worker(record: dict) -> dict:
        question = question_map[record["question_id"]]
        return _judge_record(record, question, model_cfg, judge_state)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(judge_worker, record): record for record in runs}
        for future in as_completed(futures):
            record = futures[future]
            try:
                record["judge"] = future.result()
            except Exception as error:  # noqa: BLE001
                record["judge"] = {"correct": False, "reason": "裁判异常，按错误计",
                                   "judge_error": f"{type(error).__name__}: {error}"}
    print(f"[judge] 完成，裁判调用 {judge_state['judge_calls']} 次", flush=True)

    runs.sort(key=lambda r: (args.strategies.index(r["strategy"]),
                             [q["id"] for q in questions].index(r["question_id"])))
    orders = [q["id"] for q in questions]
    algorithms = [
        _summarize(strategy, [r for r in runs if r["strategy"] == strategy], orders, bundle_meta[strategy])
        for strategy in args.strategies
    ]
    summary = {
        "dataset": "navqa_seq0",
        "video_id": "navqa_seq0",
        "model": model_cfg["model"],
        "endpoint": model_cfg["endpoint"],
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "workers": args.workers,
        "question_count": len(questions),
        "algorithm_count": len(args.strategies),
        "search_rounds": args.search_rounds,
        "wall_seconds": round(time.perf_counter() - started_all, 2),
        "protocol": (
            "同一模型、temperature=0、每题新建 GraphTools（不共享引用集合）；"
            f"检索最多 {args.search_rounds} 轮、每轮最多 2 个工具调用，最后无工具 JSON 回答；"
            "统计工具调用时不计入 run_graph_analysis 自动附加的初始 graph_overview 概览；"
            "准确度由同一模型作严格裁判（temperature=0，JSON 输出），运行失败按错误计；"
            "关键词复核为确定性关键词分组命中，仅覆盖可用关键词判定的题目。"
        ),
        "notes": [
            "四种算法包由同一份只读 HSGG 单帧图构建，只改变跨帧轨迹及派生的时间关系/事件/Clip；单帧检测内容相同。",
            "问题与参考答案基于 HSGG 单帧图（只读真值）编写，时间使用示例视频 8 fps 时间轴（frame_id / 8）。",
            "准确度为主观模型裁判结果，不是人工标注；建议结合分题矩阵与关键词复核解读。",
            "get_frame 为模型主动调用 get_frame 工具查看采样帧的次数；初始 graph_overview 概览不计入工具调用统计。",
            "工具调用次数按模型请求并记录在 trace 中的调用统计，包含因单轮超过 2 个上限或参数非法而被拒绝、返回 error 的调用（见“工具报错”列）；单题 3 轮检索的请求工具数可超过 6。",
        ],
        "algorithms": algorithms,
    }
    _write_report(out_dir, summary, questions, runs)
    (out_dir / "qa_eval_runs.json").write_text(json.dumps(runs, ensure_ascii=False, indent=2), encoding="utf-8")
    compact_path = args.compact_out.resolve()
    compact_path.parent.mkdir(parents=True, exist_ok=True)
    matrix = []
    for question in questions:
        per_strategy = {}
        for strategy in args.strategies:
            match = next((r for r in runs if r["strategy"] == strategy and r["question_id"] == question["id"]), None)
            if match is None:
                per_strategy[strategy] = None
                continue
            judge = match.get("judge") or {}
            per_strategy[strategy] = {
                "correct": bool(judge.get("correct")),
                "judge_reason": str(judge.get("reason") or ""),
                "keyword_ok": match.get("keyword_ok"),
                "error": match.get("error") or "",
                "tool_calls": match.get("tool_calls", 0),
                "get_frame_calls": match.get("get_frame_calls", 0),
            }
        matrix.append({
            "question_id": question["id"],
            "category": question.get("category", ""),
            "question": question["question"],
            "reference": question["reference"],
            "results": per_strategy,
        })
    compact = {
        "summary": summary,
        "questions": [{k: q.get(k) for k in ("id", "category", "question", "reference")} for q in questions],
        "matrix": matrix,
    }
    compact_path.write_text(json.dumps(compact, ensure_ascii=False, indent=2), encoding="utf-8")

    print("", flush=True)
    print("算法\t准确度\t平均工具\t平均get_frame\t含get_frame\t平均LLM\t平均耗时s\t平均tokens\t失败", flush=True)
    for row in algorithms:
        print(
            f"{row['label']}\t{row['accuracy']*100:.1f}%\t{row['avg_tool_calls']}\t{row['avg_get_frame_calls']}\t"
            f"{row['get_frame_question_rate']*100:.0f}%\t{row['avg_llm_calls']}\t{row['avg_latency_seconds']}\t"
            f"{int(row['avg_total_tokens'])}\t{row['failures']}", flush=True
        )
    print("", flush=True)
    print(f"结果已保存: {out_dir / 'qa_eval_results.json'}", flush=True)
    print(f"报告: {out_dir / 'qa_eval_report.md'}", flush=True)
    print(f"紧凑结果: {compact_path}", flush=True)


if __name__ == "__main__":
    main()
