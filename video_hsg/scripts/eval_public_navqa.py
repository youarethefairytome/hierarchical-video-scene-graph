"""NavQA 公开题库（seq0，30 题）上的四算法场景图问答评测。

题目来自公开数据集 NavQA（NVIDIA ReMEmbR / NavQA Revised），而非自造题：
  https://huggingface.co/datasets/Qiuchen-Wang/NavQA_Revised
  configs/navqa_public_seq0.json（seq_id=0 的 30 道题，保留官方答案字段）

沿用与 eval_qa_algorithms.py 相同的四种关联算法场景图包与问答流程，
按公开数据的题型分别统计：
  binary  -> 官方 binary 答案准确率
  text    -> 模型裁判（对比官方参考答案文本）
  time    -> 官方 time 字段的绝对误差（分钟；未给出数值单独计为未解析）
  duration-> 官方 duration 字段的绝对误差（分钟；未给出数值单独计为未解析）
  position-> 官方 position 三维坐标的 L2 误差（未给出三维坐标单独计为未解析）
同时统计工具调用、get_frame 次数、LLM 调用、耗时与 tokens。
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import statistics
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_qa_algorithms import (
    DEFAULT_STRATEGIES,
    STRATEGY_LABELS,
    _SceneStub,
    _ensure_strategy_bundle,
    _extract_json,
    _load_model_config,
    _mean,
    _percentile,
    _run_question,
)
from video_hsg.analysis import AnalysisWorkspace, request_analysis
from video_hsg.graph_analysis import GraphTools

EXTRACT_SYSTEM_PROMPT = """你是 NavQA 公开评测集的答案抽取器。你只从候选回答中抽取与题型对应的预测值，不自行求解，不补充外部知识，也不评价对错。
若候选回答没有给出可解析的值（例如只说无法确认、缺少证据、图里没有信息），对应字段返回 null。
只输出一个 JSON 对象，不要输出其他内容。"""

TEXT_JUDGE_SYSTEM_PROMPT = """你是严格的 NavQA 公开评测集裁判。你只根据题目、官方参考答案与候选回答判断是否答对。
规则：
1. 候选回答在关键事实上与官方参考答案一致即 correct=true；措辞、语言（中文/英文）不同不扣分。
2. 参考答案可能是多条等价表述，命中任意一条的关键事实即可。
3. 候选回答答非所问、缺少关键事实（如颜色、方向、左右侧），或与参考答案矛盾，判 false。
4. 不引入外部知识，不猜测。
只输出一个 JSON 对象：{"correct": true 或 false, "reason": "简短中文理由"}。"""


def _answers(row: dict) -> dict:
    value = row.get("answers_parsed")
    if not isinstance(value, dict):
        value = row.get("answers")
    return value if isinstance(value, dict) else {}


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _to_float(value):
    if _is_number(value):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None


def _extract_prediction(row: dict, answer: str, model_cfg: dict, state: dict) -> dict:
    qtype = row["type"]
    if qtype == "text":
        return {}
    if qtype == "binary":
        schema = '输出 {"binary": "yes" 或 "no" 或 null}（中文“是/有/看到”对应 yes，“否/没有/未看到”对应 no）。'
    elif qtype == "time":
        schema = ('输出 {"minutes": number 或 null}。题面里的 current time 是基准；'
                  '候选若给“X minutes ago / X 分钟前”则 minutes=X；若给具体时钟时刻，按题面的 current time 换算成分钟前；未给数值则 null。')
    elif qtype == "duration":
        schema = '输出 {"minutes": number 或 null}。候选若给“X minutes / X 分钟”等则 minutes=X；未给数值则 null。'
    elif qtype == "position":
        schema = '输出 {"position": [x, y, z] 或 null}。只有候选明确给出三个数字的三维坐标时才填，否则 null。'
    else:
        return {}
    user_content = f"题目：\n{row['question']}\n\n候选回答：\n{answer[:6000]}\n\n{schema}"
    last_error = ""
    for _ in range(2):
        try:
            payload = {
                "model": model_cfg["model"], "stream": False, "temperature": 0,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": EXTRACT_SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                ],
            }
            response = request_analysis(model_cfg["endpoint"], model_cfg["key"], payload)
            with state["lock"]:
                state["extract_calls"] += 1
            content = response["choices"][0]["message"].get("content") or ""
            parsed = _extract_json(content)
            if qtype == "binary":
                value = parsed.get("binary")
                value = value.strip().lower() if isinstance(value, str) else None
                return {"binary": value if value in ("yes", "no") else None}
            if qtype in ("time", "duration"):
                value = _to_float(parsed.get("minutes"))
                return {"minutes": value}
            if qtype == "position":
                value = parsed.get("position")
                if isinstance(value, (list, tuple)) and len(value) == 3:
                    coords = [_to_float(v) for v in value]
                    if all(c is not None for c in coords):
                        return {"position": coords}
                return {"position": None}
        except Exception as error:  # noqa: BLE001
            last_error = f"{type(error).__name__}: {error}"
    return {"_error": last_error or "抽取失败"}


def _judge_text(row: dict, answer: str, model_cfg: dict, state: dict) -> dict:
    answers = _answers(row)
    refs = [str(v) for v in (answers.get("text") or []) if str(v).strip()]
    if isinstance(row.get("text_answer"), str) and row["text_answer"].strip():
        refs.append(row["text_answer"].strip())
    if not refs:
        return {"correct": False, "reason": "参考答案为空", "_error": "no reference"}
    user_content = (
        f"题目：\n{row['question']}\n\n"
        f"官方参考答案（任一等价表述均可）：\n" + "\n".join(f"- {ref}" for ref in refs) +
        f"\n\n候选回答：\n{answer[:6000]}"
    )
    last_error = ""
    for _ in range(2):
        try:
            payload = {
                "model": model_cfg["model"], "stream": False, "temperature": 0,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": TEXT_JUDGE_SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                ],
            }
            response = request_analysis(model_cfg["endpoint"], model_cfg["key"], payload)
            with state["lock"]:
                state["judge_calls"] += 1
            content = response["choices"][0]["message"].get("content") or ""
            parsed = _extract_json(content)
            if not isinstance(parsed.get("correct"), bool):
                raise ValueError("裁判未返回布尔 correct")
            return {"correct": parsed["correct"], "reason": str(parsed.get("reason") or "")}
        except Exception as error:  # noqa: BLE001
            last_error = f"{type(error).__name__}: {error}"
    return {"correct": False, "reason": "裁判调用失败，按错误计", "_error": last_error or "裁判失败"}


def _score(row: dict, record: dict, model_cfg: dict, state: dict) -> dict:
    qtype = row["type"]
    gt = _answers(row)
    out = {"type": qtype, "ground_truth": gt, "parsed": False, "correct": None,
           "abs_error": None, "l2_error": None, "prediction": None, "reason": ""}
    if record.get("error"):
        out["reason"] = "运行失败，按错误计"
        out["correct"] = False if qtype in ("binary", "text") else None
        return out
    answer = record.get("answer") or ""
    if qtype == "binary":
        prediction = _extract_prediction(row, answer, model_cfg, state)
        value = prediction.get("binary")
        truth = str(gt.get("binary") or ((gt.get("text") or ["", ""])[-1])).strip().lower()
        out["prediction"] = value
        out["parsed"] = value is not None
        out["correct"] = bool(value is not None and value == truth)
        out["reason"] = f"pred={value} gt={truth}" + (f" | {prediction.get('_error')}" if prediction.get("_error") else "")
    elif qtype == "text":
        judged = _judge_text(row, answer, model_cfg, state)
        out["correct"] = bool(judged.get("correct"))
        out["parsed"] = True
        out["reason"] = judged.get("reason", "") + (f" | {judged.get('_error')}" if judged.get("_error") else "")
    elif qtype == "time":
        prediction = _extract_prediction(row, answer, model_cfg, state)
        value = prediction.get("minutes")
        truth = _to_float(gt.get("time"))
        out["prediction"] = value
        out["parsed"] = value is not None
        if value is not None and truth is not None:
            out["abs_error"] = abs(value - truth)
        out["reason"] = f"pred={value} gt={truth}" + (f" | {prediction.get('_error')}" if prediction.get("_error") else "")
    elif qtype == "duration":
        prediction = _extract_prediction(row, answer, model_cfg, state)
        value = prediction.get("minutes")
        truth = _to_float(gt.get("duration"))
        out["prediction"] = value
        out["parsed"] = value is not None
        if value is not None and truth is not None:
            out["abs_error"] = abs(value - truth)
        out["reason"] = f"pred={value} gt={truth}" + (f" | {prediction.get('_error')}" if prediction.get("_error") else "")
    elif qtype == "position":
        prediction = _extract_prediction(row, answer, model_cfg, state)
        value = prediction.get("position")
        truth = gt.get("position")
        out["prediction"] = value
        out["parsed"] = value is not None
        if value is not None and isinstance(truth, (list, tuple)) and len(truth) == 3:
            gt_vec = [float(v) for v in truth]
            out["l2_error"] = math.sqrt(sum((a - b) ** 2 for a, b in zip(value, gt_vec)))
        out["reason"] = f"pred={value} gt={truth}" + (f" | {prediction.get('_error')}" if prediction.get("_error") else "")
    return out


def _summarize(strategy: str, records: list[dict], bundle_meta: dict) -> dict:
    total = len(records)
    completed = [r for r in records if not r["error"]]
    by_type: dict[str, list[dict]] = {}
    for r in records:
        by_type.setdefault(r["question_type"], []).append(r)

    binary = by_type.get("binary", [])
    text = by_type.get("text", [])
    times = by_type.get("time", [])
    durations = by_type.get("duration", [])
    positions = by_type.get("position", [])

    binary_correct = sum(1 for r in binary if (r.get("score") or {}).get("correct"))
    text_correct = sum(1 for r in text if (r.get("score") or {}).get("correct"))
    answerable_total = len(binary) + len(text)
    answerable_correct = binary_correct + text_correct
    time_errors = [r["score"]["abs_error"] for r in times if r.get("score") and r["score"].get("abs_error") is not None]
    duration_errors = [r["score"]["abs_error"] for r in durations if r.get("score") and r["score"].get("abs_error") is not None]
    position_errors = [r["score"]["l2_error"] for r in positions if r.get("score") and r["score"].get("l2_error") is not None]
    counts_list = [r["tool_counts"] for r in completed]

    def type_label(node):
        seen = {}
        for key in ("search_graph", "get_node", "get_frame", "graph_overview"):
            seen[key] = round(_mean([c.get(key, 0) for c in counts_list]), 3)
        return seen

    return {
        "strategy": strategy,
        "label": STRATEGY_LABELS.get(strategy, strategy),
        "bundle": bundle_meta,
        "total": total,
        "completed": len(completed),
        "failures": total - len(completed),
        "binary_total": len(binary),
        "binary_correct": binary_correct,
        "binary_accuracy": round(binary_correct / len(binary), 4) if binary else None,
        "text_total": len(text),
        "text_correct": text_correct,
        "text_accuracy": round(text_correct / len(text), 4) if text else None,
        "answerable_total": answerable_total,
        "answerable_correct": answerable_correct,
        "answerable_accuracy": round(answerable_correct / answerable_total, 4) if answerable_total else None,
        "time_total": len(times),
        "time_parsed": len(time_errors),
        "time_parse_rate": round(len(time_errors) / len(times), 4) if times else None,
        "time_mae_minutes": round(statistics.fmean(time_errors), 4) if time_errors else None,
        "duration_total": len(durations),
        "duration_parsed": len(duration_errors),
        "duration_parse_rate": round(len(duration_errors) / len(durations), 4) if durations else None,
        "duration_mae_minutes": round(statistics.fmean(duration_errors), 4) if duration_errors else None,
        "position_total": len(positions),
        "position_parsed": len(position_errors),
        "position_parse_rate": round(len(position_errors) / len(positions), 4) if positions else None,
        "position_mean_l2": round(statistics.fmean(position_errors), 4) if position_errors else None,
        "total_tool_calls": sum(r["tool_calls"] for r in completed),
        "avg_tool_calls": round(_mean([r["tool_calls"] for r in completed]), 3),
        "tool_name_avg": type_label(completed),
        "total_get_frame_calls": sum(r["get_frame_calls"] for r in completed),
        "avg_get_frame_calls": round(_mean([r["get_frame_calls"] for r in completed]), 3),
        "get_frame_question_rate": round(sum(1 for r in completed if r["get_frame_calls"] > 0) / len(completed), 3) if completed else 0.0,
        "avg_llm_calls": round(_mean([r["llm_calls"] for r in completed]), 3),
        "total_llm_calls": sum(r["llm_calls"] for r in completed),
        "avg_tool_errors": round(_mean([r["tool_errors"] for r in completed]), 3),
        "invalid_tool_calls": sum(r["invalid_tool_calls"] for r in completed),
        "avg_latency_seconds": round(_mean([r["latency_seconds"] for r in completed]), 3),
        "median_latency_seconds": round(statistics.median([r["latency_seconds"] for r in completed]), 3) if completed else 0.0,
        "p95_latency_seconds": _percentile([r["latency_seconds"] for r in completed], 0.95),
        "avg_prompt_tokens": round(_mean([r["usage"].get("prompt_tokens", 0) for r in completed]), 1),
        "avg_completion_tokens": round(_mean([r["usage"].get("completion_tokens", 0) for r in completed]), 1),
        "avg_total_tokens": round(_mean([r["usage"].get("total_tokens", 0) for r in completed]), 1),
    }


def _write_report(out_dir: Path, summary: dict, rows: list[dict], records: list[dict]) -> None:
    lines = []
    lines.append("# NavQA 公开题库（seq0）四算法场景图问答评测报告")
    lines.append("")
    lines.append(f"- 数据集：{summary['dataset']}（{summary['variant']}，revision `{summary['source_revision']}`）")
    lines.append(f"- 原始来源：{summary['source_url']}；原始标注：{summary['original_source']}")
    lines.append(f"- 题目数：{summary['question_count']}（seq_id=0 全部题目），算法数：{summary['algorithm_count']}，并行：{summary['workers']}")
    lines.append(f"- 模型：`{summary['model']}`，生成时间：{summary['generated_at']}，总耗时：{summary['wall_seconds']} 秒")
    lines.append(f"- 流程：{summary['protocol']}")
    lines.append("")
    lines.append("## 按官方题型指标汇总")
    lines.append("")
    lines.append("| 算法 | 完成/总数 | binary 准确率 (n=4) | text 裁判准确率 (n=5) | binary+text (n=9) | time 解析/7 | time MAE(分钟) | duration 解析/2 | duration MAE(分钟) | position 解析/12 | position L2 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for a in summary["algorithms"]:
        def pct(value):
            return "—" if value is None else f"{value * 100:.1f}%"
        def num(value):
            return "—" if value is None else f"{value}"
        lines.append(
            f"| {a['label']} | {a['completed']}/{a['total']} | {pct(a['binary_accuracy'])} | {pct(a['text_accuracy'])} | "
            f"{pct(a['answerable_accuracy'])} | {a['time_parsed']}/{a['time_total']} | {num(a['time_mae_minutes'])} | "
            f"{a['duration_parsed']}/{a['duration_total']} | {num(a['duration_mae_minutes'])} | "
            f"{a['position_parsed']}/{a['position_total']} | {num(a['position_mean_l2'])} |"
        )
    lines.append("")
    lines.append("## 工具与调用指标")
    lines.append("")
    lines.append("| 算法 | 平均工具调用 | search_graph | get_node | get_frame | graph_overview | 平均 get_frame | get_frame 总次数 | 含 get_frame 题占比 | 平均 LLM 调用 | 平均耗时 s | 平均 tokens | 失败题数 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for a in summary["algorithms"]:
        avg = a["tool_name_avg"]
        lines.append(
            f"| {a['label']} | {a['avg_tool_calls']} | {avg['search_graph']} | {avg['get_node']} | {avg['get_frame']} | {avg['graph_overview']} | "
            f"{a['avg_get_frame_calls']} | {a['total_get_frame_calls']} | {a['get_frame_question_rate'] * 100:.0f}% | "
            f"{a['avg_llm_calls']} | {a['avg_latency_seconds']} | {int(a['avg_total_tokens'])} | {a['failures']} |"
        )
    lines.append("")
    lines.append("## 分题结果")
    lines.append("")
    strategies = [a["strategy"] for a in summary["algorithms"]]
    header = "| 序号 | 题型 | 问题 | " + " | ".join(summary["algorithms"][i]["label"] for i in range(len(strategies))) + " |"
    lines.append(header)
    lines.append("| ---: | --- | --- | " + " | ".join("---" for _ in strategies) + " |")
    by_key = {(r["strategy"], r["question_id"]): r for r in records}
    for index, row in enumerate(rows, 1):
        cells = []
        for strategy in strategies:
            record = by_key.get((strategy, row["id"]))
            if record is None:
                cells.append("—")
                continue
            if record["error"]:
                cells.append("运行失败")
                continue
            score = record.get("score") or {}
            if record["question_type"] == "binary":
                cells.append("✓" if score.get("correct") else "✗")
            elif record["question_type"] == "text":
                cells.append("✓" if score.get("correct") else "✗")
            elif score.get("abs_error") is not None:
                cells.append(f"解析 ✓ 误差 {score['abs_error']:.2f}")
            elif score.get("l2_error") is not None:
                cells.append(f"解析 ✓ L2 {score['l2_error']:.2f}")
            else:
                cells.append("未解析")
        q_short = row["question"].split("\n")[-1].replace("|", "\\|")
        lines.append(f"| {index} | {row['type']} | {q_short} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("## 口径说明")
    lines.append("")
    for note in summary["notes"]:
        lines.append(f"- {note}")
    lines.append("")
    (out_dir / "qa_public_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="NavQA 公开题库 seq0 的四算法场景图问答评测")
    parser.add_argument("--questions", type=Path, default=ROOT / "configs" / "navqa_public_seq0.json")
    parser.add_argument("--model-config", type=Path, default=ROOT.parent / "config.toml")
    parser.add_argument("--strategies", nargs="+", default=list(DEFAULT_STRATEGIES), choices=list(STRATEGY_LABELS))
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--search-rounds", type=int, default=3)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT / "processed" / "navqa_public_seq0")
    parser.add_argument("--compact-out", type=Path, default=ROOT / "eval_results" / "navqa_public_seq0_eval.json")
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:  # noqa: BLE001
                pass
    source = json.loads(args.questions.read_text(encoding="utf-8"))
    rows = source["questions"]
    if args.limit > 0:
        rows = rows[:args.limit]
    model_cfg = _load_model_config(args.model_config)
    out_dir = args.out.resolve()
    raw_root = out_dir / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    workspace = AnalysisWorkspace(ROOT)
    video = workspace.video("navqa_seq0")
    if not video:
        raise SystemExit("工作区中未找到 navqa_seq0 视频登记信息")

    base_graphs = {}
    bundle_meta = {}
    for strategy in args.strategies:
        path = _ensure_strategy_bundle(strategy, args.rebuild)
        bundle = json.loads(path.read_text(encoding="utf-8"))
        base_graphs[strategy] = GraphTools(_SceneStub(bundle, dict(video)))
        summary = bundle.get("summary", {})
        bundle_meta[strategy] = {
            "path": str(path.relative_to(ROOT)), "frames": summary.get("frame_count"),
            "tracks": summary.get("tracks"), "relations": summary.get("relation_count"),
            "events": summary.get("event_count"), "clips": summary.get("clip_count"),
        }
        (raw_root / strategy).mkdir(parents=True, exist_ok=True)
        print(f"[ready] {strategy}: tracks={summary.get('tracks')} events={summary.get('event_count')}", flush=True)

    adapted = []
    for row in rows:
        adapted.append({
            "id": row["id"], "category": row["type"],
            "question": row["question"], "reference": "", "judge_note": "", "keyword_groups": None,
        })
    tasks = [(strategy, question) for strategy in args.strategies for question in adapted]
    total_tasks = len(tasks)
    runs = []
    started_all = time.perf_counter()
    print(f"[run] {total_tasks} 个任务（{len(rows)} 题 × {len(args.strategies)} 算法），并发 {args.workers}", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(_run_question, strategy, question, base_graphs[strategy], video, model_cfg,
                        raw_root / strategy, args.search_rounds): (strategy, question)
            for strategy, question in tasks
        }
        done = 0
        for future in as_completed(futures):
            strategy, question = futures[future]
            try:
                record = future.result()
            except Exception as error:  # noqa: BLE001
                record = {
                    "strategy": strategy, "strategy_label": STRATEGY_LABELS.get(strategy, strategy),
                    "question_id": question["id"], "category": question["category"], "question": question["question"],
                    "answer": "", "node_ids": [], "error": f"{type(error).__name__}: {error}",
                    "tool_counts": {}, "tool_calls": 0, "get_frame_calls": 0, "tool_errors": 0,
                    "invalid_tool_calls": 0, "tool_sequence": [], "llm_calls": 0, "latency_seconds": 0.0,
                    "usage": {}, "raw_file": "",
                }
            done += 1
            runs.append(record)
            print(f"[{done}/{total_tasks}] {strategy} {record['question_id'][:28]} "
                  f"{'FAIL' if record['error'] else 'OK'} tools={record['tool_calls']} "
                  f"get_frame={record['get_frame_calls']} latency={record['latency_seconds']}s", flush=True)

    row_map = {row["id"]: row for row in rows}
    for record in runs:
        record["question_type"] = row_map[record["question_id"]]["type"]

    state = {"lock": threading.Lock(), "extract_calls": 0, "judge_calls": 0}
    print(f"[score] 开始按 NavQA 官方题型判分 {len(runs)} 条回答...", flush=True)

    def score_worker(record: dict) -> tuple[str, dict]:
        row = row_map[record["question_id"]]
        return record["strategy"], _score(row, record, model_cfg, state)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(score_worker, record): record for record in runs}
        for future in as_completed(futures):
            record = futures[future]
            strategy, score = future.result()
            if strategy == record["strategy"]:
                record["score"] = score
            else:
                record["score"] = {"type": record["question_type"], "parsed": False, "correct": False,
                                   "reason": "评分结果错位"}
    print(f"[score] 完成，抽取调用 {state['extract_calls']} 次，文本裁判 {state['judge_calls']} 次", flush=True)

    order = [row["id"] for row in rows]
    runs.sort(key=lambda r: (args.strategies.index(r["strategy"]), order.index(r["question_id"])))
    algorithms = [_summarize(strategy, [r for r in runs if r["strategy"] == strategy], bundle_meta[strategy])
                  for strategy in args.strategies]
    summary = {
        "dataset": source.get("dataset", "NavQA"),
        "variant": source.get("variant", ""),
        "source_url": source.get("source_url", ""),
        "source_revision": source.get("source_revision", ""),
        "original_source": source.get("original_source", ""),
        "license": source.get("license", ""),
        "seq_id": source.get("seq_id", 0),
        "model": model_cfg["model"],
        "endpoint": model_cfg["endpoint"],
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "workers": args.workers,
        "question_count": len(rows),
        "algorithm_count": len(args.strategies),
        "search_rounds": args.search_rounds,
        "wall_seconds": round(time.perf_counter() - started_all, 2),
        "type_counts": dict(Counter(row["type"] for row in rows)),
        "extract_calls": state["extract_calls"],
        "text_judge_calls": state["judge_calls"],
        "protocol": (
            "沿用四算法场景图问答流程：同一模型 deepseek-v4.1-flash、temperature=0、每题新建 GraphTools、"
            "最多 3 轮检索（每轮最多 2 个有效工具调用）、最后无工具 JSON 回答（answer + node_ids）；"
            "统计工具调用时不计自动附加的初始 graph_overview 概览。"
        ),
        "scoring": (
            "按 NavQA 官方题型口径：binary 对比官方 yes/no；text 由同一模型作严格裁判对比官方参考答案文本；"
            "time 与 duration 抽取分钟数后计算与官方字段的绝对误差；position 抽取三维坐标后计算与官方 position 的 L2 误差；"
            "候选回答未给出可解析数值/坐标时记为“未解析”，不纳入该项误差均值，并单独报告解析率。运行失败按错误计。"
        ),
        "notes": [
            "题目与答案全部来自公开数据集 NavQA Revised（seq_id=0 的 30 道题），未使用自造或改动后的题目/答案。",
            "NavQA 是机器人导航记忆问答：题面带开始时间、current time 与三维位置，官方答案含三维坐标和分钟数；"
            "当前四种算法的 HSGG 场景图只有 2D 框、属性、层次、2D 关系与视频帧时间轴，没有 SLAM 三维位姿和时钟映射。",
            "因此 position/time/duration 的未解析率预计较高，反映的是当前二维场景图数据缺少对应模态；"
            "binary/text 共 9 题可作为图可支持题型的直接对比。",
            "平均工具调用、get_frame、LLM 调用、耗时、tokens 只在成功完成的问答上统计；binary/text 准确率以对应题型全部题数为分母，运行失败计错。",
            "工具调用次数包含模型请求但被拒绝的调用（超出每轮 2 个上限或参数非法）；初始 graph_overview 概览不计入。",
            "text 题的参考文本取自官方 answers.text / text_answer；官方原始 eval.py 对 text 题跳过，本评测补充模型裁判。",
        ],
        "algorithms": algorithms,
    }
    _write_report(out_dir, summary, rows, runs)
    (out_dir / "qa_public_results.json").write_text(json.dumps({"summary": summary, "questions": rows, "runs": runs},
                                                                 ensure_ascii=False, indent=2), encoding="utf-8")
    compact_path = args.compact_out.resolve()
    compact_path.parent.mkdir(parents=True, exist_ok=True)
    matrix = []
    for index, row in enumerate(rows, 1):
        per_strategy = {}
        for strategy in args.strategies:
            match = next((r for r in runs if r["strategy"] == strategy and r["question_id"] == row["id"]), None)
            if match is None:
                per_strategy[strategy] = None
                continue
            score = match.get("score") or {}
            if match.get("error"):
                outcome = "运行失败"
            elif row["type"] in ("binary", "text"):
                outcome = "✓" if score.get("correct") else "✗"
            elif row["type"] in ("time", "duration"):
                outcome = (f"解析 ✓ 误差 {score['abs_error']:.2f}" if score.get("abs_error") is not None else "未解析")
            else:
                outcome = (f"解析 ✓ L2 {score['l2_error']:.2f}" if score.get("l2_error") is not None else "未解析")
            per_strategy[strategy] = {
                "outcome": outcome,
                "parsed": bool(score.get("parsed")),
                "correct": score.get("correct"),
                "abs_error": score.get("abs_error"),
                "l2_error": score.get("l2_error"),
                "prediction": score.get("prediction"),
                "reason": score.get("reason", ""),
                "answer": match.get("answer", ""),
                "tool_calls": match.get("tool_calls", 0),
                "get_frame_calls": match.get("get_frame_calls", 0),
            }
        matrix.append({
            "index": index, "id": row["id"], "type": row["type"],
            "question": row["question"], "answers": _answers(row),
            "results": per_strategy,
        })
    compact = {
        "summary": summary,
        "dataset_questions": [{k: row.get(k) for k in ("id", "type", "question", "answers_parsed", "text_answer", "answer_timestamp")}
                              for row in rows],
        "matrix": matrix,
    }
    compact_path.write_text(json.dumps(compact, ensure_ascii=False, indent=2), encoding="utf-8")

    print("", flush=True)
    print("算法\t完成\tbinary\ttext\tbinary+text\ttime解析\tposition解析\t平均工具\tavg_get_frame\tavg_LLM\tavg耗时\ttokens\t失败", flush=True)
    for a in algorithms:
        def pct(x):
            return "—" if x is None else f"{x*100:.1f}%"
        print(f"{a['label']}\t{a['completed']}/{a['total']}\t{pct(a['binary_accuracy'])}\t{pct(a['text_accuracy'])}\t"
              f"{pct(a['answerable_accuracy'])}\t{a['time_parsed']}/{a['time_total']}\t{a['position_parsed']}/{a['position_total']}\t"
              f"{a['avg_tool_calls']}\t{a['avg_get_frame_calls']}\t{a['avg_llm_calls']}\t{a['avg_latency_seconds']}\t"
              f"{int(a['avg_total_tokens'])}\t{a['failures']}", flush=True)
    print("", flush=True)
    print(f"结果已保存: {out_dir / 'qa_public_results.json'}", flush=True)
    print(f"报告: {out_dir / 'qa_public_report.md'}", flush=True)
    print(f"紧凑结果: {compact_path}", flush=True)


if __name__ == "__main__":
    main()
