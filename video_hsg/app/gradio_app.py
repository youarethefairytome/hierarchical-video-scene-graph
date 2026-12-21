"""层次化视频场景图 Demo。

所有标签页使用顶部统一选择的视频；没有对应场景图时显示待处理。
页面只读取绑定的预处理 JSON，不重新跑 HSGG，也不把跟踪算法写进界面回调。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import gradio as gr
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
LAYERED_JS = (ROOT / "app" / "layered_view.js").read_text(encoding="utf-8")
TIMELINE_JS = (ROOT / "app" / "timeline_view.js").read_text(encoding="utf-8")
TIMELINE_HTML = """
<div class="stage">
  <canvas></canvas>
  <button class="reset" type="button">复位视角</button>
  <label class="hide-text"><input class="hide-labels" type="checkbox"> 不显示文字</label>
  <div class="hud">拖动旋转，滚轮缩放，点击节点。底部进度条移动 X 轴并放大到该帧。</div>
  <div class="scrub">
    <span>X</span>
    <input class="x-slider" type="range" min="0" max="1" value="0" step="1">
    <span class="x-readout">全段</span>
  </div>
</div>
"""
TIMELINE_CSS = """
.stage { position: relative; height: 720px; background: #f7f8fb; border-radius: 12px; overflow: hidden; }
canvas { width: 100%; height: calc(100% - 56px); display: block; touch-action: none; cursor: grab; }
.reset { position: absolute; top: 10px; right: 10px; border: 0; border-radius: 8px; padding: 6px 10px; background: #1f4e79; color: white; cursor: pointer; }
.hide-text { position: absolute; top: 10px; left: 12px; background: rgba(255,255,255,0.92); border-radius: 8px; padding: 6px 10px; font-size: 13px; color: #1f2937; cursor: pointer; }
.hud { position: absolute; left: 12px; bottom: 64px; max-width: 52%; background: rgba(255,255,255,0.92); border-radius: 10px; padding: 8px 10px; font-size: 13px; line-height: 1.45; color: #1f2937; }
.scrub { position: absolute; left: 12px; right: 12px; bottom: 10px; display: flex; align-items: center; gap: 10px; background: rgba(255,255,255,0.94); border-radius: 10px; padding: 8px 12px; }
.x-slider { flex: 1; }
.x-readout { min-width: 96px; font-size: 13px; color: #1f2937; }
"""
LAYERED_HTML = """
<div class="stage">
  <canvas></canvas>
  <button class="reset" type="button">复位视角</button>
  <label class="hide-text"><input class="hide-labels" type="checkbox"> 不显示文字</label>
  <div class="hud">拖动旋转，滚轮缩放，点击节点</div>
</div>
"""
LAYERED_CSS = """
.stage { position: relative; height: 640px; background: #fbfbfd; border-radius: 12px; overflow: hidden; }
canvas { width: 100%; height: 100%; display: block; touch-action: none; cursor: grab; }
.reset { position: absolute; top: 10px; right: 10px; border: 0; border-radius: 8px; padding: 6px 10px; background: #1f4e79; color: white; cursor: pointer; }
.hide-text { position: absolute; top: 10px; left: 12px; background: rgba(255,255,255,0.92); border-radius: 8px; padding: 6px 10px; font-size: 13px; color: #1f2937; cursor: pointer; }
.hud { position: absolute; left: 12px; bottom: 12px; max-width: 46%; background: rgba(255,255,255,0.92); border-radius: 10px; padding: 8px 10px; font-size: 13px; line-height: 1.45; color: #1f2937; }
"""

from video_hsg.query.search import ENTITY_COLUMNS
from video_hsg.service import ENTITY_TABLE_COLUMNS, RELATION_TABLE_COLUMNS, DemoSession
from video_hsg.analysis import AnalysisWorkspace
from video_hsg.video_workspace import VideoSceneRegistry
from analysis_tab import build_analysis_tab
from question_tab import build_question_panel
from ui_theme import APP_CSS, app_header, build_theme

def _table(rows: list[list], columns: list[str]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows, columns=columns)


def _pack(view: dict):
    return (
        view["info"],
        view["frame"],
        view["layered"],
        view["timeline"],
        view["clip_graph"],
        view["video_graph"],
        _table(view["entities"], ENTITY_TABLE_COLUMNS),
        _table(view["relations"], RELATION_TABLE_COLUMNS),
        view["clip_text"],
    )


def _ablation_frame(session: DemoSession | None) -> pd.DataFrame:
    columns = [
        ("method", "方法"),
        ("tracks", "轨迹数"),
        ("confirmed", "确认轨迹"),
        ("mean_length", "平均长度"),
        ("median_length", "中位长度"),
        ("max_length", "最长"),
        ("singleton_ratio", "碎片比例"),
        ("observations", "观测数"),
        ("accepted_matches", "接受匹配"),
        ("mean_iou", "平均IoU"),
        ("mean_attribute", "平均属性分"),
        ("mean_hierarchy", "平均层次分"),
        ("mean_relation", "平均关系分"),
        ("mean_total", "平均总分"),
    ]
    rows = []
    items = (session.bundle.get("ablation") or []) if session else []
    for item in items:
        rows.append([item.get(key, "") for key, _ in columns])
    return pd.DataFrame(rows, columns=[title for _, title in columns])


def _algorithm_comparison_frame(session: DemoSession | None) -> pd.DataFrame:
    columns = [
        ("algorithm", "关联算法"),
        ("evaluated_frames", "评测帧数"),
        ("detection_count", "检测数"),
        ("observations", "观测数"),
        ("tracks", "轨迹数"),
        ("confirmed", "轨迹≥2观测数"),
        ("mean_length", "平均轨迹长度"),
        ("singleton_ratio", "单观测轨迹比例"),
        ("link_disagreement_percent", "关联差异率 vs Hungarian (%)"),
        ("link_disagreements", "不同关联连接数"),
        ("accepted_matches", "接受匹配"),
        ("runtime_median_seconds", "整段耗时中位数/秒（3次）"),
    ]
    items = (session.bundle.get("algorithm_comparison") or []) if session else []
    rows = [[item.get(key, "") for key, _ in columns] for item in items]
    return pd.DataFrame(rows, columns=[title for _, title in columns])


KITTI_STRATEGY_LABELS = {
    "hungarian": "Hungarian",
    "greedy": "Greedy 贪心",
    "min_cost_flow_global": "Min-Cost Flow 全局",
    "kalman_reid": "Kalman + ReID",
}
KITTI_CLASS_LABELS = {"car": "汽车 (car)", "pedestrian": "行人 (pedestrian)"}


def _kitti_report() -> dict | None:
    path = ROOT / "data" / "kitti_tracking" / "trackeval" / "kitti_eval_report.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _kitti_metrics_frame(report: dict | None) -> pd.DataFrame:
    columns = ["关联算法", "类别", "HOTA", "DetA", "AssA", "IDF1", "MOTA"]
    rows = []
    if report:
        for key, label in KITTI_STRATEGY_LABELS.items():
            node = report.get("results", {}).get(key, {})
            for cls in ("car", "pedestrian"):
                m = node.get(cls)
                if not m:
                    continue
                rows.append([
                    label, KITTI_CLASS_LABELS[cls],
                    round(m.get("HOTA", 0), 3), round(m.get("DetA", 0), 3),
                    round(m.get("AssA", 0), 3), round(m.get("IDF1", 0), 3),
                    round(m.get("MOTA", 0), 2),
                ])
    return pd.DataFrame(rows, columns=columns)


def _kitti_runtime_frame(report: dict | None) -> pd.DataFrame:
    columns = ["关联算法", "累计耗时/秒（21序列）", "峰值内存/MB"]
    rows = []
    if report:
        timing = report.get("timing", {})
        for key, label in KITTI_STRATEGY_LABELS.items():
            t = timing.get(key)
            if not t:
                continue
            rows.append([label, round(t.get("seconds", 0), 1), round(t.get("peak_mb", 0))])
    return pd.DataFrame(rows, columns=columns)


def _kitti_text(report: dict | None) -> str:
    if not report:
        return ("## KITTI 跟踪基准\n\n结果不可用；请先运行 "
                "`python scripts/eval_kitti_tracking.py --workers 6`。")
    n = len(report.get("sequences", []))
    wall = report.get("wall_seconds")
    wall_txt = f"，并行（6 workers）墙钟约 {wall:.0f} 秒" if isinstance(wall, (int, float)) else ""
    return f"""## KITTI 跟踪基准（官方 TrackEval）

在 **{n} 个 KITTI 训练序列**上，用官方 **TrackEval**（HOTA / CLEAR / Identity）评测 4 种关联策略，
类别为 `car` 与 `pedestrian`，检测来自公开的 **Regionlets** 公共检测{wall_txt}。

### 评测协议（先看这里）
- **置信度映射**：Regionlets 原始分数是负的 SVM margin，经 `sigmoid` 映射为置信度；阈值设为 `high=init=0.10`、`low=0.03`（HSGG 默认的 0.35/0.50 不适用于 SVM margin）。
- **无语义上下文**：KITTI 只提供边界框+类别，因此这里评测的是**几何+类别**的关联核心，而非完整的 HSGG 层次方法（属性/层次/关系为空）。
- **无外观 ReID**：Kalman+ReID 使用现有语义上下文（此处为空），未使用额外训练的外观嵌入模型。
- HOTA/DetA/AssA 为 19 个 IoU 阈值（0.05…0.95）上的均值；IDF1/MOTA 取阈值 0.5。

### 解读
1. **绝对分数偏低是预期内的**：DetA≈0.12（car）说明瓶颈在**检测质量**——Regionlets 公共检测噪声大、假阳性多，且保留了约 78% 的检测；MOTA 为很大的负值即 FP≫GT。这不是跟踪器 bug，而是「给定检测」协议下未做激进过滤、也无外观重识别的结果。**car 是可靠类别**；pedestrian 的 IDF1≈0.02，因其检测几乎被假阳性淹没（如 seq0000：13588 检测 vs 22 真值），参考价值低。
2. **相对排名（有用的信号）**：`Kalman+ReID > Greedy ≈ Hungarian > Min-Cost Flow 全局`。运动预测（Kalman）最能维持身份一致（AssA、IDF1 最高）。
3. **全局 MCF 在 KITTI 上反而最差——与 NAVQA 相反**：其「覆盖所有可进入检测 + 最大化整段链接相似度」的目标，在检测密集且噪声大时会**过度连接**、把不同物体合并成一条轨迹（身份切换增多）。NAVQA（every10 稀疏采样）上它能有益地补洞；KITTI 密集场景下则过连接，AssA 跌到约 0.25。
4. **算力/可扩展性**：全局 MCF 比 Hungarian **慢约 6.4 倍**、**内存约 2.8 倍**（全局 LP/HiGHS 在长密集序列上扩展性差，如 seq0019 约 389 秒/1.6 GB）；逐帧方法（Hungarian/Greedy/Kalman）近似线性扩展。

> 复现：`python scripts/eval_kitti_tracking.py --workers 6`；原始数据见 `data/kitti_tracking/trackeval/kitti_eval_report.json`。
"""


def _qa_eval_report() -> dict | None:
    for name in ("nextqa_public_sample300_eval.json", "openeqa_public_sample300_eval.json",
                 "navqa_public_seq0_eval.json"):
        path = ROOT / "eval_results" / name
        if not path.is_file():
            continue
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(report, dict) and report.get("summary"):
            return report
    return None


def _qa_is_openeqa(report: dict | None) -> bool:
    summary = (report or {}).get("summary", {})
    return bool(summary.get("sampling") and "category_counts" in summary)


def _qa_is_nextqa(report: dict | None) -> bool:
    summary = (report or {}).get("summary", {})
    return summary.get("dataset") == "NExT-QA"


def _qa_pct(value) -> str:
    return "—" if value is None else f"{value * 100:.1f}%"


def _qa_num(value) -> str:
    return "—" if value is None else str(value)


def _qa_eval_frame(report: dict | None) -> pd.DataFrame:
    rows = []
    if _qa_is_nextqa(report):
        columns = [
            ("label", "关联算法"),
            ("correct_total", "正确/总数"),
            ("accuracy", "五选一准确率"),
            ("accuracy_completed", "完成题准确率"),
            ("completed_total", "完成/总数"),
            ("failures", "失败题数"),
        ]
        for item in report.get("summary", {}).get("algorithms", []):
            rows.append([
                item.get("label", item.get("strategy", "")),
                f"{item.get('correct', 0)}/{item.get('total', 0)}",
                _qa_pct(item.get("accuracy")),
                _qa_pct(item.get("accuracy_completed")),
                f"{item.get('completed', 0)}/{item.get('total', 0)}",
                item.get("failures", 0),
            ])
        return pd.DataFrame(rows, columns=[title for _, title in columns])
    if _qa_is_openeqa(report):
        columns = [
            ("label", "关联算法"),
            ("completed_total", "完成/总数"),
            ("normalized", "归一化分数 (0–100)"),
            ("raw_mean", "原始均分 (1–5)"),
            ("good_rate", "好答案率 (≥4)"),
            ("exact_rate", "完全匹配率 (=5)"),
            ("distribution", "分数分布 1/2/3/4/5"),
            ("failures", "失败题数"),
            ("judge_errors", "裁判失败"),
        ]
        for item in report.get("summary", {}).get("algorithms", []):
            dist = item.get("score_distribution") or {}
            rows.append([
                item.get("label", item.get("strategy", "")),
                f"{item.get('completed', 0)}/{item.get('total', 0)}",
                _qa_num(item.get("normalized_score")),
                _qa_num(item.get("raw_mean_score")),
                _qa_pct(item.get("good_rate")),
                _qa_pct(item.get("exact_rate")),
                "/".join(str(dist.get(str(k), 0)) for k in (1, 2, 3, 4, 5)),
                item.get("failures", 0),
                item.get("judge_errors", 0),
            ])
        return pd.DataFrame(rows, columns=[title for _, title in columns])
    columns = [
        ("label", "关联算法"),
        ("completed_total", "完成/总数"),
        ("binary", "binary 准确率 (n=4)"),
        ("text", "text 裁判准确率 (n=5)"),
        ("answerable", "binary+text (n=9)"),
        ("time", "time 解析/7"),
        ("time_mae", "time MAE(分钟)"),
        ("duration", "duration 解析/2"),
        ("duration_mae", "duration MAE(分钟)"),
        ("position", "position 解析/12"),
        ("position_l2", "position L2 误差"),
        ("failures", "失败题数"),
    ]
    if report:
        for item in report.get("summary", {}).get("algorithms", []):
            rows.append([
                item.get("label", item.get("strategy", "")),
                f"{item.get('completed', 0)}/{item.get('total', 0)}",
                _qa_pct(item.get("binary_accuracy")),
                _qa_pct(item.get("text_accuracy")),
                _qa_pct(item.get("answerable_accuracy")),
                f"{item.get('time_parsed', 0)}/{item.get('time_total', 0)}",
                _qa_num(item.get("time_mae_minutes")),
                f"{item.get('duration_parsed', 0)}/{item.get('duration_total', 0)}",
                _qa_num(item.get("duration_mae_minutes")),
                f"{item.get('position_parsed', 0)}/{item.get('position_total', 0)}",
                _qa_num(item.get("position_mean_l2")),
                item.get("failures", 0),
            ])
    return pd.DataFrame(rows, columns=[title for _, title in columns])


NEXTQA_TYPE_LABELS = {
    "CW": "CW 因果 why", "CH": "CH 因果 how", "TN": "TN 时序 next", "TC": "TC 时序 earlier",
    "TP": "TP 时序 after", "DO": "DO 描述物体", "DL": "DL 描述位置", "DC": "DC 描述属性/计数",
    "causal": "因果大类（CW+CH）", "temporal": "时序大类（TN+TC+TP）", "descriptive": "描述大类（DO+DL+DC）",
}


def _qa_category_frame(report: dict | None) -> pd.DataFrame:
    algorithms = (report or {}).get("summary", {}).get("algorithms", [])
    labels = [item.get("label", item.get("strategy", "")) for item in algorithms]
    columns = ["类别", "题数", *labels]
    rows = []
    if _qa_is_nextqa(report):
        summary = report.get("summary", {})
        counts = summary.get("type_counts") or {}
        for code in report.get("types") or [c for c in NEXTQA_TYPE_LABELS if c not in ("causal", "temporal", "descriptive") and counts.get(c)]:
            cells = []
            for item in algorithms:
                value = ((item.get("type_scores") or {}).get(code) or {}).get("accuracy")
                cells.append(_qa_pct(value))
            rows.append([NEXTQA_TYPE_LABELS.get(code, code), counts.get(code, 0), *cells])
        group_counts = summary.get("group_counts") or {}
        for group in ("causal", "temporal", "descriptive"):
            if not group_counts.get(group):
                continue
            cells = []
            for item in algorithms:
                value = ((item.get("group_scores") or {}).get(group) or {}).get("accuracy")
                cells.append(_qa_pct(value))
            rows.append([NEXTQA_TYPE_LABELS.get(group, group), group_counts.get(group, 0), *cells])
    elif _qa_is_openeqa(report):
        counts = report.get("category_counts") or {}
        for category in report.get("categories") or []:
            cells = []
            for item in algorithms:
                value = ((item.get("category_scores") or {}).get(category) or {}).get("normalized_score")
                cells.append("—" if value is None else value)
            rows.append([category, counts.get(category, 0), *cells])
    return pd.DataFrame(rows, columns=columns)


def _qa_tool_frame(report: dict | None) -> pd.DataFrame:
    columns = [
        ("label", "关联算法"),
        ("tools", "平均工具调用"),
        ("search", "search_graph"),
        ("node", "get_node"),
        ("frame", "get_frame"),
        ("overview", "graph_overview"),
        ("avg_frame", "平均 get_frame"),
        ("total_frame", "get_frame 总次数"),
        ("frame_rate", "含 get_frame 比例"),
        ("llm", "平均 LLM 调用"),
        ("latency", "平均耗时/秒"),
        ("tokens", "平均 tokens"),
    ]
    rows = []
    if report:
        for item in report.get("summary", {}).get("algorithms", []):
            avg = item.get("tool_name_avg") or {}
            rows.append([
                item.get("label", item.get("strategy", "")),
                item.get("avg_tool_calls", 0),
                avg.get("search_graph", 0),
                avg.get("get_node", 0),
                avg.get("get_frame", 0),
                avg.get("graph_overview", 0),
                item.get("avg_get_frame_calls", 0),
                item.get("total_get_frame_calls", 0),
                f"{item.get('get_frame_question_rate', 0) * 100:.0f}%",
                item.get("avg_llm_calls", 0),
                item.get("avg_latency_seconds", 0),
                int(item.get("avg_total_tokens", 0)),
            ])
    return pd.DataFrame(rows, columns=[title for _, title in columns])


def _qa_eval_matrix_frame(report: dict | None) -> pd.DataFrame:
    if not report:
        return pd.DataFrame(columns=["序号", "题型", "问题"])
    algorithms = report.get("summary", {}).get("algorithms", [])
    labels = [(item.get("strategy"), item.get("label", "")) for item in algorithms]
    if _qa_is_nextqa(report):
        columns = ["序号", "题型", "视频", "问题", "正确答案", *[label for _, label in labels]]
        rows = []
        for item in report.get("matrix", []):
            cells = []
            for strategy, _ in labels:
                record = (item.get("results") or {}).get(strategy) or {}
                if record.get("error"):
                    cells.append("失败")
                elif record.get("option"):
                    cells.append(f"{record.get('option')}{'✓' if record.get('correct') else '✗'}")
                else:
                    cells.append("—")
            answer = f"{item.get('answer_letter', '')}. {item.get('answer_text', '')}"
            rows.append([item.get("index", ""), item.get("type", ""), item.get("video", ""),
                         str(item.get("question", "")), answer, *cells])
        return pd.DataFrame(rows, columns=columns)
    if _qa_is_openeqa(report):
        columns = ["序号", "类别", "场景", "问题", *[label for _, label in labels]]
        rows = []
        for item in report.get("matrix", []):
            cells = []
            for strategy, _ in labels:
                record = (item.get("results") or {}).get(strategy) or {}
                if record.get("error"):
                    cells.append("运行失败")
                elif record.get("score") is None:
                    cells.append("—")
                else:
                    cells.append(f"{record.get('score')} 分")
            rows.append([item.get("index", ""), item.get("category", ""), item.get("episode", ""),
                         str(item.get("question", "")), *cells])
        return pd.DataFrame(rows, columns=columns)
    columns = ["序号", "题型", "问题", *[label for _, label in labels]]
    rows = []
    for item in report.get("matrix", []):
        cells = []
        for strategy, _ in labels:
            record = (item.get("results") or {}).get(strategy) or {}
            cells.append(record.get("outcome", "—"))
        question = str(item.get("question", "")).split("\n")[-1]
        rows.append([item.get("index", ""), item.get("type", ""), question, *cells])
    return pd.DataFrame(rows, columns=columns)


def _qa_eval_text(report: dict | None) -> str:
    if not report:
        return ("## 四算法公开题库问答对比\n\n结果不可用；请先运行 "
                "`python scripts/eval_nextqa_public.py --workers 16 --search-rounds 5 --retries 3`。")
    summary = report.get("summary", {})
    if _qa_is_nextqa(report):
        counts = summary.get("type_counts") or {}
        type_text = "、".join(f"{code} {count}" for code, count in counts.items())
        group_counts = summary.get("group_counts") or {}
        group_text = "、".join(f"{name} {group_counts.get(name, 0)}" for name in ("causal", "temporal", "descriptive"))
        return f"""## 四算法公开题库问答对比（NExT-QA val 分层抽样 300 题，五选一）

- 题目：公开数据集 **NExT-QA val**（官方 `val.csv`，共 {summary.get('val_videos', 0)} 个视频 / {summary.get('val_rows', 0)} 道题；本地 `data/nextqa/val.csv`）。保留本地 HSGG 帧数 ≥ {summary.get('min_frames', 0)} 的视频（{summary.get('usable_videos', 0)} 个视频 / {summary.get('usable_questions', 0)} 题），按 8 个题型分层抽取 **{summary.get('question_count', 0)} 题**（seed={summary.get('seed')}），覆盖 {summary.get('scene_count', 0)} 个视频。题型分布：{type_text}；合并为：{group_text}。
- 评测：同一模型 `{summary.get('model', '')}`，四种关联算法各独立回答 300 题（共 1200 次问答），每题新建图检索上下文，最多 **{summary.get('search_rounds', 0)} 轮**检索、每轮最多 2 个有效工具调用，并发 {summary.get('workers', 0)}，评测时间 {summary.get('generated_at', '')}。
- **方法更新**：Kalman + ReID + Hungarian 在逐帧卡尔曼关联后增加轨迹级全局重连：对碎片轨迹尾部与另一轨迹头部按尾部速度外推几何，并联合属性 token、父子层次与关系签名计算相似度，用全局一对一匹配串联碎片（最大间隔 6 个采样帧）；231 个场景总轨迹数从 89,678 降到 77,296。其余三种关联策略保持原实现。
- 判分：NExT-QA 官方五选一精确匹配。题干后给出 A–E 五个候选项，模型输出选项字母，与官方 `answer` 下标比对；准确率 = 正确题数 / 300，随机猜测基线 20%。
- **数据与视频**：570 个 val 原始视频已下载到 `data/nextqa/videos/`（约 2.49 GB）；已按 HSGG 源帧号抽取 9,824 张关键帧到 `data/nextqa/keyframes/`，并生成 `data/nextqa/keyframe_index.json` 检索索引，可用 `scripts/search_nextqa_keyframes.py` 按标签/属性文本检索关键帧并与原视频时间戳对齐。
- **限制**：本地场景图来自 HSGG 每 30 帧采样（25fps 下约 1.2 秒一帧），纯图问答看不到原视频画面、音频和动作细节；因果与时序题占比高，描述类题与当前图能力更匹配。
- 工具调用、`get_frame` 次数等指标在成功完成的问答上统计；不计自动附加的初始 `graph_overview` 概览。
"""
    if _qa_is_openeqa(report):
        counts = summary.get("category_counts") or {}
        category_text = "、".join(f"{name} {count}" for name, count in counts.items())
        dataset_counts = summary.get("dataset_counts") or {}
        dataset_text = "、".join(f"{name} {count}" for name, count in dataset_counts.items())
        return f"""## 四算法公开题库问答对比（OpenEQA 分层抽样 300 题）

- 题目：公开数据集 **OpenEQA v0**（`facebookresearch/open-eqa` 的 `data/open-eqa-v0.json`，共 {summary.get('total_questions', 0)} 题）；按 7 个 category 分层配额随机抽取 **{summary.get('question_count', 0)} 题**（seed={summary.get('seed')}），覆盖 {summary.get('scene_count', 0)} 个场景（{dataset_text}）。类别分布：{category_text}。
- 模型 `{summary.get('model', '')}`，四种算法各独立问答 300 题（共 1200 次问答），每题新建图检索上下文，并发 {summary.get('workers', 0)}，评测时间 {summary.get('generated_at', '')}。
- 判分按 OpenEQA 官方 LLM-Match 口径：有 `extra_answers` 的题用官方 `mmbench-extra` 提示词，其余用官方 `mmbench` 提示词，由同一模型裁判给出 1–5 分；最终归一化分数 = `100 × (clip(score,1,5)−1)/4`，即 1 分=0、2 分=25、3 分=50、4 分=75、5 分=100。问答运行失败按 1 分计（0 分）。
- **限制**：OpenEQA 是面向第一视角视频的具身问答，本地场景图来自 HSGG 每 2 帧采样的单帧场景图，缺少音频、连续运动与部分小物体细节；裁判使用同一本地模型（temperature=0），分数主要用于四种算法之间的相对比较。
- 工具调用、`get_frame` 次数等指标在成功完成的问答上统计；不计自动附加的初始 `graph_overview` 概览。
"""
    return f"""## 四算法公开题库问答对比（NavQA seq0，30 题）

- 题目：公开数据集 **NavQA Revised**（`Qiuchen-Wang/NavQA_Revised`，revision `{summary.get('source_revision', '')}`）中 `seq_id=0` 的全部 30 道题，题面与官方答案未改动；`position` 12、`time` 7、`text` 5、`binary` 4、`duration` 2。
- 模型 `{summary.get('model', '')}`，四种算法各独立问答 30 题，每题新建图检索上下文，并发 {summary.get('workers', 0)}，评测时间 {summary.get('generated_at', '')}。
- 判分按 NavQA 官方题型口径：binary 对比官方 yes/no；text 由同一模型严格裁判对比官方参考答案；time/duration 计算分钟绝对误差；position 计算三维坐标 L2 误差。未给出可解析数值/坐标记为“未解析”，不计入误差均值，单独显示解析率。
- **限制**：NavQA 是机器人导航记忆问答，题面带时钟时间与三维位姿；当前场景图只有 2D 框、属性、层次、2D 关系与视频帧时间轴，没有 SLAM 位姿和时钟映射，因此 position/time/duration 大多无法解析；binary + text 共 9 题是图可支持的对比口径。
- 工具调用、`get_frame` 次数等指标在成功完成的问答上统计；不计自动附加的初始 `graph_overview` 概览。
"""


def _row_dict(row_value) -> dict | None:
    if row_value is None:
        return None
    if hasattr(row_value, "to_dict"):
        return row_value.to_dict()
    if isinstance(row_value, dict):
        return row_value
    if isinstance(row_value, (list, tuple)):
        return dict(zip(ENTITY_COLUMNS, row_value))
    return None


def build_demo(workspace: AnalysisWorkspace | None = None):
    workspace = workspace or AnalysisWorkspace(ROOT)
    registry = VideoSceneRegistry(workspace)
    benchmark_path = ROOT / "processed" / "navqa_seq0" / "scene_bundle.json"
    benchmark_session = DemoSession.load(benchmark_path) if benchmark_path.is_file() else None
    benchmark_comparison_text = (
        benchmark_session.summary.get("algorithm_comparison_text", "")
        if benchmark_session and benchmark_session.bundle.get("algorithm_comparison")
        else "CODa 全序列评测结果不可用；请先运行场景预处理。"
    )
    benchmark_comparison_table = _algorithm_comparison_frame(benchmark_session)
    kitti_report = _kitti_report()
    kitti_text = _kitti_text(kitti_report)
    kitti_metrics_table = _kitti_metrics_frame(kitti_report)
    kitti_runtime_table = _kitti_runtime_frame(kitti_report)
    qa_eval = _qa_eval_report()
    qa_eval_is_nextqa = _qa_is_nextqa(qa_eval)
    qa_eval_is_openeqa = (not qa_eval_is_nextqa) and _qa_is_openeqa(qa_eval)
    qa_source_label = ("NExT-QA val 分层 300 题（五选一）" if qa_eval_is_nextqa else
                       "OpenEQA 分层 300 题" if qa_eval_is_openeqa else "NavQA 公开题")
    qa_eval_text = _qa_eval_text(qa_eval)
    qa_eval_table = _qa_eval_frame(qa_eval)
    qa_category_table = _qa_category_frame(qa_eval)
    qa_tool_table = _qa_tool_frame(qa_eval)
    qa_eval_matrix = _qa_eval_matrix_frame(qa_eval)
    videos = workspace.videos()
    if not videos:
        raise ValueError("没有可用视频，请先运行 python scripts/prepare_nextqa_demo.py。")
    initial_id = videos[0]["id"]
    initial_scene = registry.get(initial_id)
    packed = _pack(initial_scene.view(0, show_boxes=initial_scene.has_graph))
    queue_id = "video-workspace"

    with gr.Blocks(title="层次化视频场景图", analytics_enabled=False) as demo:
        gr.HTML(app_header())
        with gr.Group(elem_id="global-video-selector"):
            video_picker = gr.Dropdown(
                choices=[(video["title"], video["id"]) for video in videos], value=initial_id,
                label="当前展示视频（所有页面同步）", elem_id="active-video")
            scene_notice = gr.Markdown(initial_scene.notice)
        highlight = gr.State([])
        search_origin = gr.State("")

        with gr.Tabs(elem_id="workspace-tabs", overflow_behavior="wrap"):
            with gr.Tab("视频理解与演示", elem_id="video-workspace"):
                analysis_panel = build_analysis_tab(workspace, video_picker, concurrency_id=queue_id,
                                                    scene_registry=registry)
                with gr.Group(elem_id="qa-workspace", elem_classes="surface-card"):
                    question_panel = build_question_panel(workspace, video_picker, analysis_panel, concurrency_id=queue_id)
            with gr.Tab("当前帧"):
                info = gr.Markdown(packed[0])
                with gr.Row():
                    frame_slider = gr.Slider(minimum=0, maximum=max(initial_scene.n_frames - 1, 1),
                                             step=1, value=0, label="采样 / 预览帧")
                    play = gr.Checkbox(value=False, label="播放")
                    show_boxes = gr.Checkbox(value=initial_scene.has_graph, interactive=initial_scene.has_graph,
                                             label="显示当前视频的识别框")
                    show_parts = gr.Checkbox(value=False, interactive=initial_scene.has_graph, label="显示部件")
                movie = gr.Video(value=initial_scene.video_file(initial_scene.has_graph), label="当前选择的视频",
                                 interactive=False, autoplay=False, loop=True, height=360)
                with gr.Row():
                    frame_image = gr.Image(value=packed[1], type="pil", label="当前视频画面", interactive=False)
                    frame_graph = gr.HTML(value=packed[2], html_template=LAYERED_HTML,
                                          css_template=LAYERED_CSS, js_on_load=LAYERED_JS,
                                          min_height=640, label="当前视频的五层场景图")
                with gr.Row():
                    entity_table = gr.Dataframe(value=packed[6], label="当前帧实体", interactive=False,
                                                max_height=280, wrap=True)
                    relation_table = gr.Dataframe(value=packed[7], label="当前帧关系", interactive=False,
                                                  max_height=280, wrap=True)
            with gr.Tab("全视频三层"):
                gr.Markdown("展示顶部所选视频的三层图。X 为时间，Z 从上到下为 L1、L2、L3；Y 为画面里的左右位置。读取当前视频已绑定的 HSGG 结果。")
                whole_timeline = gr.HTML(value=initial_scene.timeline_json(), html_template=TIMELINE_HTML,
                                         css_template=TIMELINE_CSS, js_on_load=TIMELINE_JS, min_height=720)
            with gr.Tab("时间层次"):
                timeline = gr.Image(value=packed[3], type="pil", label="当前视频的轨迹时间线", interactive=False)
                clip_text = gr.Markdown(packed[8])
                with gr.Row():
                    clip_graph = gr.Image(value=packed[4], type="pil", label="ClipGraph", interactive=False)
                    video_graph = gr.Image(value=packed[5], type="pil", label="VideoGraph", interactive=False)
            with gr.Tab("查询"):
                gr.Markdown("查询范围为顶部选择的视频，可查实体、轨迹、关系或事件。查询数据来自已绑定的 HSGG 预处理结果。")
                with gr.Row():
                    query = gr.Textbox(label="查询", placeholder="输入类别、轨迹号、关系或动作", scale=3)
                    kind = gr.Radio(choices=["全部", "实体", "关系", "事件"], value="全部", label="类型", scale=2)
                    search_button = gr.Button("查询", scale=1)
                with gr.Row():
                    label_buttons = []
                    labels = initial_scene.top_labels[:8]
                    for index in range(8):
                        label_buttons.append(gr.Button(labels[index] if index < len(labels) else "",
                                                       visible=index < len(labels), scale=0))
                results = gr.Dataframe(value=_table([], ENTITY_COLUMNS), label="查询结果（点击一行跳到起始帧）",
                                       interactive=False, max_height=360, wrap=True, show_search="filter")
            with gr.Tab("比较与 Neo4j"):
                comparison = gr.Markdown(initial_scene.comparison)
                ablation = gr.Dataframe(value=_ablation_frame(initial_scene.session), label="当前视频的关联消融",
                                        interactive=False, wrap=True)
                neo4j = gr.Markdown(initial_scene.neo4j_text)
            with gr.Tab("算法比较"):
                algorithm_comparison_text = gr.Markdown(benchmark_comparison_text)
                algorithm_comparison = gr.Dataframe(
                    value=benchmark_comparison_table,
                    label="CODa NAVQA seq0 全序列算法对比（固定评测集）",
                    interactive=False,
                    wrap=True,
                )
            with gr.Tab("问答对比"):
                gr.Markdown(qa_eval_text)
                qa_total_label = (f"{qa_source_label}准确率" if qa_eval_is_nextqa else
                                  f"{qa_source_label}总分（OpenEQA 官方 LLM-Match）" if qa_eval_is_openeqa else
                                  f"{qa_source_label}官方题型指标（seq0，30 题）")
                qa_category_label = (f"{qa_source_label}按题型准确率" if qa_eval_is_nextqa else
                                     f"{qa_source_label}按类别归一化分数")
                gr.Dataframe(value=qa_eval_table, label=qa_total_label, interactive=False, wrap=True)
                if qa_eval_is_nextqa or qa_eval_is_openeqa:
                    gr.Dataframe(value=qa_category_table, label=qa_category_label,
                                 interactive=False, wrap=True)
                gr.Dataframe(value=qa_tool_table, label=f"{qa_source_label}工具与调用指标",
                             interactive=False, wrap=True)
                gr.Dataframe(value=qa_eval_matrix, label=f"{qa_source_label}分题结果",
                             interactive=False, wrap=True)
            with gr.Tab("KITTI 基准"):
                gr.Markdown(kitti_text)
                gr.Dataframe(value=kitti_metrics_table,
                             label="KITTI 跟踪指标（21 序列合并，官方 TrackEval）",
                             interactive=False, wrap=True)
                gr.Dataframe(value=kitti_runtime_table,
                             label="耗时与内存（按策略累计）",
                             interactive=False, wrap=True)

        view_outputs = [info, frame_image, frame_graph, timeline, clip_graph, video_graph,
                        entity_table, relation_table, clip_text]
        scene_outputs = [scene_notice, frame_slider, play, show_boxes, show_parts, highlight, movie,
                         whole_timeline, comparison, ablation, neo4j, algorithm_comparison_text,
                         algorithm_comparison, query, kind, results, search_origin,
                         *label_buttons, *view_outputs]
        all_outputs = [*analysis_panel.selection_outputs, *scene_outputs, *question_panel.selection_outputs]

        def select_scene(video_id):
            scene = registry.get(video_id)
            labels = scene.top_labels[:8]
            buttons = [gr.update(value=labels[index] if index < len(labels) else "", visible=index < len(labels))
                       for index in range(len(label_buttons))]
            return (*analysis_panel.select_video(video_id), scene.notice,
                    gr.update(maximum=max(scene.n_frames - 1, 1), value=0), False,
                    gr.update(value=scene.has_graph, interactive=scene.has_graph),
                    gr.update(value=False, interactive=scene.has_graph), [], scene.video_file(scene.has_graph),
                    scene.timeline_json(), scene.comparison, _ablation_frame(scene.session), scene.neo4j_text,
                    benchmark_comparison_text, benchmark_comparison_table,
                    "", "全部", _table([], ENTITY_COLUMNS), "", *buttons,
                    *_pack(scene.view(0, show_boxes=scene.has_graph)), *question_panel.select_video(video_id))

        # 同一次响应更新全部页面；每个浏览器会话独立选择，不修改共享的 current_session。
        video_picker.change(select_scene, video_picker, all_outputs,
                            concurrency_limit=1, concurrency_id=queue_id, trigger_mode="always_last")
        demo.load(select_scene, video_picker, all_outputs, concurrency_id=queue_id, api_name="initialize_video")

        def refresh(video_id, frame_id, show_parts_value, show_boxes_value, highlight_value, playing):
            scene = registry.get(video_id)
            if playing and scene.has_graph:
                light = scene.frame_view(frame_id, bool(show_parts_value), highlight_value or [], show_boxes=bool(show_boxes_value))
                return (light["info"], light["frame"], scene.layered_json(int(frame_id)),
                        *[gr.update() for _ in range(len(view_outputs) - 3)])
            return _pack(scene.view(frame_id, bool(show_parts_value), highlight_value or [], show_boxes=bool(show_boxes_value)))

        controls = [video_picker, frame_slider, show_parts, show_boxes, highlight, play]
        frame_slider.change(refresh, controls, view_outputs, concurrency_id=queue_id)
        show_parts.input(refresh, controls, view_outputs, concurrency_id=queue_id)
        show_boxes.input(refresh, controls, view_outputs, concurrency_id=queue_id)

        def video_file(video_id, boxes):
            return registry.get(video_id).video_file(bool(boxes))

        show_boxes.input(video_file, [video_picker, show_boxes], movie, concurrency_id=queue_id)

        def tick(video_id, playing, frame_id):
            if not playing:
                return gr.update()
            return (int(frame_id) + 1) % registry.get(video_id).n_frames

        timer = gr.Timer(0.125, active=False)
        timer.tick(tick, [video_picker, play, frame_slider], frame_slider, concurrency_id=queue_id)
        play.change(lambda enabled: gr.update(active=bool(enabled)), play, timer, queue=False)

        def do_search(video_id, text, kind_value):
            return _table(registry.get(video_id).search(text or "", kind_value), ENTITY_COLUMNS), video_id

        search_button.click(do_search, [video_picker, query, kind], [results, search_origin], concurrency_id=queue_id)
        query.submit(do_search, [video_picker, query, kind], [results, search_origin], concurrency_id=queue_id)

        def quick_search(video_id, label):
            return label, "实体", _table(registry.get(video_id).search(label, "实体"), ENTITY_COLUMNS), video_id

        for button in label_buttons:
            button.click(quick_search, [video_picker, button], [query, kind, results, search_origin], concurrency_id=queue_id)

        def jump(video_id, origin_video, show_parts_value, show_boxes_value, evt: gr.SelectData):
            scene = registry.get(video_id)
            data = _row_dict(evt.row_value)
            if origin_video != video_id or not scene.has_graph or not data or "起始采样帧" not in data:
                return tuple(gr.update() for _ in range(3 + len(view_outputs)))
            start = int(data["起始采样帧"])
            selected = [item for item in (data.get("主体轨迹"), data.get("客体轨迹")) if item and item != "-"]
            return False, start, selected, *_pack(scene.view(start, bool(show_parts_value), selected,
                                                           show_boxes=bool(show_boxes_value)))

        results.select(jump, [video_picker, search_origin, show_parts, show_boxes],
                       [play, frame_slider, highlight, *view_outputs], concurrency_id=queue_id)
    return demo


def main():
    demo = build_demo()
    demo.launch(server_name="127.0.0.1", server_port=7860, theme=build_theme(), css=APP_CSS, footer_links=[],
                blocked_paths=[str(ROOT / ".env")])


if __name__ == "__main__":
    main()
