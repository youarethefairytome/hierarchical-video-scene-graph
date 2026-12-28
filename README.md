# 面向长视频理解的层次化视频场景图生成

**Hierarchical Video Scene Graph Generation for Long-Video Understanding**

[![tests](https://github.com/youarethefairytome/hierarchical-video-scene-graph/actions/workflows/tests.yml/badge.svg)](https://github.com/youarethefairytome/hierarchical-video-scene-graph/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue)](video_hsg/requirements.txt)

> 课程项目 · 计算机图形学（三维视觉与视频理解）· 中南大学计算机学院
> 小组：云朵组 · 成员：刘洪宇、朱一鸣、王思翰 · 周期：2026.09–2026.12

单帧空间场景图沿用已有 HSGG 输出，**本项目只做时间层**：把逐帧的孤立场景图接成跨帧可追踪、可检索、可问答的层次化视频场景图，并用公开基准检验关联质量。

The single-frame spatial scene graph is taken from existing HSGG outputs. **This project builds only the temporal layer**: linking isolated per-frame graphs into a trackable, searchable, question-answerable hierarchical video scene graph, with association quality validated on public benchmarks.

---

## 1. 解决什么问题 / Problem

长视频理解有四个结构性难题：

| 难题 | 本项目的处理 |
| --- | --- |
| 逐帧识别结果**没有跨帧身份** | 7 维加权相似度 + 两阶段关联 + 轨迹生命周期 |
| 长视频**实体爆炸、检索失焦** | 四层表示（Frame → Track → Clip → Video）与时间聚合 |
| 关系与属性**逐帧抖动** | 时间平滑、TTL、主导关系判定、事件抽取 |
| 视频问答**幻觉、不可核验** | 只读场景图的工具式检索问答，答案附 `node_ids` 证据 |

## 2. 架构 / Architecture

```text
HSGG 单帧 JSON（已有，不修改）
  └─ Frame HSG ── 实体 / 属性 / 父子层次 / 关系
       └─ 跨帧关联（track_id）── 4 种可选策略
            └─ 时间关系 + 事件
                 └─ ClipGraph
                      └─ VideoGraph
                           └─ 实体 / 关系 / 事件检索 → 工具式问答 → Gradio
```

四种关联策略（同一套权重与门控，可公平对比）：

- `hungarian` —— 逐帧两阶段匈牙利匹配（基线）
- `greedy` —— 逐帧贪心匹配
- `min_cost_flow_global` —— 序列级最小费用流全局关联
- `kalman_reid` —— 卡尔曼预测 + 两阶段匈牙利，**并叠加轨迹级全局重连（ReID Stitching）**

## 3. 关键结果 / Key results

### 3.1 KITTI Tracking —— 关联质量（21 个训练序列，官方 TrackEval）

协议：Regionlets 公共检测，`conf = sigmoid(margin)`，`high = init = 0.10`、`low = 0.03`，仅 Car/Van/Pedestrian；HOTA/DetA/AssA 取 19 个 IoU 阈值均值，IDF1/MOTA 取阈值 0.5。

**car**（可靠比较类）

| 策略 | HOTA | DetA | **AssA** | IDF1 | MOTA |
| --- | --- | --- | --- | --- | --- |
| **kalman（逐帧）** | **0.2574** | **0.1206** | **0.5511** | **0.2024** | −4.33 |
| greedy | 0.2522 | 0.1178 | 0.5418 | 0.1998 | −4.47 |
| hungarian | 0.2411 | 0.1176 | 0.4958 | 0.1888 | −4.47 |
| min_cost_flow_global | 0.1687 | 0.1123 | 0.2548 | 0.1144 | −4.95 |

**pedestrian**（信息量低，仅供参考）

| 策略 | HOTA | DetA | AssA | IDF1 | MOTA |
| --- | --- | --- | --- | --- | --- |
| kalman（逐帧） | 0.0678 | 0.0201 | 0.2304 | 0.0231 | −31.49 |
| greedy | 0.0648 | 0.0200 | 0.2122 | 0.0229 | −31.71 |
| hungarian | 0.0570 | 0.0199 | 0.1653 | 0.0196 | −31.71 |
| min_cost_flow_global | 0.0415 | 0.0195 | 0.0897 | 0.0124 | −32.41 |

> ⚠️ **版本口径 / Version caveat**：本表产出于 **2026-12-08**，对应**仅逐帧卡尔曼、尚未包含轨迹级重连**的版本（轨迹级重连于 2026-12-21 加入）。因此 `kalman` 行应读作「逐帧 Kalman」，**不是** §3.2 中含重连的完整方法。含重连的 KITTI 重跑尚未完成。
> This table was produced on 2026-12-08 and describes the **frame-wise Kalman only, without tracklet stitching** (stitching was added on 2026-12-21). A KITTI re-run with stitching is pending.

解读：`DetA ≈ 0.12` 说明瓶颈在**检测**而非关联；`AssA` 把关联质量从检测质量中剥离，是本项目最该看的指标。MCF 在稠密场景下**过度连接**，AssA 崩到 0.2548——这机制性地解释了它为何在下游问答上也不敌 Kalman。MOTA 深度负值源于 FP ≫ GT（Regionlets 噪声大），非实现缺陷。

累计耗时 / 峰值内存：hungarian 181.5 s / 577 MB · greedy 189.9 s / 580 MB · kalman 486.3 s / 574 MB · MCF 1160.3 s / 1628 MB（6 进程并行墙钟 622 s）。

### 3.2 NExT-QA val —— 下游问答（分层 300 题）

官方 `val.csv`（570 视频 / 4996 题）→ 本地帧数 ≥10 的 549 视频 / 4825 题 → `seed=20261221` 按 8 题型分层抽 **300 题 / 231 视频**。五选一**精确匹配**，随机基线 20%。**纯场景图文本问答，未输入任何原始视频帧或关键帧图片。**

| 策略 | 正确 | 准确率 |
| --- | --- | --- |
| **kalman + ReID 重连** | **215 / 300** | **71.7 %** |
| min_cost_flow_global | 213 / 300 | 71.0 % |
| hungarian | 210 / 300 | 70.0 % |
| greedy | 204 / 300 | 68.0 % |

消融（同 300 题、同协议）：去重连 −8 题 · 去卡尔曼预测 −7 题 · 去重连语义上下文 −8 题。

数据来源：[`video_hsg/docs/实验报告.md`](video_hsg/docs/实验报告.md)（评测时间 2026-12-21）。该实验的数据与结果目录未随仓库分发，需按 §5 自行准备后复现。

## 4. 快速开始 / Quickstart

```powershell
git clone https://github.com/youarethefairytome/hierarchical-video-scene-graph.git
cd hierarchical-video-scene-graph

python -m venv venv
.\venv\Scripts\Activate.ps1          # Windows；Linux/macOS: source venv/bin/activate
pip install -r video_hsg\requirements.txt

# 问答评测才需要模型接口；仅跑 Demo / 单元测试可跳过
Copy-Item config.example.toml config.toml   # 然后填入自己的 base_url / api_key

cd video_hsg
python app\gradio_app.py             # http://127.0.0.1:7860
```

单元测试（不需要任何外部数据集）：

```powershell
cd video_hsg
pip install pytest ruff
pytest -q -rs
ruff check src app scripts tests
```

预期：**59 passed, 3 skipped**。3 个跳过用例依赖未随仓库分发的真实 HSGG 帧场景图；补齐数据后自动恢复为 62 passed。

## 5. 数据准备 / Data acquisition

数据、视频、关键帧与生成的场景包**均不随仓库分发**（见 `.gitignore`），须自行从原始来源获取并遵守各自许可。

| 数据 | 用途 | 来源与许可 |
| --- | --- | --- |
| HSGG 单帧 JSON | 流水线输入 | 上游 HSGG 项目输出，本项目不重分发其权重 |
| KITTI Tracking + Regionlets | 跟踪基准 | KITTI 官方，**CC BY-NC-SA 3.0，仅限非商业** |
| NExT-QA val | 问答主评测 | NExT-QA / NExT-GQA 官方，遵守其使用条款 |

```powershell
cd video_hsg
python scripts\eval_kitti_tracking.py        # KITTI → TrackEval 全流程
python scripts\eval_nextqa_public.py --workers 16 --search-rounds 5
```

## 6. 文档 / Documentation

| 文档 | 内容 |
| --- | --- |
| [`docs/调研报告.md`](video_hsg/docs/调研报告.md) | 研究背景、相关工作、当前挑战、研发必要性 |
| [`docs/技术说明书.md`](video_hsg/docs/技术说明书.md) | 架构、四层表示、算法与公式、参数、接口契约 |
| [`docs/测试报告.md`](video_hsg/docs/测试报告.md) | 真实测试运行记录、覆盖矩阵、边界用例、数据清单 |
| [`docs/实验报告.md`](video_hsg/docs/实验报告.md) | NExT-QA 主评测、消融、负结果与复现命令 |
| [`KITTI_RESULTS.md`](video_hsg/KITTI_RESULTS.md) | KITTI 协议、双类结果、耗时内存与解读 |
| [`video_hsg/README.md`](video_hsg/README.md) | 目录结构、Demo 页面与运行细节 |

## 7. 代码规范 / Code quality

- 门禁（CI 阻塞）：`ruff check` 正确性规则 `E9, F63, F7, F82, F401` —— 当前 **0 错误**
- 建议层（不阻塞）：`ruff check --select E,F,I,UP,SIM,C4,B --statistics`，逐步收敛
- 配置见 [`video_hsg/ruff.toml`](video_hsg/ruff.toml)；CI 见 [`.github/workflows/tests.yml`](.github/workflows/tests.yml)
- 规模：**63 个源文件 / 12 802 行**（Python 60 / 11 917 · JavaScript 2 / 725 · CSS 1 / 160）
  按目录：`src` 28 / 4 749 · `scripts` 18 / 4 333 · `app` 7 / 2 201 · `tests` 10 / 1 519；另有 `configs` 2 / 90 行 YAML
- 测试：**62 个测试方法**，干净环境 59 passed / 3 skipped（跳过原因显式可见）

## 8. 引用 / Citation

见 [`CITATION.cff`](CITATION.cff)。

```bibtex
@software{cloudteam2026hsgg,
  title  = {Hierarchical Video Scene Graph Generation for Long-Video Understanding},
  author = {Liu, Hongyu and Zhu, Yiming and Wang, Sihan},
  year   = {2026},
  url    = {https://github.com/youarethefairytome/hierarchical-video-scene-graph},
  note   = {Course project, Central South University}
}
```

## 9. 许可 / License

代码以 [MIT](LICENSE) 许可发布。**第三方数据与模型不适用本许可**（KITTI 为非商业许可），详见 [NOTICE.md](NOTICE.md)。

---

## English summary

This repository builds the **temporal layer** on top of existing single-frame HSGG scene graphs: cross-frame association (four interchangeable strategies), temporal smoothing and event extraction, a four-level Frame/Track/Clip/Video representation, and evidence-grounded tool-based video QA.

Association quality is measured on **KITTI Tracking** with official TrackEval (21 training sequences, Regionlets public detections). On the reliable `car` class, frame-wise Kalman attains the best **AssA 0.5511**, while global min-cost-flow collapses to **0.2548** due to over-linking in dense scenes. Downstream, on a **stratified 300-question NExT-QA val** sample scored by exact match, Kalman + tracklet ReID stitching reaches **71.7 %** versus 71.0 % (global MCF), 70.0 % (Hungarian) and 68.0 % (Greedy); ablations attribute −8 / −7 / −8 questions to removing stitching / Kalman prediction / stitching semantic context respectively.

Note the version caveat in §3.1: the KITTI table predates tracklet stitching. Code is MIT-licensed; third-party datasets retain their own terms.