# Third-party data and model notices

本仓库代码以 [MIT](LICENSE) 许可发布。**下列第三方数据与模型不适用本许可**，各自保留其原始条款。

Third-party data and models are **NOT** covered by this repository's MIT license
and remain under their own terms.

| 数据 / 模型 | 用途 | 许可与来源 |
| --- | --- | --- |
| KITTI Tracking benchmark | 跟踪基准评测 | Karlsruhe Institute of Technology / Toyota Technological Institute at Chicago，**CC BY-NC-SA 3.0，仅限非商业使用** |
| Regionlets public detections for KITTI | KITTI 公开检测输入 | 由 KITTI 项目分发，遵守其条款 |
| NExT-QA / NExT-GQA | 问答主评测题库 | Xiao et al., National University of Singapore；遵守该数据集自身许可与使用条款 |
| HSGG 单帧场景图输出 | 流水线输入 | 上游 HSGG 项目；本仓库仅消费其 JSON 输出，不重分发其模型权重 |

## 分发边界 / Distribution boundary

数据集、下载的视频、关键帧与生成的场景包**均已排除在本仓库之外**（见 `.gitignore`），
须自行从原始来源获取，并遵守各自的许可条款。

Datasets, downloaded videos, keyframes and generated scene bundles are excluded
from this repository (see `.gitignore`) and must be obtained from their original
sources under their respective licenses.

本文件为 `LICENSE` 的补充说明，不修改 MIT 许可正文。
This file supplements `LICENSE` and does not modify the MIT license text.