# 神经血管动力学先验引导的 EEG–fNIRS 多模态融合与生理表征学习研究

本研究关注脑电活动与血红蛋白变化之间强弱不一的对应关系。第一章研究如何用
神经血管动力学先验辅助多模态融合，第二章研究这些生理信息经过编码、离散化和
预训练后能保留多少，又有哪些会影响预测。
[两章的科学问题](docs/METHOD_RATIONALE.md#thesis) · [第一章候选方案](docs/EXPERIMENT_PLAN.md#chapter-1)

<!-- project-state:begin -->
## Current research status

_Generated from `research_state/registry.json`; do not edit this block._

- **主研究线**（第一章传统融合与第二章预训练表征的衔接方案）— 未开始 / 尚未判定：第二章基础模型开发已封存。保留物理教师、模态独立编码、S/O 分解和四流掩蔽预训练的设计。物理模型的生理归因与 EEG 单级码本的码率风险列为未决问题。
- **历史归档摘要**（2026-12-03 前历史登记全量封存（398 条旧记录））— 已停止（此前已完成） / 不适用：2026-05 至 2026-12-03 的 398 条历史记录与 1,543 条证据索引完整封存于 docs/archive/20261203_legacy/。活跃账本采用原地更新，历史演变由 Git 提交保存。

### Next steps
- **主研究线** — 仅讨论第一章如何引入与第二章相通的物理先验，并明确两章可比较的生理观测量、任务与对照。

See the [generated project status](docs/PROJECT_STATUS.md) for lifecycle states and evidence links.
<!-- project-state:end -->

## 从研究问题进入项目

| 阅读目的 | 从这里开始 |
| --- | --- |
| 第一章 · 监督式融合 | [候选机制与关键对照](docs/EXPERIMENT_PLAN.md#chapter-1) → [连续信号与动力学接口](docs/ARCHITECTURE.md#fusion) → [实验工作区](experiments/README.md#fusion) |
| 两章共用的测量与物理先验 | [数据版本与掩码](docs/DATA_CONTRACT.md#fnirs-cache-migration) · [Tak 动力学](docs/ARCHITECTURE.md#tak-hemodynamic-baseline) · [源码路径](src/README.md) |
| 第二章 · 生理表征学习 | [独立编码、四流预训练及局限](docs/METHOD_RATIONALE.md#chapter-2) · [封存实现](docs/ARCHITECTURE.md#representation) |
| 写作与复核 | [论文主张与证据](docs/PAPER_EVIDENCE_INDEX.md) · [实验结果索引](experiments/RESULTS_INDEX.md) · [历史档案](docs/archive/README.md) |

[文档地图](docs/README.md)说明每类问题以哪份文件为准。分析第一章时，从连续观测、
任务标签和动力学实现出发。核对跨章节结论时，再按索引调取相应的模型、合同和运行记录。

## 开发与检查

模型与可复用计算在 `src/`，实验合同和命令在 `experiments/`，
软件回归测试在 [tests/](tests/README.md)。原始数据与派生缓存在 `data/`。
`comparative_methods/` 和 `croce_validation/` 保留各自的历史运行环境与证据边界。

在仓库根目录使用项目环境。以下命令校验登记记录、检查生成视图并收集默认测试。

```bash
source .venv/bin/activate
python experiments/scripts/project_state.py validate
python experiments/scripts/project_state.py render --check
python -m pytest --collect-only -q
```
