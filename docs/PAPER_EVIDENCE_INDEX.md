# 论文主张与证据

[研究问题](METHOD_RATIONALE.md#thesis)决定比较内容，[实验结果索引](../experiments/RESULTS_INDEX.md)定位运行材料，[项目状态](PROJECT_STATUS.md)给出登记结论。
引用数值时回到对应版本的报告与终点表。

## 第一章 · 动力学先验能否改善监督式融合

| 论文问题 | 应核对的证据 | 解读范围 |
| --- | --- | --- |
| 两种信号如何对齐？ | [原生单位与任务](DATASETS_DESCRIPTION.md) · [测量与下游合同](DATA_CONTRACT.md#fnirs-cache-migration) | 说明有效通道、时间支持、质控和训练尺度，按共同可评分样本比较。 |
| 动力学约束来自哪里？ | [Tak 方程与实现](ARCHITECTURE.md#tak-hemodynamic-baseline) · [迁移核验与合成对照](../experiments/RESULTS_INDEX.md#tak-hemodynamic-migration--2026-10-27) | 支持模型选择与实现说明。参数可识别性和生理归因需要独立证据。 |
| 额外收益来自哪一部分？ | [第一章候选与关键对照](EXPERIMENT_PLAN.md#chapter-1) | 这是实验设计。任务收益需比较强单模态与普通融合，配对主张还要区分共同响应和本次观测特有的贡献。 |

## 第二章 · 编码和预训练保留了哪些生理信息

| 论文问题 | 应核对的证据 | 解读范围 |
| --- | --- | --- |
| 如何构造模型约束成分和剩余量？ | [电压分解与干预](../experiments/RESULTS_INDEX.md#eeg-spatialtemporal-voltage-separation--2026-11-05) · [联合拟合设置](METHOD_RATIONALE.md#hb-prioritized-joint-fitting-for-voltage-targets--2026-11-06) | 区分模型条件估计、观测重建和真实生理来源。 |
| 短时动态与赋码能否改善任务预测？ | [四流迭代、开发集复核与图谱](../experiments/RESULTS_INDEX.md#representation) | 分开报告训练被试留出与公开开发被试复核，保留未复现、不同任务和不同父模型的结果。 |
| 可观测量及配对增益保留多少？ | [神经血管耦合审计](../experiments/RESULTS_INDEX.md#nvc-v2) · [证据与缺口](METHOD_RATIONALE.md#chapter-2) | 标注原测量和下游版本，分别核对重建、赋码与任务读出。跨章数值比较先匹配单位、样本与支持。 |

## 讨论与历史材料

[历史负结果](../experiments/RESULTS_INDEX.md#history)用于解释早期资格检验和模型选择。
[历史架构图与原始接口](archive/architecture_changelog/2026-12-17_tokenizer_interfaces.md)仅对应原版本。
引用[历史对比](../experiments/RESULTS_INDEX.md#comparison-methods)时按[原协议](comparisons/PROTOCOL.md)、
[指标准入](comparisons/METRIC_ACCEPTANCE.md)和[性能退化核查](comparisons/PERFORMANCE_DEGRADATION_P0_RESULTS_20260816.md)解释。
