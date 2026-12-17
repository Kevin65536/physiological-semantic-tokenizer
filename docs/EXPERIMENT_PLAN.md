# Experiment plan (active frontier)

_The [project status](PROJECT_STATUS.md) owns execution and verdicts.
[Earlier plans through 2026-12-03](archive/20261203_legacy/EXPERIMENT_PLAN.md)
are historical._

## 当前讨论范围（2026-12-17）

第二章基础模型（Foundation Model）以现有四流版本为封存节点。模型、配置、
运行记录及负结果按原版本保留，供查证和比较。后续讨论仅限于
**第一章的传统融合方法如何衔接第二章的预训练表征**。第二章的物理教师、独立编码、S/O 分解和四流掩蔽
预训练是衔接设计的既定条件。[第二章的研究叙事、完成进度与证据缺口](METHOD_RATIONALE.md#chapter-2)

封存期间，码率风险和物理模型偏差作为解释结果的限制保留。扩充或更换码本、改造
物理教师与骨干网络、追加训练和实测扫描均留待明确重启第二章开发后再议。
本轮的产出是两章的设计衔接方案，第一章的具体网络和实验合同仍待确定。

### 两章如何回答同一个问题

第一章拟研究在 EEG 与血红蛋白（Hb）响应的对应关系随任务和被试变化时，如何用
血流动力学先验辅助监督式融合，同时保留各模态自己的判别信息。第二章沿用相同的
生理观测量，追问经过独立编码、离散化和上下文学习后，模型还能保留、利用和迁移
其中哪些信息。讨论第一章候选设计时，需说明以下三点。

| 衔接问题 | 第一章拟明确的内容 | 与第二章的对应关系 |
| --- | --- | --- |
| 物理信息从哪里进入？ | 从具体任务的频带、区域和时间支持出发，说明如何约束 EEG 活动与 HbO/HbR 的响应关系。 | Tak 条件拟合生成的 S/O 监督及两种模态各自的编码器。 |
| 两章比较什么？ | 在实测连续信号上定义可复核的量，例如区域频带功率、双色变化或响应阶段，并写清适用任务。 | 同一观测量在码向量、硬解码总波形、S/O 分支和任务读出中的保留与使用。 |
| 哪一种收益能支持主张？ | 区分单模态互补、任务共同响应和同一试次独有的信息。 | 对齐被试、任务、支持掩码和评分目标，分别比较单模态基线、同条件供体交换和真实配对。迁移收益另与同结构从头训练比较。 |

两章可以共用生理问题、观测定义和对照逻辑。第一章可直接使用连续特征，无需依赖
第二章的硬码或检查点。若讨论涉及跨版本数值比较，须先按
[数据迁移合同](DATA_CONTRACT.md#fnirs-cache-migration)核对单位、通道支持和共同样本。
旧版 v6/v2 审计只解释原有证据，采用 v7/v3 的新设计单独标明输入版本。

## Shared working baselines already established

Any future experiment starts from these verified engineering/modeling baselines
unless a versioned contract explicitly overrides them:

1. **Data & QC baseline**. Dataset harmonization design is closed for this
   round. Use the [finalized fNIRS protocol](DATA_CONTRACT.md#fnirs-um) for
   new [measurement and downstream inputs](DATA_CONTRACT.md#fnirs-cache-migration). Existing runs retain their
   [versioned inputs](DATA_CONTRACT.md#active-default-cache-baseline).
2. **Hemodynamic baseline**: four-initial-state Tak et al. (2015) / SPM
   hemodynamic core ($p \equiv v$) on the 10 Hz grid
   ([`shared_driver_tak_10hz_v2.yaml`](../experiments/configs/physiology_semantic_tokenizer/shared_driver_tak_10hz_v2.yaml)),
   plus the 2026-11-06 Hb-prioritized joint-fitting working setting
   (EEG/HbO/HbR weights `0.1/10/10`) for voltage S/O target exploration. See
   [`ARCHITECTURE.md#tak-hemodynamic-baseline`](ARCHITECTURE.md#tak-hemodynamic-baseline)
   and [`METHOD_RATIONALE.md`](METHOD_RATIONALE.md).
3. **Claim boundary**: engineering completion, reconstruction error, codebook
   occupancy, and exploratory development scores do not establish physiological
   identifiability, teacher ground truth, or cross-modal coupling without
   preregistered controls and held-out replication.

## Admission checklist for any future experiment

No design section here authorizes a measured run. Once a new direction is
selected, its executable entry requires:

1. A versioned YAML contract under `experiments/configs/physiology_semantic_tokenizer/`
   declaring exact `experiment_id`, data/split/protected boundaries, arms,
   baselines/nulls, primary/secondary endpoints, decision rules, and compute
   budget.
2. Passing unit + synthetic/contract tests, dry run, and smoke run before any
   measured run.
3. Durable supervision (`systemd --user`) for substantial jobs and full-denominator
   reporting (planned, completed, failed, excluded).
4. Updating [`../research_state/registry.json`](../research_state/registry.json)
   in place and re-rendering [`PROJECT_STATUS.md`](PROJECT_STATUS.md).
