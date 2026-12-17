# Method rationale and claim boundary

_Owns active working-baseline rationale, core research questions, and claim
boundaries. Detailed narratives of stopped 2026-07/08 generations remain in
[`physiology_semantic_tokenizer/06_EXPERIMENT_LOG.md`](physiology_semantic_tokenizer/06_EXPERIMENT_LOG.md)
and [`archive/analysis/`](archive/analysis/)._

<a id="thesis"></a>
## 论文题目与核心科学问题

**神经血管动力学先验引导的 EEG–fNIRS 多模态融合与生理表征学习研究**

脑电图（EEG）记录快速电活动，功能近红外光谱（fNIRS）记录较慢的氧合与脱氧
血红蛋白浓度变化。即便两种信号都能反映任务状态，同一个人的两次同类活动也
可能产生相近的响应。如何利用这种生理联系，同时辨别模型用到的是各模态自己的
信息、同类活动共有的变化，还是本次观测特有的对应关系？

第一章在连续观测上研究物理先验如何改变融合结果。第二章沿用可测的生理量和
配对对照，考察这些信息在各模态独立编码、离散化和上下文学习中的保留与使用。
两章共同关注同一机制能否适用于不同任务与被试。候选设计与比较依据见
[第一章讨论范围](EXPERIMENT_PLAN.md#chapter-1)。

### Core research question

The project asks whether separately observed EEG and fNIRS can support useful
representations of a shared physiological process without writing one modality
directly into the other. Keep three propositions strictly separate:

1. a coordinate can be constructed from joint EEG–fNIRS data;
2. each modality can independently predict that coordinate;
3. the coordinate is physically adequate and supports a reproducible
   incremental cross-modal claim.

Establishing (1) and (2) never proves (3).

<a id="chapter-2"></a>
## 第二章基础模型的研究叙事与封存依据（2026-12-17）

### 核心问题与已实现路径

EEG 记录快速电活动，fNIRS 记录较慢的血红蛋白变化。两种观测在空间覆盖、时间尺度
和任务敏感性上存在差异。第二章研究**如何用神经血管动力学先验定义学习目标，
以及各模态能独立保留哪些生理动态，哪些动态会被下游任务实际利用**。与第一章的
衔接以可观测的频带、双色和时间响应为基础，逐试次神经血管耦合（NVC）的强度
与跨被试可重复性是待检验的科学问题。

1. **构造监督。** 采用下文的 Tak 血流动力学工作设置，先在连续观测上构造受模型
   约束的成分 $S$，再计算剩余成分 $O=X-S$。联合拟合提供训练目标。推理时，
   EEG 与 Hb 编码器各自只读取本模态信号。
2. **学习表征。** 两个编码器分别对 S/O 分支赋码，形成 EEG-S、EEG-O、Hb-S、
   Hb-O 四条流。已实现独立分词器、四站点与全通道掩蔽读者，以及硬码解码和下游读出。
   [四流合同](../experiments/configs/physiology_semantic_tokenizer/typed_span_expanded_v2.yaml) ·
   [全通道合同](../experiments/configs/physiology_semantic_tokenizer/all_channel_span_v1.yaml) ·
   [48 视图图谱](../experiments/runs/physiology_semantic_tokenizer/typed_span_expanded/20261127_v2/physiology_atlas_20261130_v1/atlas_v2/REPORT.pdf)
3. **核验表征。** 四流 v1–v5 已完成短时动态、受控扰动、赋码和公开开发被试复核。
   此后的 NVC v2 审计在原测量 v6、下游 v2 上完成四库公开分区分析，覆盖七个
   保留检查点，比较了原始观测、重建波形、硬码、连续特征和掩蔽预测。模型身份
   和训练范围见[检查点与训练队列](../experiments/runs/physiology_semantic_tokenizer/nvc_coupling_audit/v2/public_dev/model_cohorts.json)。
   [v5 科学报告](../experiments/runs/physiology_semantic_tokenizer/four_stream_iteration/20261202_v5/REPORT.md) ·
   [NVC 审计合同](../experiments/configs/physiology_semantic_tokenizer/nvc_coupling_audit_v2.yaml) ·
   [公开分区报告](../experiments/runs/physiology_semantic_tokenizer/nvc_coupling_audit/v2/public_dev/REPORT.md)

### 已有发现与未解决的缺口

- **物理约束与生理归因。** Hb 优先拟合得到的是给定模型、权重和初态下的条件估计。
  共享驱动的可辨识性及其与真实神经活动的对应仍缺独立证据。受控扰动与自然轨迹
  支持部分分支分工。以词生成（WG）为例，Hb-S 更易读出异色变化，Hb-O 更易读出
  共模变化，直接投影总重建波形的误差更低。共模和异色描述 HbO/HbR 的变化方向，
  两条轴的生理来源仍可能混合。[双色实验与代数对照](../experiments/runs/physiology_semantic_tokenizer/four_stream_iteration/20261202_v5/REPORT.md#hb-s-与-hb-o-在有观测依据的双色方向上表现出不同响应)
- **EEG 单级码本存在码率过低的风险。** 每个电极每 2 秒有 400 个电压采样点。
  S 和 O 各使用一个 8192 项单级码本，各输出一个 13 bit 索引。两个索引的定长预算
  合计为 $2\log_2(8192)/2=13$ bit/s/电极。该数值只计算原始硬码索引，实际信息量
  还取决于码字占用和序列依赖。心算（MA）留出被试的 θ 动态从硬解码电压恢复时，
  归一化均方误差为 2.213，从同一批硬码的查表向量读出时为 0.532。这个差异表明
  波形恢复与信息可读性有别，码率、赋码和解码器各自造成的损失尚未分离。
  [编码规格](../experiments/configs/physiology_semantic_tokenizer/typed_span_expanded_v2.yaml) ·
  [θ 动态与解码诊断](../experiments/runs/physiology_semantic_tokenizer/four_stream_iteration/20261202_v5/REPORT.md#从编码与解码之间的-θ-缺口进入实际任务)
- **跨被试与跨任务迁移。** 按原始与独立父模型的顺序，训练被试三折留出时，
  两种同码率 θ 赋码在 WG 的平衡准确率分别提高 2.54/1.75 和 3.69/2.16 个百分点。
  打乱次候选的 θ 时槽顺序后，平衡准确率下降 5.93/5.05 个百分点。
  在复用的 5 名公开开发被试上分别为 −0.73/−1.29 和 −0.23/−1.08 个百分点。
  MA 在独立父模型上提高 2.97/3.54 个百分点。联合四流事件训练覆盖两库四任务的
  29 名被试，四库审计覆盖范围更广。通用迁移能力仍待验证。
  [开发复核](../experiments/runs/physiology_semantic_tokenizer/four_stream_iteration/20261202_v5/theta_shared_teacher/deployment/confirmation/review_20261203.json)
- **真实配对的独立贡献。** 六个可评长窗任务中，验证被试的 Hb 自回归一步预测
  （100 ms）基线 $R^2$ 中位数为 0.9971–0.9980。α 功率预测异色轴的有限冲激响应
  模型在跨被试检验中均未同时显著超过该基线和同条件供体，校正后最低 $q=0.167$。
  这个终点留给 EEG 的增益空间很小。审计的 696 项候选均缺独立生理归因评分，
  因而全数未通过四项门槛。该结果记录了证据缺口，无法据此估计真实耦合发生率。
  事后比较 δ 功率与异色轴的相关曲线时，EEG 领先 4–6 秒与 9–11 秒两个区间的
  差异在远端和共模对照中也可见，仅作为探索线索。可在[逐任务曲线](../experiments/runs/physiology_semantic_tokenizer/nvc_coupling_audit/v2/public_dev/tasks/)
  的 `profiles.csv` 中对照 `raw` 和 `distant`，每个延迟列相隔 0.5 秒。
  [被试级结果](../experiments/runs/physiology_semantic_tokenizer/nvc_coupling_audit/v2/public_dev/stage1_dataset_subject_summary.csv) ·
  [联合检验](../experiments/runs/physiology_semantic_tokenizer/nvc_coupling_audit/v2/public_dev/stage1_subject_inference.csv) ·
  [候选逐项判定](../experiments/runs/physiology_semantic_tokenizer/nvc_coupling_audit/v2/public_dev/stage2_novel_pattern_gates.json)

## Active working baselines

### Tak baseline for subsequent research — 2026-10-27

Subsequent hemodynamic modeling adopts the full viscoelastic Tak et al. (2015) /
SPM hemodynamic core with reduced four-state initial coordinates ($p \equiv v$).
Implementation details live in
[`ARCHITECTURE.md#tak-hemodynamic-baseline`](ARCHITECTURE.md#tak-hemodynamic-baseline),
executable settings in
[`shared_driver_tak_10hz_v2.yaml`](../experiments/configs/physiology_semantic_tokenizer/shared_driver_tak_10hz_v2.yaml),
and comparison evidence in
[`experiments/RESULTS_INDEX.md#tak-hemodynamic-migration--2026-10-27`](../experiments/RESULTS_INDEX.md#tak-hemodynamic-migration--2026-10-27).

- Accurate name: **"EEG–fNIRS conditional model with Tak hemodynamic core"**
  (do not call it a full Tak DCM reproduction or claim the vascular ODEs as
  original).
- Adopting Tak as the research baseline is a modeling/literature choice; it
  does not grant physiological parameter identifiability or teacher
  qualification, nor does it relabel historical inlet-balance / Step5 / R-series
  results.

### Hb-prioritized joint fitting for voltage targets — 2026-11-06

For EEG voltage S/O target exploration, the selected reusable working setting
is [`dual_component_voltage_power_cap_hb_weighted_v4.yaml`](../experiments/configs/physiology_semantic_tokenizer/dual_component_voltage_power_cap_hb_weighted_v4.yaml):
- Standardized SSE multipliers for EEG / HbO / HbR are **`0.1 / 10 / 10`**
  (100:1 Hb-to-EEG weight), with shared driver and four vascular initial states
  re-estimated per window under fixed Tak parameters.
- Always report NRMSE and integration checks in the **original frozen training
  SD**, never in optimizer-weighted SD.
- Evaluate the 10 Hz EEG bandpower PCA proxy and the final overlap-add voltage
  S/O targets (`O = x − S`) separately: local second-moment caps do not
  guarantee post-overlap-add power bounds, and S/O cross-spectral terms must be
  accounted for when reporting power retention.
- This is an operational working setting chosen to reduce ocular bleed-through,
  not ground-truth neural source separation. Evidence:
  [`experiments/RESULTS_INDEX.md#eeg-spatialtemporal-voltage-separation--2026-11-05`](../experiments/RESULTS_INDEX.md#eeg-spatialtemporal-voltage-separation--2026-11-05).

### EEG proxy output convention — 2026-10-27

EEG bandpower proxy, shared driver, and Hb observations share a unified **10 Hz**
output grid ([`DATA_CONTRACT.md#新-eeg-代理目标统一为-10-hz--2026-10-27`](DATA_CONTRACT.md#新-eeg-代理目标统一为-10-hz--2026-10-27)).
100 ms power binning is an engineering estimator setting, not more independent
observations or a physiological sampling claim.

## Frozen theory and architecture principles

These nine principles define scientific boundaries across model generations;
concrete network architectures remain replaceable under versioned contracts:

| Design object | Frozen boundary | Open / replaceable boundary |
| --- | --- | --- |
| Data identity, masks, splits | Canonical join identity; zero/missing/excluded/padded stay distinct; fit on authorized split only | Corrections require a versioned contract |
| Modality input ownership | Any main path making a coupling claim satisfies $Z_E = f_E(X_E)$ and $Z_F = f_F(X_F)$ without reading the other modality pre-representation | Privileged joint teachers are training-only ablations, never inference inputs |
| Continuous target order | Preserve timestamps and build continuous trajectories before patching/tokenization | Rate, coordinates, filters, patch size/stride |
| Teacher epistemic boundary | Label-blind, fit-fold-only, provenance/uncertainty-bearing; never physiological ground truth | Teacher family (Tak, LDS, neural SSM, etc.) |
| Codebook semantics | If VQ is used, EEG and fNIRS codebooks are independent; equal IDs carry no shared semantics | Whether VQ is used, $K$, $D$, quantizer family |
| Observation / source roles | `observation` preserves modality measurements; `source` tracks continuous teacher targets; both are falsifiable against baselines/nulls | Encoder, decoder, loss, latent dimension |
| Evidence kernel | Fix estimand, tested increment, baseline, proper score, and null operators before held-out evaluation | Exact readout/grammar architecture |
| Fine-to-coarse hierarchy | Optional engineering choice; no scientific claim depends on it | Hierarchy depth and aggregation |
| Cross masking & PID | Neither is frozen or a core contribution; any use requires an explicit versioned intervention/estimator contract | May be omitted entirely |

## Interpretation hierarchy

Always use the narrowest evidence-supported level:

1. **Engineering token** — software-healthy discrete interface and occupancy.
2. **Descriptive physiological token** — stable token–measurement phenotype
   under declared development analysis.
3. **Coupling-relevant representation** — improves a preregistered held-out
   cross-modal endpoint beyond marginal, timing, history, and subject-level nulls.
4. **Mechanistic / causal claim** — requires identification or intervention
   evidence not yet established in this project.

## Summary of key historical negative lessons

| Generation | Key empirical finding | Durable method lesson |
| --- | --- | --- |
| Pre-PST / X3 (2026-06) | Hard IDs dropped LOSO CCA (`0.1483 → 0.0584`); pre-VQ exchange leaked EEG into fNIRS; dataset ID BA (`0.6476`) exceeded task BA (`0.2851`) | Keep modality inference isolated; audit rank, task-locality, and dataset confounding |
| E0–E2 & R0–R2 (2026-07/08) | E2 weak objectives failed to beat T0; R0-P raw lag null (`p=0.8224`); R1-P failed cross-subject G2 (`3/5` HbO); R2-D bilateral observability failed | Software-healthy codebooks and decodable coordinates do not establish physical teacher qualification |
| 2026-08 v1 SSM / LC-SPVQ | Interaction logits $\sim 10^{-6}$; SSM-SELF did not beat NATIVE; MI EEG $\Delta R^2 < 0$ | Compare directly against matched raw/history baselines before claiming coupling |
| 2026-09/10 SSM & Optical audits | Current motion correction induced dominant HbO slow drift; low NRMSE coexisted with unphysical near-zero flow or folded parameters | Inspect waveforms and latent state trajectories, not aggregate NRMSE alone |
| 2026-11/12 Four-stream v1–v5 | Hard-decoded EEG lost injected $\theta/\alpha$ energy; training-fold WG $\theta$ BA gains did not replicate on the 5 public-dev WG subjects; trial pairing gave no stable extra classification gain | Separate code-vector readability from decoded fidelity; require held-subject replication and donor-pairing controls |

## Claim discipline (permitted vs. forbidden)

- **Supported**: reproducible software/data contracts, bounded descriptive
  waveforms/phenotypes (e.g., Hb-S opposite-color vs. Hb-O common-color
  operational split), and explicit negative/mixed gate records.
- **Not supported**: calling any shared driver or S/O split physiological ground
  truth; equating reconstruction reduction or codebook health with parameter
  identifiability or coupling discovery; assigning shared semantics to equal
  token IDs; selecting lags/windows post-hoc; opening protected splits to
  rescue a failed public/development gate.
