# 软件架构与动力学基线

<a id="fusion"></a>
## 第一章 · 连续信号上的监督式融合

[候选方案](EXPERIMENT_PLAN.md#chapter-1)共用同一个比较起点。EEG 分支从连续电压提取频带变化，
fNIRS 分支读取氧合和脱氧血红蛋白轨迹。各分支可独立预测，普通融合合并两路预测。
候选模型分别改变双色响应的表示、配对读出或交互权重。具体网络由实验合同确定。

| 环节 | 接口与数据流 |
| --- | --- |
| 数据读取 | 连续测量由 `CleanPhysiologyCacheIndex` 索引，任务窗口由 `DownstreamInputDataset` 提供。显式指定[测量 v7 或下游 v3](DATA_CONTRACT.md#fnirs-cache-migration)及适用分区，保留原生时钟、有效掩码与样本依赖。 |
| 物理先验 | 从 [Tak 前向与回放](../src/inference/shared_driver_reconstruction.py)取得同一驱动下的双色响应。参数来源、可见时间段和当前窗口拟合对象要在各候选合同中区分。隐藏目标只供评分。 |
| 模型和读出 | [融合模块](../src/fusion/)接收连续观测或特征。第一章可独立于四流硬码、教师缓存和预训练检查点运行。 |
| 对照与评价 | 在相同样本支持上比较单模态、普通融合和候选模型。训练折确定尺度与模型选择，按被试和记录依赖汇总。各候选的专属对照见[实验计划](EXPERIMENT_PLAN.md#chapter-1)。 |

共用实现由[源码地图](../src/README.md)定位，实验目录由[第一章工作区](../experiments/README.md#fusion)定义。
历史 Tak 合同的输入指向 v5，通用读者默认值保留 v6/v2。复用下方动力学时，数据根目录、分区和输出由新合同独立指定。

## Tak hemodynamic baseline

The model choice is explained in
[`METHOD_RATIONALE.md`](METHOD_RATIONALE.md#tak-baseline-for-subsequent-research--2026-10-27).
The reviewed executable settings are the `parameters`, `solver`, `fitting` and
`arms[name == model.primary]` entries of
[`shared_driver_tak_10hz_v2.yaml`](../experiments/configs/physiology_semantic_tokenizer/shared_driver_tak_10hz_v2.yaml).
Its EEG proxy, driver and observation grid follow the
[10 Hz input contract](DATA_CONTRACT.md#新-eeg-代理目标统一为-10-hz--2026-10-27).
The common power/bin helpers default to this grid; retained 4 Hz consumers
pass their historical clocks explicitly. The completed
[`shared_driver_tak_v1.yaml`](../experiments/configs/physiology_semantic_tokenizer/shared_driver_tak_v1.yaml)
and its evidence remain unchanged. A later experiment gives its own
data/split/output contract and versions any deliberate change to these settings.

The deterministic vascular states are $(s,f,v,q)$, with $p\equiv v$:

$$
\begin{aligned}
\dot s &= r-\kappa s-\gamma(f-1), & \dot f &= s,\\
\dot v &= \frac{f-v^{1/\alpha}}{\tau+\tau_v}, &
f_{\rm out} &= v^{1/\alpha}+\tau_v\dot v,\\
\dot q &= \frac{fE(f)/E_0-f_{\rm out}q/v}{\tau}, &
E(f) &= 1-(1-E_0)^{1/f}.
\end{aligned}
$$

Here $r$ is the EEG-constrained driver; $s$ is the flow-inducing signal;
$f,v,q$ are flow, venous volume and deoxy-Hb relative to rest. Transit time
$\tau$ and viscoelastic time $\tau_v$ are in seconds. In the declared time
coordinate, $s$ has units of inverse seconds, $\kappa$ inverse seconds and
$\gamma$ inverse seconds squared; the driver has the effective units required
by $\dot s$. The EEG readout fixes its engineering scale. $\alpha$ and $E_0$
are dimensionless. The q equation retains its own $\tau$ denominator.

The physical initial states $(s_0,f_0,v_0,q_0)$ are optimized through
$(s_0,\log f_0,\log v_0,\log q_0)$; p has no independent initial coordinate,
process innovation or noise. Positivity and $P_0v\ge Q_0q$ are checked at RK
stages. The primary setting estimates $\kappa,\tau$ with the declared log
prior, holding $\gamma,\tau_v,\alpha,E_0$ and observation gains fixed. Volume
is penalized once. Shared parameter priors are counted once per native
record/session/channel group; separate records keep separate initial states.

Canonical Hb changes are $H_O=P_0(v-1)-Q_0(q-1)$ and $H_R=Q_0(q-1)$.
The existing observation operator then bins/references the prediction. New
measured targets follow the [µM input contract](DATA_CONTRACT.md#fnirs-cache-migration).
Keep uncalibrated optical scales explicit.

`nonlinear_driver_forward` and `replay_nonlinear_driver` default to Tak.
`fit_nonlinear_shared_parameters` is the fitting entry for one or multiple
records, including fixed-parameter fits with an empty parameter list. Its
default is the four-initial-state Tak model. For compatibility, returned
trajectories use `[r,s,f,v,p,q]`; this is a six-column view with **derived p**,
not six independent states. A four-entry Tak initializer is accepted directly.

The old scalar/component fitters, linear design, decay interventions,
`t3a_balloon_robust_ssm`, `t3a_balloon_joint_ssm`, `balloon_trajectory_map`,
multi-shooting/spatial interfaces and conditional tokenizer targets retain
their original inlet-balance contracts. Historical calls to the common
forward/replay/joint fitter explicitly select that model. The old T3 module
also supplies parameter/observation containers; using those containers does
not select its dynamics or independent process noise. New Tak extensions
must preserve the reduced-state invariant rather than reuse an old p−v
metric, linearization or teacher schema as if it already applied to Tak.

Sources: [Tak et al. (2015), equations 3–6](https://www.fil.ion.ucl.ac.uk/~wpenny/publications/tak-penny15.pdf),
[SPM dynamics](https://github.com/spm/spm12/blob/main/toolbox/dcm_fnirs/spm_fx_fnirs.m),
[SPM initial states and priors](https://github.com/spm/spm12/blob/main/toolbox/dcm_fnirs/spm_dcm_fnirs_priors.m).

<a id="representation"></a>
## 第二章 · 封存的生理表征路径

联合拟合构造受模型约束的成分 S 和剩余成分 O。独立编码器在推理时各自读取本模态。
[四站点掩蔽读者](../src/foundation/typed_span.py)和[全通道读者](../src/foundation/all_channel_span.py)
使用分支硬码，[四流动态模块](../src/foundation/four_stream_dynamics.py)实现任务读出的局部交互。
[神经血管耦合审计](../src/analysis/nvc_measured_audit.py)沿用原有输入版本。

跨章比较时对齐观测量、任务、通道支持与评分样本，具体解释见[第二章证据边界](METHOD_RATIONALE.md#chapter-2)。
[早期观测编码、E2 数据流和已放弃的候选图](archive/architecture_changelog/2026-12-17_tokenizer_interfaces.md)
按原版本回放。封存实现与带有路径约束的配置、图、测试保持原位。
