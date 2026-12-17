# 源码地图

第一章在连续 EEG 与 fNIRS 上进行监督式融合。第二章研究编码、离散化和预训练后的生理表征。
两章共用观测定义、数据身份和动力学计算。模型选择与对照见[实验计划](../docs/EXPERIMENT_PLAN.md#chapter-1)。

## 第一章与共享实现

| 职责 | 代码入口 | 使用边界 |
| --- | --- | --- |
| 数据身份、配准与掩码 | [registry.py](data/registry.py) · [unified_physiology.py](data/unified_physiology.py) · [event_alignment.py](data/event_alignment.py) · [channel_geometry.py](data/channel_geometry.py) | 按记录、通道和时间支持对齐 |
| 连续测量与任务窗口 | [CleanPhysiologyCacheIndex](data/clean_physiology_cache.py) · [DownstreamInputDataset](data/downstream_input_cache.py) | 按[数据合同](../docs/DATA_CONTRACT.md#fnirs-cache-migration)显式传入测量 v7 或下游 v3，任务窗口指定分区 |
| 数据生产与质量控制 | [fnirs_cache_migration.py](data/fnirs_cache_migration.py) · [生产命令](../experiments/README.md#entrypoint-config-and-test-map) | 仅在重建时依赖历史生产输入 |
| 观测变换与线性对照 | [observation_baselines.py](inference/observation_baselines.py) | 处理数组，分区由调用方确定 |
| Tak 动力学 | [shared_driver_reconstruction.py](inference/shared_driver_reconstruction.py) · [shared_driver_rk4.py](inference/shared_driver_rk4.py) | 前向、回放、联合拟合及离散切线见[模型定义](../docs/ARCHITECTURE.md#tak-hemodynamic-baseline) |
| 监督式融合 | [fusion/](fusion/) | 连续特征、融合模块与任务读出。命令与配置见[第一章工作区](../experiments/README.md#fusion) |

可复用计算留在对应模块。实验脚本传入数据根目录、分区及回放路径，避免通过导入其他脚本改变读入范围。
[metrics/](metrics/) 提供轨迹诊断，[utils/](utils/) 提供通用读写及项目状态校验。

## 第二章与历史回放

- [第二章代码路径](../docs/ARCHITECTURE.md#representation)连接 [tokenizers/](tokenizers/)、[foundation/](foundation/) 与 [analysis/](analysis/)。
  同目录下的早期实现按各自版本识别。
- [teachers/](teachers/) 保留早期条件监督和物理教师适配器。旧 T3、Step5 及标量、空间拟合沿用各自的动力学约定。
- `PhysiologySemanticTokenizer` 是 E2 回放入口。[losses/](losses/) 与 [visualization/](visualization/) 保留其损失和早期图谱工具。
  R1-P 的源码、脚本、配置及测试受原封存记录约束，详见[历史架构](../docs/archive/architecture_changelog/2026-12-17_tokenizer_interfaces.md)与[测试说明](../tests/README.md)。
