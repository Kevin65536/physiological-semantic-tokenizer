# 研究文档地图

## 按问题查阅

| 要解决的问题 | 负责的文档或记录 |
| --- | --- |
| 执行到哪一步，结论是什么？ | [项目状态](PROJECT_STATUS.md)，由[登记表](../research_state/registry.json)生成 |
| 第一章比较哪些方法，如何与第二章衔接？ | [实验计划](EXPERIMENT_PLAN.md#chapter-1) |
| 两章的核心问题、证据边界和解释依据是什么？ | [方法依据](METHOD_RATIONALE.md#thesis) |
| 数据版本、单位、分区、掩码和几何如何处理？ | [数据合同](DATA_CONTRACT.md)与[各库原生格式和来源](DATASETS_DESCRIPTION.md) |
| 代码如何组织，如何使用 Tak 模型？ | [软件架构](ARCHITECTURE.md)与[源码地图](../src/README.md) |
| 如何查找命令、配置、测试和实验结果？ | [实验入口](../experiments/README.md#entrypoint-config-and-test-map)与[结果索引](../experiments/RESULTS_INDEX.md) |
| 论文中的主张有哪些证据支持？ | [论文证据索引](PAPER_EVIDENCE_INDEX.md) |

## 检索范围

- **第一章开发**从[融合接口](ARCHITECTURE.md#fusion)和[共用数据与动力学实现](../src/README.md)开始。
  检查配置时使用 Git 跟踪清单，部分已入库的历史 YAML 仍匹配本地忽略规则。
- **跨章比较**增加[第二章实现](ARCHITECTURE.md#representation)和[保留证据](METHOD_RATIONALE.md#chapter-2)，先核对数据版本、样本身份和评分支持。
- **历史追溯**按[档案入口](archive/README.md)或[结果索引](../experiments/RESULTS_INDEX.md)定位具体版本。
  全项目分析时默认排除运行树、本地镜像、缓存、归档与文献汇报资料，按问题引用具体文件。

在仓库根目录可用以下命令列出第一章的起始阅读范围。增加专用模块时沿用相同目录。

```bash
git ls-files -- README.md ':(glob)docs/*.md' research_state/registry.json src/README.md \
  src/fusion src/data/{registry,unified_physiology,event_alignment,channel_geometry,clean_physiology_cache,downstream_input_cache,fnirs_cache_migration}.py \
  src/inference/{observation_baselines,shared_driver_reconstruction,shared_driver_rk4}.py \
  experiments/README.md experiments/configs/fusion experiments/scripts/fusion \
  experiments/configs/physiology_semantic_tokenizer/{downstream_input_v3,shared_driver_tak_10hz_v2}.yaml \
  tests/README.md 'tests/test_fusion_*.py' tests/test_{event_alignment,channel_geometry,fnirs_cache_migration,shared_driver_tak,eeg_proxy_10hz}.py
```

## 历史包与人工资料

- [E0–E2 和 R 系列](physiology_semantic_tokenizer/README.md)保留封存路径、图和回放测试。
- [历史方法对比](comparisons/STATUS.md)沿用[原协议](comparisons/PROTOCOL.md)与[已完成的对比表](comparisons/PROTECTED_CAMPAIGN_RESULTS_20260814.md)。
- 文献与手工整理资料位于 `paper_pdf/`、`reliable_survey/`、`references/`、`physiology_evidence_matrix.xlsx`，汇报资料位于 `reports/`。这些资料独立维护。

## 更新登记状态

登记项原地更新，历史快照由 Git 保留。修改[登记表](../research_state/registry.json)后，在仓库根目录校验并生成视图。

```bash
.venv/bin/python experiments/scripts/project_state.py validate
.venv/bin/python experiments/scripts/project_state.py render
```
