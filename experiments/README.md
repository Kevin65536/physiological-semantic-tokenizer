# 实验工作区

[实验设计](../docs/EXPERIMENT_PLAN.md) · [项目状态](../docs/PROJECT_STATUS.md) · [结果索引](RESULTS_INDEX.md) · [测试地图](../tests/README.md)

<a id="fusion"></a>
## 第一章 · 监督式融合

| 职责 | 路径 | 使用方式 |
| --- | --- | --- |
| 模型与任务读出 | [src/fusion/](../src/fusion/) | 直接使用[连续观测与共享动力学](../docs/ARCHITECTURE.md#fusion) |
| 实验合同 | [configs/fusion/](configs/fusion/) | 每个经审阅的合同使用 `<name>_vN.yaml`，明确输入、分区、比较与输出。生成的变体留在运行目录 |
| 训练、评分和分析命令 | [scripts/fusion/](scripts/fusion/) | 从仓库根目录执行，脚本显式接收配置，公共计算放回 `src/` |
| 回归测试 | [tests/](../tests/) 下的 `test_fusion_*.py` | 覆盖解析、张量、支持掩码、分区和合成对照 |
| 本地输出 | `runs/fusion/<suite>/<run>/` | 每次运行单独版本化，保留[运行身份与结果](runs/README.md) |

[候选方案](../docs/EXPERIMENT_PLAN.md#chapter-1)确定实验合同后，再加入相应命令和测试。
新入口按[数据迁移合同](../docs/DATA_CONTRACT.md#fnirs-cache-migration)显式指定测量 v7 或下游 v3。
复用 Tak 动力学时，旧 YAML 只提供模型设置，数据根目录、样本、分区和输出另由融合合同指定。

## Entrypoint, config and test map

### 共享数据、质控和状态工具

| Purpose | Entrypoint | Contract / Tests |
| --- | --- | --- |
| Validate & render project state | `scripts/project_state.py validate \| render` | [`research_state/registry.json`](../research_state/registry.json) · [`test_project_state.py`](../tests/test_project_state.py) |
| Build measurement `v7` / downstream `v3` cache | `build_clean_eeg_fnirs_cache.py --downstream-config <yaml> --downstream-stage <plan\|pilot\|build\|verify>` | [`downstream_input_v3.yaml`](configs/physiology_semantic_tokenizer/downstream_input_v3.yaml) · [`test_fnirs_cache_migration.py`](../tests/test_fnirs_cache_migration.py) |
| Build measurement `v6` / downstream `v2` cache | `build_clean_eeg_fnirs_cache.py --downstream-config <yaml> --downstream-stage <plan\|pilot\|build\|verify>` | [`downstream_input_v2.yaml`](configs/physiology_semantic_tokenizer/downstream_input_v2.yaml) · [`test_unified_physiology.py`](../tests/test_unified_physiology.py) |
| Compare public fNIRS preprocessing | `scripts/fnirs_preprocessing_pilot.py --stage <synthetic\|smoke\|pilot>` | [`fnirs_preprocessing_pilot_v1.yaml`](configs/physiology_semantic_tokenizer/fnirs_preprocessing_pilot_v1.yaml) · [`test_fnirs_preprocessing_pilot.py`](../tests/test_fnirs_preprocessing_pilot.py) |
| Audit REFED and Visual concentration units | `scripts/fnirs_unit_audit.py --stage <synthetic\|smoke\|audit\|sources>` | [`fnirs_unit_audit_v1.yaml`](configs/physiology_semantic_tokenizer/fnirs_unit_audit_v1.yaml) · [`test_fnirs_unit_audit.py`](../tests/test_fnirs_unit_audit.py) |
| Compare four-dataset Hb time SD | `scripts/fnirs_unit_audit.py --stage <synthetic\|census-smoke\|census>` | [`fnirs_sd_census_v1.yaml`](configs/physiology_semantic_tokenizer/fnirs_sd_census_v1.yaml) · [`test_fnirs_unit_audit.py`](../tests/test_fnirs_unit_audit.py) |
| Audit REFED and cross-dataset agreement | `scripts/fnirs_harmonization.py --stage <synthetic\|smoke\|pilot>` | [`fnirs_harmonization_v2.yaml`](configs/physiology_semantic_tokenizer/fnirs_harmonization_v2.yaml) · [`--replicate`](configs/physiology_semantic_tokenizer/fnirs_refed_replication_v1.yaml) · [`--source`](configs/physiology_semantic_tokenizer/fnirs_refed_source_v1.yaml) · [`test_fnirs_harmonization.py`](../tests/test_fnirs_harmonization.py) |
| Render Single-Trial OMLC and REFED reservation figures | `scripts/render_fnirs_preprocessing_figures.py --out <new-export-directory>` | Retained [preprocessing pilot](configs/physiology_semantic_tokenizer/fnirs_preprocessing_pilot_v1.yaml), REFED public metadata · embedded replay and projection checks |
| Extract REFED planar layout | `scripts/extract_refed_paper_layout.py` | [`src/data/assets/refed_paper_layout_v1.json`](../src/data/assets/refed_paper_layout_v1.json) · [`test_channel_geometry.py`](../tests/test_channel_geometry.py) |

### 共用动力学与历史回放

[四初态 Tak 10 Hz 设置](configs/physiology_semantic_tokenizer/shared_driver_tak_10hz_v2.yaml)
对应[前向、回放与拟合](../src/inference/shared_driver_reconstruction.py)，由
[动力学测试](../tests/test_shared_driver_tak.py)和[EEG 时钟测试](../tests/test_eeg_proxy_10hz.py)核对。
[旧版带通缓存口径](../docs/DATA_CONTRACT.md#新-hb-建模输入统一使用带通缓存--2026-10-27)及原启动参数仅供对应版本复现。

<a id="representation"></a>
### 第二章 · 四流模型与表征审计（封存）

| Workflow | Entrypoint(s) | Contract / Tests |
| --- | --- | --- |
| Four-stream dynamics & $\theta$ assignment (v5) | `scripts/train_four_stream_dynamics.py`, `scripts/score_four_stream_dynamics.py`, `scripts/score_four_stream_theta_deployment.py` | [`four_stream_dynamics_v1.yaml`](configs/physiology_semantic_tokenizer/four_stream_dynamics_v1.yaml) · [`test_four_stream_dynamics_architecture.py`](../tests/test_four_stream_dynamics_architecture.py) · [`test_four_stream_theta_deployment.py`](../tests/test_four_stream_theta_deployment.py) |
| Four-stream sensor atlas & relation probes | `scripts/build_four_stream_atlas.py`, `scripts/run_four_stream_evidence.py` | [`four_stream_atlas_v1.yaml`](configs/physiology_semantic_tokenizer/four_stream_atlas_v1.yaml) · [`four_stream_evidence_v3.yaml`](configs/physiology_semantic_tokenizer/four_stream_evidence_v3.yaml) |
| Two-seed science ablations & frozen screens | `scripts/run_frozen_science_screen.py`, `scripts/run_science_ablations.py`, `scripts/run_science_hb_replication.py` | [`frozen_science_screen_v1.yaml`](configs/physiology_semantic_tokenizer/frozen_science_screen_v1.yaml) · [`science_ablations_v1.yaml`](configs/physiology_semantic_tokenizer/science_ablations_v1.yaml) |
| EEG frozen-decoder & encoder diagnostics | `scripts/run_eeg_frozen_decoder.py`, `scripts/run_eeg_encoder_diagnostics.py` | [`eeg_frozen_decoder_v1.yaml`](configs/physiology_semantic_tokenizer/eeg_frozen_decoder_v1.yaml) · [`eeg_encoder_diagnostics_v1.yaml`](configs/physiology_semantic_tokenizer/eeg_encoder_diagnostics_v1.yaml) |
| Shared-driver parameter explorer & animation export | `scripts/render_shared_driver_reconstruction.py --parameter-explorer` | [`shared_driver_conditional_optical_gain_v1.yaml`](configs/physiology_semantic_tokenizer/shared_driver_conditional_optical_gain_v1.yaml) |
| Report & presentation renderers | `scripts/render_downstream_comparison_report.py`, `scripts/render_interpretability_presentation.py` | Read-only export from retained evidence to fresh `--output` |
| NVC 公开分区审计（v6/v2 输入） | `scripts/run_nvc_stage1_stage2_audit.py` | [审计合同](configs/physiology_semantic_tokenizer/nvc_coupling_audit_v2.yaml) · [阶段测试](../tests/test_nvc_stage1_stage2_audit.py) |

### 早期实验与独立方法包

- 旧命令保留在原有 `*.py` 与 `scripts/` 路径。按[配置索引](configs/physiology_semantic_tokenizer/README.md)或[历史命令目录](../docs/archive/20261203_legacy/EXPERIMENTS_README.md)查找 Step5、T3、R 系列、观测分解和掩蔽搜索。
- 历史对比和 Croce 验证分别由 [comparative_methods/](../comparative_methods/) 和 [croce_validation/](../croce_validation/) 维护。历史回放使用各自合同和结果目录。
- 本地 `archive/` 仅按明确路径访问。保留路径与版本的规则见[结果索引](RESULTS_INDEX.md#retention)。

历史命令目录是当时的记录。查找未列出的实现时，可以按系列筛选 Git 跟踪的脚本、配置与测试，
再查找合同的直接引用。以四流动力学为例，下面的命令只检索代码和配置。

```bash
git ls-files -- experiments/scripts experiments/configs tests | grep 'four_stream_dynamics'
git grep -n -F 'four_stream_dynamics_v1.yaml' -- experiments/scripts experiments/configs src tests
```

## 执行约定

在仓库根目录使用 `PYTHONPATH=.` 和 `.venv/bin/python`。先按[实验计划](../docs/EXPERIMENT_PLAN.md)完成合成、演练和冒烟验证。
大型训练、缓存生产与扫描由 `systemd --user` 等独立服务监督，按实测资源限制并发和各工作进程的数值库线程。
历史命令和测试的存在不授予实测或保护数据访问权限。
