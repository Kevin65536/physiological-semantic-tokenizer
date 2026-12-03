# Retained result index

_Evidence surface updated 2026-11-25; payload-pruning record retained from
2026-07-30_

This index identifies the experiment material kept for routine reading,
comparison, and paper review. A retained result is defined by its
conclusion and provenance package, not by keeping every intermediate tensor or
checkpoint.

This file owns retention and evidence locations, not current project state. Status
terms in its tables describe the retained artifact at its recorded snapshot. Use the
generated [`PROJECT_STATUS.md`](../docs/PROJECT_STATUS.md) for current execution and
scientific verdicts. Its owning record is
[`research_state/registry.json`](../research_state/registry.json); experiment designs
and access boundaries remain in the [experiment plan](../docs/EXPERIMENT_PLAN.md)
and [data contract](../docs/DATA_CONTRACT.md).

The [fixed-vocabulary four-stream campaign](runs/physiology_semantic_tokenizer/four_stream_iteration/20261201_v1/summary.json) links the round decisions, paired reader and attribute comparisons, subject-level predictions, real-source interventions and waveform audits. Its [baseline identity table](runs/physiology_semantic_tokenizer/four_stream_iteration/20261201_v1/audit/baseline_identity.csv) keeps the models, input coordinates and scoring populations attached to their original evidence. The [versioned continuation](runs/physiology_semantic_tokenizer/four_stream_iteration/20261201_v2/summary.json) indexes the later paired task results, physical screens, waveform and dictionary checks, retained failures and recovery details.

The [physiology and sequence atlas](runs/physiology_semantic_tokenizer/typed_span_expanded/20261127_v2/physiology_atlas_20261130_v1/atlas_v2/REPORT.pdf)
traces frozen EEG and Hb words back to their measured waveforms, sequence controls,
and masked-reader scores. Its [page index](runs/physiology_semantic_tokenizer/typed_span_expanded/20261127_v2/physiology_atlas_20261130_v1/atlas_v2/views.csv)
identifies each comparison and its source. The emission ledgers for
[seed 17](runs/physiology_semantic_tokenizer/typed_span_expanded/20261127_v2/physiology_atlas_20261130_v1/atlas_v2/emissions_17.csv.gz) and
[seed 43](runs/physiology_semantic_tokenizer/typed_span_expanded/20261127_v2/physiology_atlas_20261130_v1/atlas_v2/emissions_43.csv.gz) join words to events, sites,
and two-second slots. The [Hb motif members](runs/physiology_semantic_tokenizer/typed_span_expanded/20261127_v2/physiology_atlas_20261130_v1/atlas_v2/hb_family_motif_members.csv),
[per-person support](runs/physiology_semantic_tokenizer/typed_span_expanded/20261127_v2/physiology_atlas_20261130_v1/atlas_v2/hb_family_motif_people.csv), and
[within-window shuffle counts](runs/physiology_semantic_tokenizer/typed_span_expanded/20261127_v2/physiology_atlas_20261130_v1/atlas_v2/hb_family_motif_shuffle.csv)
support the paired-seed trajectory and order comparisons.

The [three-task pattern screen](runs/physiology_semantic_tokenizer/task_pattern_expansion/20261127_v1/summary.json)
retains the [illustrated report](runs/physiology_semantic_tokenizer/task_pattern_expansion/20261127_v1/report_v1/REPORT.pdf),
[complete pattern catalog](runs/physiology_semantic_tokenizer/task_pattern_expansion/20261127_v1/report_v1/pattern_catalog.csv),
cross-dataset transfer, conditional event pairs and matched Hb slope controls.

The [n-back function screen](runs/physiology_semantic_tokenizer/nback_function_screen/20261127_v1/summary.json) retains subject-level load, response-order and perturbation contrasts. Its [illustrated report](runs/physiology_semantic_tokenizer/nback_function_screen/20261127_v1/report_v2/REPORT.pdf) includes the [block-order and quantization check](runs/physiology_semantic_tokenizer/nback_function_screen/20261127_v1/order_check_v1/summary.json).

The [n-back typed-lag span screen](runs/physiology_semantic_tokenizer/typed_span/20261127_v1/summary.json) retains [paired masking controls](runs/physiology_semantic_tokenizer/typed_span/20261127_v1/paired_people.csv) and [waveform reconstruction by person](runs/physiology_semantic_tokenizer/typed_span/20261127_v1/completion_wave_by_person.csv).

The [four-task typed-span expansion](runs/physiology_semantic_tokenizer/typed_span_expanded/20261127_v2/summary.json) retains the [paired-event ledger](runs/physiology_semantic_tokenizer/typed_span_expanded/20261127_v2/events.csv), [cross-seed motif comparison](runs/physiology_semantic_tokenizer/typed_span_expanded/20261127_v2/same_motif_summary.csv), [per-person attention contrasts](runs/physiology_semantic_tokenizer/typed_span_expanded/20261127_v2/paired_attention_people.csv), and [illustrated report](runs/physiology_semantic_tokenizer/typed_span_expanded/20261127_v2/report_v2/REPORT.pdf).

The [all-native-channel masked pretraining review](runs/physiology_semantic_tokenizer/all_channel_span/20261127_v1/evaluation_v1/summary.json) retains [subject and seed contrasts](runs/physiology_semantic_tokenizer/all_channel_span/20261127_v1/evaluation_v1/person_seed.csv), [mask families by dataset](runs/physiology_semantic_tokenizer/all_channel_span/20261127_v1/evaluation_v1/mask_by_dataset.csv), and per-event scores for [seed 17](runs/physiology_semantic_tokenizer/all_channel_span/20261127_v1/seed_17/development.csv.gz) and [seed 43](runs/physiology_semantic_tokenizer/all_channel_span/20261127_v1/seed_43/development.csv.gz).

The [two-seed science ablation run](runs/physiology_semantic_tokenizer/science_ablations/20261126_v1/) retains the independent EEG matrix, Hb-side replication, measured and synthetic time views, dimension replay and frozen WG transfer. Its [contract](configs/physiology_semantic_tokenizer/science_ablations_v1.yaml) distinguishes the common short refits from the historical full-budget models.

The [frozen science screen](runs/physiology_semantic_tokenizer/frozen_science_screen/20261126_v1/summary.json) retains paired EEG bridge and sequence contrasts, the Hb reference comparison, per-slot perturbation effects and a historical selection replay under the [first-batch contract](configs/physiology_semantic_tokenizer/frozen_science_screen_v1.yaml).

The [frozen-screen cell records](runs/physiology_semantic_tokenizer/frozen_science_screen/20261126_v1/retained_cell_records.jsonl) and [ablation cell records](runs/physiology_semantic_tokenizer/science_ablations/20261126_v1/retained_cell_records.jsonl) preserve each run-relative path and its recorded contents. Replaying model inference requires the local input arrays and checkpoints.

The [EEG input and encoder diagnostics](runs/physiology_semantic_tokenizer/eeg_encoder_diagnostics/20261126_v1/) retain terminal component and spectral scores, fixed-window waveforms, paired subject contrasts and checkpoint monitor curves under the [matched architecture contract](configs/physiology_semantic_tokenizer/eeg_encoder_diagnostics_v1.yaml).

The [EEG frozen-decoder run](runs/physiology_semantic_tokenizer/eeg_frozen_decoder/20261126_v1/) keeps the launch record, per-arm training and development monitor histories, integer reconstruction scores and fixed-window waveforms under the [decoder comparison contract](configs/physiology_semantic_tokenizer/eeg_frozen_decoder_v1.yaml).

[开放研究协议](configs/physiology_semantic_tokenizer/open_research_v4.yaml)串联不同问题的实测证据。[等码率与参数的时间结构对照](runs/physiology_semantic_tokenizer/open_research/20261201_v4/codec_budget/summary.json)及[跨任务词表复验](runs/physiology_semantic_tokenizer/open_research/20261201_v4/codec_transfer/summary.json)评价双色轨迹。[同词表的任务读出](runs/physiology_semantic_tokenizer/open_research/20261201_v4/codec_utility/summary.json)比较压缩后的双模态输入与原始有序读出。[时滞训练与来源替换](runs/physiology_semantic_tokenizer/open_research/20261201_v4/lag/summary.json)和[按被试校准的 n-back 区间](runs/physiology_semantic_tokenizer/open_research/20261201_v4/dispersion_calibration/summary.json)分别检验 EEG 对测量值与预测误差的贡献。 独立心算采集的[预设主要比较](runs/physiology_semantic_tokenizer/open_research/20261201_v4/cmx_transfer/codec/summary.json)和[等参数次要比较](runs/physiology_semantic_tokenizer/open_research/20261201_v4/cmx_transfer/budget/summary.json)分别保留校准及逐人证据。[九页中文报告](runs/physiology_semantic_tokenizer/open_research/20261201_v4/report_v1/report.pdf)汇总本阶段的实测结果。[五页补编](runs/physiology_semantic_tokenizer/open_research/20261201_v4/report_supplement_v1/report.pdf)对照同词表效用、独立采集的任务与重复记录、实际传输位数和运动想象的双侧复测。


The v5 public research reports cover [MIND direction and timing](runs/physiology_semantic_tokenizer/open_research/20261201_v5/report_mind_v1/report.pdf), [measured shape families and future-state prediction](runs/physiology_semantic_tokenizer/open_research/20261201_v5/report_mind_shape_atlas_v1/report.pdf), [fixed-rate DLR telemetry](runs/physiology_semantic_tokenizer/open_research/20261201_v5/report_dlr_packet_v1/report.pdf), and [cross-instrument transfer of the color relationship](runs/physiology_semantic_tokenizer/open_research/20261201_v5/report_shape_transport_v1/report.pdf). Each report identifies its measurement, model and score sources.


The [record-level cardiac report](runs/physiology_semantic_tokenizer/open_research/20261202_v6/report_record_cardiac_v1/report.pdf) links the independent chest-reference checks, physical and supervised estimates, within-person task changes and source-substitution controls.

The [pairing and source qualification supplement](runs/physiology_semantic_tokenizer/open_research/20261202_v6/report_pairing_and_source_v1/report.pdf) covers exhaustive EEG substitution and the independent Zenodo chest-strap pilot.

The [single-color shape report](runs/physiology_semantic_tokenizer/open_research/20261202_v7/report_color_completion_v1/report.pdf) compares four-bit recovery of the omitted concentration trace with continuous and mispaired models, and replays nonadjacent history in two acquisitions.

The [independent chest-strap transport report](runs/physiology_semantic_tokenizer/open_research/20261202_v7/report_zenodo_transport_v1/report.pdf) compares seven people across two dates, physical and learned optical estimates, and substitutions of each sensor.

The [later-date chest-strap evaluation](runs/physiology_semantic_tokenizer/open_research/20261202_v7/report_zenodo_anchor_v1/report.pdf) compares resident and group offsets. The [Shin six-label enrollment report](runs/physiology_semantic_tokenizer/open_research/20261202_v7/report_mi_enrollment_v1/shin_六标签入组方向顺序解码.pdf) evaluates subsequent recordings and replays the individual calibration labels.

The [visuomotor latency report](runs/physiology_semantic_tokenizer/open_research/20261202_v8/report_visuomotor_latency_v1_1/export_v2/report.pdf) measures the added value of prestimulus sensing over task and behavioral history. The [one-byte state report](runs/physiology_semantic_tokenizer/open_research/20261202_v8/report_state_packet_v1_2/report.pdf) covers both modality allocations, nonoverlapping EEG transitions, and the corrected marginal readouts. The [pooled sensor book](runs/physiology_semantic_tokenizer/open_research/20261202_v8/state_packet_v1_2/reference_book_public.npz) and [installed behavioral receiver](runs/physiology_semantic_tokenizer/open_research/20261202_v8/state_packet_v1_2/reference_receiver_public.json) form a single reusable model.

The visuomotor follow-up retains the [early electrical response](runs/physiology_semantic_tokenizer/open_research/20261202_v9/visuomotor_evoked_v1/summary_public.json), [continuous optical response](runs/physiology_semantic_tokenizer/open_research/20261202_v9/visuomotor_optical_fir_v1/summary_public.json), [independent replay](runs/physiology_semantic_tokenizer/open_research/20261202_v9/visuomotor_optical_fir_v1/independent_verification_public.json), and [eye-tracker timing pilot](runs/physiology_semantic_tokenizer/open_research/20261202_v9/visuomotor_gaze_pilot_v1/summary_public.json).

## Git reading package and local archive

Git keeps the linked conclusions, endpoint/comparison tables, compact run and
source identities, selected reports, and the images and provenance needed to
read those reports. Use [Find results by question](#find-results-by-question)
for the scientific reading route.

Full task records, fitted/prepared arrays, frozen replay-source copies, logs and
superseded report exports are archived **locally at their original dated paths**.
They are excluded from Git tracking, so a fresh checkout supports result reading
while detailed replay uses the local archive. The
[2026-11-06 retention record](#git-retention-update--2026-11-06) identifies the
scope, preserved evidence and pre-archive Git revision. The directory-level rules
in `.gitignore` cover generated runs and both existing report roots; new selected
reading artifacts are admitted with explicit `git add -f -- <file>`.

## Strict EEG increments, Hb trend vocabularies and joint Q1 — 2026-11-26

The [six-page report](runs/physiology_semantic_tokenizer/four_stream_evidence/20261126_v3/analysis_v1/REPORT.pdf) and [suite summary](runs/physiology_semantic_tokenizer/four_stream_evidence/20261126_v3/summary.json) accompany the [strict block-kernel comparisons](runs/physiology_semantic_tokenizer/four_stream_evidence/20261126_v3/a/contrasts.csv), [matched residual comparisons](runs/physiology_semantic_tokenizer/four_stream_evidence/20261126_v3/b/contrasts.csv), [Hb quadrant composition](runs/physiology_semantic_tokenizer/four_stream_evidence/20261126_v3/words/composition.csv), [per-person per-word evidence](runs/physiology_semantic_tokenizer/four_stream_evidence/20261126_v3/words/subject_word_statistics.csv.gz) and [double-Q1 record replication](runs/physiology_semantic_tokenizer/four_stream_evidence/20261126_v3/patterns/double_q1_people.csv). The [corrected prior report](runs/physiology_semantic_tokenizer/four_stream_conditional/20261126_v2/analysis_v2/REPORT.pdf) labels the aggregate over the other 14 slots explicitly.

## Four-stream conditional increments and word-generation transfer — 2026-11-26

The [registered summary](runs/physiology_semantic_tokenizer/four_stream_conditional/20261126_v2/summary.json) and [visual report](runs/physiology_semantic_tokenizer/four_stream_conditional/20261126_v2/analysis_v1/REPORT.pdf) cover same-donor sensitivity, the [Hb information bridge](runs/physiology_semantic_tokenizer/four_stream_conditional/20261126_v2/bridge_contrasts.csv), nested readers, strict common-coordinate and cross-task scoring. The [spatial contrasts](runs/physiology_semantic_tokenizer/four_stream_conditional/20261126_v2/transfer/spatial_contrasts.csv), [Hb vocabulary census](runs/physiology_semantic_tokenizer/four_stream_conditional/20261126_v2/transfer/hb_dictionary_replication.csv) and [whole-window sequence null](runs/physiology_semantic_tokenizer/four_stream_conditional/20261126_v2/transfer/joint_family_null.csv.gz) retain separate supports.

## Stage-2 four-stream future attributes on n-back — 2026-11-26

The [paired visual analysis](runs/physiology_semantic_tokenizer/four_stream_stage2/20261126_cached_v1/visual_analysis_v2/REPORT.pdf) shows individual, sensor, horizon and chromophore effects alongside the continuous-history and pairing controls. The [audit workbook](runs/physiology_semantic_tokenizer/four_stream_stage2/20261126_cached_v1/visual_analysis_v2/分析数据.xlsx) includes recomputed scores, per-seed effects and the physical-unit example predictions.

The [canonical cached-Hb contrasts](runs/physiology_semantic_tokenizer/four_stream_stage2/20261126_cached_v1/contrasts.csv) and [native-window sensitivity contrasts](runs/physiology_semantic_tokenizer/four_stream_stage2/20261126_v1/contrasts.csv) use the same [public event, clock and donor ledger](runs/physiology_semantic_tokenizer/four_stream_stage2/20261126_v1/panel.csv). The [canonical site/horizon scores](runs/physiology_semantic_tokenizer/four_stream_stage2/20261126_cached_v1/site_horizon_scores.csv.gz) and [native-coordinate site/horizon scores](runs/physiology_semantic_tokenizer/four_stream_stage2/20261126_v1/site_horizon_scores.csv.gz) preserve seed, person, site, lag and chromophore. Each run retains its input scales, alternative-decomposition distortion, subject results and terminal replay checks.

## Four-stream sensor atlas — 2026-11-26

The [sensor nodes](runs/physiology_semantic_tokenizer/four_stream_atlas/20261126_v1/atlas_nodes.csv) retain train and development family occupancy, opportunities and subject support. The [family occupancy map](runs/physiology_semantic_tokenizer/four_stream_atlas/20261126_v1/sensor_occupancy.png), [measured Hb member trends](runs/physiology_semantic_tokenizer/four_stream_atlas/20261126_v1/hb_member_trends.png) and [paired S/O readouts](runs/physiology_semantic_tokenizer/four_stream_atlas/20261126_v1/so_readout.png) have separate denominators. The [completion record](runs/physiology_semantic_tokenizer/four_stream_atlas/20261126_v1/summary.json) identifies the source audit and observation support.

## Full nonoverlapping 30-second masked search — 2026-11-26

The [Chinese visual analysis](runs/physiology_semantic_tokenizer/aligned_masked_search/20261126_full_nonoverlap_v3/visual_analysis_v1/REPORT.pdf) and [evidence workbook](runs/physiology_semantic_tokenizer/aligned_masked_search/20261126_full_nonoverlap_v3/visual_analysis_v1/evidence.xlsx) compare physiological readouts, both cross-modal prediction directions, local masked-ID scores and training coverage. The [selection](runs/physiology_semantic_tokenizer/aligned_masked_search/20261126_full_nonoverlap_v3/A_selection.json) and [training summary](runs/physiology_semantic_tokenizer/aligned_masked_search/20261126_full_nonoverlap_v3/training_summary.json) own the registered gates and stage outcomes.

## Frozen-code M0–M4 masked pretraining — 2026-11-26

The [development summary](runs/physiology_semantic_tokenizer/aligned_masked_pretraining/20261126_v1/summary.json) links fixed-budget fits, whole-modality and span scores, late fusion and measured Hb. The [paired subject contrasts](runs/physiology_semantic_tokenizer/aligned_masked_pretraining/20261126_v1/paired_differences.csv) compare true-pair and wrong-trial training. The [prior comparisons](runs/physiology_semantic_tokenizer/aligned_masked_pretraining/20261126_v1/baseline_gains.csv) give bits per hidden ID on the same development support.

## Frozen analysis of the aligned S/O tokenizers — 2026-11-26

The [Chinese visual report](runs/physiology_semantic_tokenizer/aligned_token_audit/20261126_v1/report_v2/REPORT.pdf), [64-item evidence catalogue](runs/physiology_semantic_tokenizer/aligned_token_audit/20261126_v1/report_v2/evidence.csv) and [portable report with tables](runs/physiology_semantic_tokenizer/aligned_token_audit/20261126_v1/report_v2/report_bundle.zip) cover member waveforms, readouts, sequence controls, native positions, event modulation and measured Hb prediction. The [verified run summary](runs/physiology_semantic_tokenizer/aligned_token_audit/20261126_v1/summary.json) identifies the checkpoints’ width, panel denominators and report checks.

## Aligned 128-dimensional single-VQ refit — 2026-11-26

The [terminal summary and checkpoint paths](runs/physiology_semantic_tokenizer/single_vq_aligned/20261126_v1/summary.json) cover the v3 EEG C and paired Hb refit. The [pairing checks](runs/physiology_semantic_tokenizer/single_vq_aligned/20261126_v1/pairing.json) identify the seed-matched comparisons and per-dataset NMSE differences.

## Continuous-span EEG S projection and formal two-seed migration test — 2026-11-25

The [paired waveform report](runs/physiology_semantic_tokenizer/continuous_projection_so/20261125_v2/review_v2/连续投影修正与双种子迁移测试.pdf) compares the repaired continuous target, the original block projection and the v3 teacher, and reviews the two seed-matched 10,000-step evaluations. The [replacement checks](runs/physiology_semantic_tokenizer/continuous_projection_so/20261125_v2/migration_checks.csv), [per-person scores](runs/physiology_semantic_tokenizer/continuous_projection_so/20261125_v2/people.csv), [matched token members](runs/physiology_semantic_tokenizer/continuous_projection_so/20261125_v2/member_comparison.csv), [shift agreement](runs/physiology_semantic_tokenizer/continuous_projection_so/20261125_v2/natural_shift_people.csv) and [rank census](runs/physiology_semantic_tokenizer/continuous_projection_so/20261125_v2/rank_census.csv) retain the primary denominators.

The [four-dataset X/S/O phase atlas](runs/physiology_semantic_tokenizer/continuous_projection_so/20261125_v2/phase_atlas_v2/XSO_时域频域与相位对比.pdf) links representative teacher-target waveforms to their spectra, cross-phase and alpha phase on the same development windows. The [per-component measurements](runs/physiology_semantic_tokenizer/continuous_projection_so/20261125_v2/phase_atlas_v2/metrics.csv) and [selection ledger](runs/physiology_semantic_tokenizer/continuous_projection_so/20261125_v2/phase_atlas_v2/selection.csv) preserve the figures’ denominators.

The [Visual S14 alpha audit](runs/physiology_semantic_tokenizer/continuous_projection_so/20261125_v2/alpha_peak_audit_v1/case.png) shows the cap ablation, time segments and electrode distribution. The [CP4 member and matched control](runs/physiology_semantic_tokenizer/continuous_projection_so/20261125_v2/alpha_peak_audit_v1/cp4_member.png) link the example to the [frozen v3 token spectra](runs/physiology_semantic_tokenizer/continuous_projection_so/20261125_v2/alpha_peak_audit_v1/tokens.png) and [subject-weighted contrasts](runs/physiology_semantic_tokenizer/continuous_projection_so/20261125_v2/alpha_peak_audit_v1/token_contrasts.csv).

The [non-alpha X/S/O atlas](runs/physiology_semantic_tokenizer/continuous_projection_so/20261125_v2/nonalpha_peak_audit_v1/nonalpha_XSO.pdf) compares delta, theta, beta and low-gamma candidates from the same retained validation panel. The [full screening ledger](runs/physiology_semantic_tokenizer/continuous_projection_so/20261125_v2/nonalpha_peak_audit_v1/screen.csv) and [paired time- and frequency-domain measurements](runs/physiology_semantic_tokenizer/continuous_projection_so/20261125_v2/nonalpha_peak_audit_v1/examples.csv) document selection and spectral confounds.

## Temporal projection of EEG S targets and fixed-budget VQ — 2026-11-25

The [Chinese paired waveform report](runs/physiology_semantic_tokenizer/temporal_projection_so/20261125_v1/review_v1/低维时间投影_S目标与单级VQ配对实验.pdf)
covers the [target gate](runs/physiology_semantic_tokenizer/temporal_projection_so/20261125_v1/summary.json),
[per-subject reconstruction errors](runs/physiology_semantic_tokenizer/temporal_projection_so/20261125_v1/vq_screen/subject_scores.csv)
and [frozen-ID attribute audit](runs/physiology_semantic_tokenizer/temporal_projection_so/20261125_v1/vq_screen/word_attribute_gain.csv).

The [S and O real-member atlas](runs/physiology_semantic_tokenizer/temporal_projection_so/20261125_v1/token_members_v1/review_v2/S_O_token_真实波形与频谱.pdf) traces frozen IDs back to held-out voltage, matched spectra, code pairs and independent EOG. [Within-person comparisons](runs/physiology_semantic_tokenizer/temporal_projection_so/20261125_v1/token_members_v1/people.csv) and [projection-adjusted alpha contrasts](runs/physiology_semantic_tokenizer/temporal_projection_so/20261125_v1/token_members_v1/alpha_specificity.csv) retain the denominators and direction for each person.

## EEG soft-power target pilot — 2026-11-25

The [paired target report](runs/physiology_semantic_tokenizer/soft_power_so_pilot/20261125_v1/review_v1/EEG_SO_目标配对比较.pdf) includes eight subject-level voltage examples, natural EOG, controlled injections and frequency-band allocation. The [run summary](runs/physiology_semantic_tokenizer/soft_power_so_pilot/20261125_v1/summary.json) and [subject-paired contrasts](runs/physiology_semantic_tokenizer/soft_power_so_pilot/20261125_v1/paired_contrasts.csv) retain the three-method comparison.

## Frozen final-C interpretability audit — 2026-11-25

The [Chinese visual report](runs/physiology_semantic_tokenizer/single_vq_final_c_audit/20261125_v1/report_v3/REPORT.pdf), [full-resolution figure collection](runs/physiology_semantic_tokenizer/single_vq_final_c_audit/20261125_v1/report_v3/index.html), and [verified endpoint summary](runs/physiology_semantic_tokenizer/single_vq_final_c_audit/20261125_v1/summary.json) cover both frozen EEG C seeds, unchanged Hb references, actual waveform/token examples, context replacements, and the matched event and measured-Hb screens.

## Fixed-capacity EEG continuous and hard objective comparison — 2026-11-25

The [four terminal models](runs/physiology_semantic_tokenizer/single_vq_dynamic_factorial/20261125_v1/factorial.csv) compare the original waveform objective with a decoded EEG-S spectral constraint. The [paired contrasts](runs/physiology_semantic_tokenizer/single_vq_dynamic_factorial/20261125_v1/contrasts.csv) include the difference in objective effects between representations. The [hard-ID gain](runs/physiology_semantic_tokenizer/single_vq_dynamic_factorial/20261125_v1/hard_id_gain.csv) measures the additional information in individual emitted integers. The [run summary](runs/physiology_semantic_tokenizer/single_vq_dynamic_factorial/20261125_v1/summary.json) records matched supports and waveform guardrails.

## Single-VQ real members, sequence controls and measured Hb — 2026-11-25

The [member atlas and result tables](runs/physiology_semantic_tokenizer/single_vq_relations/20261125_v1/index.html) cover training-selected words, matched observations, failures, short sequences, paired event support and the independent measured-Hb screen. The [completion manifest](runs/physiology_semantic_tokenizer/single_vq_relations/20261125_v1/summary.json) identifies the populations and denominators.

## EEG-S spectral loss placement review — 2026-11-25

The [Chinese result report](runs/physiology_semantic_tokenizer/single_vq_spectral_location/20261125_v1/review_20261125_v1/EEG-S_频谱损失位置_结果报告.pdf) covers the three-arm screen and paired second-seed comparison. The [figure and table package](runs/physiology_semantic_tokenizer/single_vq_spectral_location/20261125_v1/review_20261125_v1/图表与配对数据.zip) includes the subject contrasts, actual word members and fixed waveform cases. The [renderer](scripts/render_single_vq_spectral_report.py) consumes retained development evidence and writes to a fresh versioned output directory.

## Frozen single-VQ attribute readouts — 2026-11-25

The [development result](runs/physiology_semantic_tokenizer/single_vq_readout/20261125_v1/summary.json) links each branch and seed to its actual support. The [macro gain table](runs/physiology_semantic_tokenizer/single_vq_readout/20261125_v1/macro_gains.csv) compares conditional means, training-selected shrinkage, matched linear probes and decoded attributes. [Coverage](runs/physiology_semantic_tokenizer/single_vq_readout/20261125_v1/support.csv) counts valid patches within each dataset. [Paired contrasts](runs/physiology_semantic_tokenizer/single_vq_readout/20261125_v1/paired_differences.csv) use development subjects as the resampling unit. Each branch directory holds dataset and subject scores and the training-only fold selections. The parent [capacity scoreboard](runs/physiology_semantic_tokenizer/single_vq_capacity/20261124_v1/review_20261124_v1/tables/scoreboard.csv) retains the reconstruction comparisons.

## EEG word patterns compared with CodeBrain Figure 4 — 2026-11-24

The [illustrated comparison](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261124_full_qc_retrain_v1/evaluation/codebrain_figure4_v1/comparison.pdf) shows single-word waveforms and spectra alongside observed same-electrode S/O pairs. The [pair controls](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261124_full_qc_retrain_v1/evaluation/codebrain_figure4_v1/pair_controls.csv) and [training-to-development contrasts](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261124_full_qc_retrain_v1/evaluation/codebrain_figure4_v1/partner_span.csv) give the sample sizes and corresponding estimates.

## EEG and fNIRS codebook t-SNE after window QC — 2026-11-24

The [PDF atlas](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261124_full_qc_retrain_v1/evaluation/physiology_tsne_v1/atlas.pdf) and [HTML figures](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261124_full_qc_retrain_v1/evaluation/physiology_tsne_v1/index.html) show the fitted codebook centers, their observed two-second development patches and the frequency of word use. The [per-word table](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261124_full_qc_retrain_v1/evaluation/physiology_tsne_v1/word_map.csv.gz) links both projections to the physiological attributes. The [geometry checks](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261124_full_qc_retrain_v1/evaluation/physiology_tsne_v1/geometry_checks.csv) measure nearest-neighbor retention, and the [attribute checks](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261124_full_qc_retrain_v1/evaluation/physiology_tsne_v1/attribute_checks.csv) compare neighboring words and training–development agreement.

## Two-day tokenizer design review — 2026-11-22/23

The [illustrated Chinese review](../docs/reports/interpretability_analysis/20261124_tokenizer_directions_v1/tokenizer_review.pdf) reviews the completed attempts and the subsequent component searches through November 23. The [design map](../docs/reports/interpretability_analysis/20261124_tokenizer_directions_v1/01_design.png), [matched development baselines](../docs/reports/interpretability_analysis/20261124_tokenizer_directions_v1/02_development.png), [EEG reconstruction and single-ID comparison](../docs/reports/interpretability_analysis/20261124_tokenizer_directions_v1/03_eeg_comparison.png), [Hb reconstruction and shape comparison](../docs/reports/interpretability_analysis/20261124_tokenizer_directions_v1/04_hb_comparison.png), [actual word members](../docs/reports/interpretability_analysis/20261124_tokenizer_directions_v1/05_word_members.png) and [difficult waveforms](../docs/reports/interpretability_analysis/20261124_tokenizer_directions_v1/06_difficult_waveforms.png) are included in Git.

| Comparison | Retained numerical evidence in Git |
| --- | --- |
| Unified retraining, fixed comparison and historical integer replay | [Matched metrics](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261122_unified_base_g1_v1/v2_comparison_20261122_v2/metrics.csv), [five-model completion record](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261122_unified_base_g1_v1/controller.json), [integer replay](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261123_integer_replay_audit_v1/summary.json) |
| Search directions, negative results and joint reviews | [Decision log](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261123_joint_baseline_v1/decision_log.jsonl), [spatial and Hb review](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261123_joint_baseline_v1/qualification_review_v5.json), [component and phase review](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261123_joint_baseline_v1/qualification_review_v6.json), [frequency-word review](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261123_joint_baseline_v1/qualification_review_v7.json), [matched direct/residual and seed comparison](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261123_joint_baseline_v1/qualification_review_v8.json) |
| Actual EEG words, assignment changes and event replacement | [Frequency-word gains](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261123_joint_baseline_v1/component_source_transfer/band_exchange_words_v1/single_word_results.csv), [paired residual benefit](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261123_joint_baseline_v1/component_source_transfer/cross_branch_innovations_capacity_v2/paired_direct_gain.json), [montage waveform comparison](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261123_joint_baseline_v1/component_source_transfer/montage_word_search_v1/visual_review_v1/audit_zh.md), [same-word attribute audit](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261123_joint_baseline_v1/component_source_transfer/montage_word_search_v1/single_word_v1/summary.json), [event replacement](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261123_joint_baseline_v1/component_source_transfer/native_event_replacement_v2/summary.json) |
| Hb integer readout, local shape and visible-input source diagnostics | [Integer readout and full development](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261123_joint_baseline_v1/hb_native_id_readout/v1/audit_zh.md), [single-word attributes](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261123_joint_baseline_v1/pattern/hb_component_transfer_v2_tail_screen_v1/numerical_summary.json), [nonlinear source comparison](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261123_joint_baseline_v1/component_source_transfer/hb_nonlinear_event_source_v1/summary.json) |

Detailed replay archives, model weights, full member atlases and earlier report exports in the November 23 index below are available in the local run tree.

## Four-branch waveform and single-ID audit — 2026-11-23

The [array-measurement audit](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261123_joint_baseline_v1/audit_report_20261123_array_measurement_v2.pdf), [joint qualification review](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261123_joint_baseline_v1/qualification_review_v8.json), and [replay and evidence archive](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261123_joint_baseline_v1/array_measurement_research_delivery_v1.zip) cover the two independently trained pilot/residual dictionaries, actual single-word atlas, and paired Hb controls.

The [Chinese audit](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261123_joint_baseline_v1/joint_tokenizer_development_audit_20261123_v7_fontfix_v2.pdf) and [qualification record](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261123_joint_baseline_v1/qualification_review_v7.json) link the matched waveform, real-word, cross-seed and repeated-event evidence. The [current research archive](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261123_joint_baseline_v1/conditional_codec_supplement_20261123_v1.zip) includes the [frozen inference references](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261123_joint_baseline_v1/component_source_transfer/integer_sum_source_v1/full_train_replay_v1/four_branch_development_and_training_replay_v1.zip), the [frequency-tagged four-branch research model](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261123_joint_baseline_v1/component_source_transfer/band_exchange_words_v1/fold0_four_branch_replay_v1/fold0_four_branch_research_reference.zip) and its [actual-word atlas](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261123_joint_baseline_v1/component_source_transfer/band_exchange_words_v1/word_atlas_v1/index_v3.html). The earlier [complete development member atlas](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261123_joint_baseline_v1/local_energy_pair_replay_v1/member_atlas/index.html) remains available locally.

## Dual-component tokenizer A–E and four-bit word coordinates — 2026-11-20/21

| Question | Retained reading package |
| --- | --- |
| What explains the reconstruction gap and what can an individual ID recover? | [A/B illustrated review](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261120_input_quantization_b_v1/phase_ab_review_v1/AB_review.pdf), [subject, dataset and code tables](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261120_input_quantization_b_v1/phase_ab_review_v1/AB_tables.xlsx), [phase C component/color contrasts](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261120_input_quantization_b_v1/phase_c_v1/phase_c.xlsx) |
| Does the continuous EEG frequency gain survive K128? | [D/E review](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261120_eeg_band_de_v1/phase_e_review_v1/DE_review.pdf), [paired endpoints and atlas](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261120_eeg_band_de_v1/phase_e_review_v1/DE_tables.xlsx), [stopping decision](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261120_eeg_band_de_v1/summary.json) |
| Does ranking the measured features stabilize words while preserving their attributes? | [Stability and readout figure](runs/physiology_semantic_tokenizer/observation_factorization/20261120_word_stability_v2/word_stability.png), [per-modality decisions](runs/physiology_semantic_tokenizer/observation_factorization/20261120_word_stability_v2/summary.json), [subject-level agreement](runs/physiology_semantic_tokenizer/observation_factorization/20261120_word_stability_v2/subject_agreement.csv.gz), [pre-signal failure](runs/physiology_semantic_tokenizer/observation_factorization/20261120_word_stability_v1/controller.json) |
| Which Hb coordinate transform preserves known slopes in simulation? | [Level-rank ablation figure](runs/physiology_semantic_tokenizer/observation_factorization/20261120_hb_coordinate_sim_v1/level_rank_contrasts.png), [all four coordinate arms](runs/physiology_semantic_tokenizer/observation_factorization/20261120_hb_coordinate_sim_v1/summary.json), [paired generator replicates](runs/physiology_semantic_tokenizer/observation_factorization/20261120_hb_coordinate_sim_v1/population_scores.csv.gz) |

## D0/D1/H1/E1 development results — 2026-11-19

The [six-page phase report](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261119_e1_waveform8_v1/phase_review_v1/D0_D1_H1_E1_results.pdf)
includes the E1 matched checkpoint and spectrum figures and the original four diagnostic pages.
The [compact results](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261119_e1_waveform8_v1/phase_review_v1/phase_results.json)
retain all five formal models' validation milestones, all six D0 statuses, D1 dataset results,
H1 paired contrasts, and the G1/E1 subject, dataset, component and frequency-band comparisons.
The E1 endpoints were recomputed from both 10,000-step validation arrays after checking input identity.

## D0/D1/H1 development review — 2026-11-19

The [completion review](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261118_d0_d1_h1_v1/review_20261119_v1/completion_review.json)
links the fixed-step outcomes, assignment checks and paired validation contrasts.
The [illustrated Chinese report](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261118_d0_d1_h1_v1/review_20261119_v1/D0_D1_H1_results_20261119_v1.pdf)
uses the completed D0 outputs and G1/D1/H1 validation evaluations. The original
D0 service exception remains in `base-d0.log`; the two G1 Hb recovery files
in D0 record agreement against the original per-input NMSE.

## Observation-pattern baseline development package — 2026-11-20

Start with the [Chinese results at a glance: key numbers, final waveforms and token atlas](runs/physiology_semantic_tokenizer/observation_factorization/README.md), [five-page Chinese review](runs/physiology_semantic_tokenizer/observation_factorization/20261120_baseline_review_v1/observation_baseline_review.pdf), [frozen portable tokenizer and demo](runs/physiology_semantic_tokenizer/observation_factorization/20261120_release_v1/observation_baseline.zip), [final reconstructions from four fixed examples](runs/physiology_semantic_tokenizer/observation_factorization/20261120_release_v1/selected_waveforms.png) or [machine-readable decision card](runs/physiology_semantic_tokenizer/observation_factorization/20261120_release_v1/decision.json). The [last same-budget EEG ablation](runs/physiology_semantic_tokenizer/observation_factorization/20261120_gain_v1/summary.json) retains the [signed frequency bias by amplitude stratum](runs/physiology_semantic_tokenizer/observation_factorization/20261120_gain_v1/rms_bins.csv) and [all subject-paired contrasts](runs/physiology_semantic_tokenizer/observation_factorization/20261120_gain_v1/paired_contrasts.csv); source selection and training coordinates are unchanged. Its report's last page illustrates the intermediate allocation; the separate four-example figure shows the actual exported final models.

The [fixed-rate screen](runs/physiology_semantic_tokenizer/observation_factorization/20261120_development_v3/summary.json) retains [paired observation reconstruction](runs/physiology_semantic_tokenizer/observation_factorization/20261120_development_v3/reconstruction.csv), the [observed-property atlas](runs/physiology_semantic_tokenizer/observation_factorization/20261120_development_v3/atlas.csv), [conditional readouts](runs/physiology_semantic_tokenizer/observation_factorization/20261120_development_v3/attributes.csv) and [frozen event classification contrasts](runs/physiology_semantic_tokenizer/observation_factorization/20261120_development_v3/paired_task_contrasts_v1.json). The [matched adaptive allocation](runs/physiology_semantic_tokenizer/observation_factorization/20261120_allocation_v1/summary.json) and its [full operating table](runs/physiology_semantic_tokenizer/observation_factorization/20261120_allocation_v1/allocation.csv) keep the same train/validation panel and the same observation IDs. All rate comparisons are per native position per two seconds; legacy dual K128 uses a wider time context. Source, test, failure and supervisor records remain local to each generation.

### Frozen observation words and their relationships — 2026-11-20

[Chinese interpretation and limitations](runs/physiology_semantic_tokenizer/observation_factorization/20261120_relations_v2/REPORT.md) · [32-word validation lexicon](runs/physiology_semantic_tokenizer/observation_factorization/20261120_relations_v2/word_lexicon.csv) · [phenotype atlas](runs/physiology_semantic_tokenizer/observation_factorization/20261120_relations_v2/word_evidence.png) · [word-order, delayed Hb and event contrasts](runs/physiology_semantic_tokenizer/observation_factorization/20261120_relations_v2/relations.png). This is a follow-up on fixed ID streams, not another reconstruction fit, task classification win, or source-mechanism identification.

## G1–G4 compact reading package — 2026-11-18

The dated [10-model CSV](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261118_base_g3_gpu1_v1/g1_g4_results_20261118_v1.csv)
and [compact JSON](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261118_base_g3_gpu1_v1/g1_g4_results_20261118_v1.json)
are retained in Git alongside the implementation, four executable contracts and
targeted tests. CSV gives final train/validation/regression scores, selected steps
and explicit comparison references. JSON additionally preserves all three milestone
scores, population denominators, X/S/O and Hb-color errors, per-dataset validation
errors, code health, single-ID readouts, decisions and source paths. They are dated
exports of the owning run records; current state remains in the registry.

All ten seed-17 models completed 10,000 total steps, including 1,000 warmup steps;
the selected checkpoint is also 10,000 for every model. Training uses 60 subjects /
443 native records and validation uses 20 subjects / 144 records from the original
development splits. Input is modality X; S/O are cached model-conditional teacher
targets. No test arrays or new teacher fits enter these experiments. NMSE uses frozen
training scales and equal aggregation over positions, windows, records, subjects,
datasets and X/S/O (plus Hb colors). Lower is better. The table uses the matched
10,000-step validation endpoint; changes are relative to the named reference.

| Group | Model | Validation NMSE | Matched reference / change |
| --- | --- | ---: | --- |
| G1 | EEG waveform-64 continuous | 0.251484 | continuous reference |
| G1 | EEG waveform-64 K128 | 0.397521 | continuous: +58.07% |
| G1 | EEG dense_long K128 | 0.398856 | waveform-64 K128: +0.34% |
| G1 | Hb waveform continuous | 0.154982 | continuous reference |
| G1 | Hb waveform K128 | 0.185140 | continuous: +19.46% |
| G2 | EEG waveform-32 continuous | 0.258645 | waveform-64 continuous: +2.85% |
| G2 | EEG waveform-32 K128 | 0.390993 | waveform-64 K128: −1.64% |
| G3 | EEG waveform-64 K128, gradual | 0.400449 | direct-hard K128: +0.74% |
| G4 | Hb local-shape continuous | 0.169305 | waveform continuous: +9.24% |
| G4 | Hb local-shape K128 | 0.215647 | waveform K128: +16.48% |

**Conclusions at this snapshot.** G1 selects the common 10,000-step budget; the EEG
continuous-to-discrete error gap remains larger than the Hb gap. G2's 1.64% discrete
gain falls below the 10% promotion threshold, so retain latent dimension 64. G3's
mean effective code count rises only 1.01%, below its 10% health threshold, while
reconstruction slightly worsens; retain direct-hard training. G4 improves the
validation S/O single-ID centered shape readout by 27.13%, but fails both the
continuous and hard reconstruction guards; retain the original Hb waveform decoder.
These are single-seed engineering screens. They support the simple baseline choices
for subsequent multi-seed confirmation; G5 was not executed in this package.

**Retained failures and checks.** The original G1 resource pilot hit the process
file-descriptor limit; its successor bounds mmap handles. Dense_long stopped at
7,000-step evaluation because one of 384,000 replay entries exceeded the tolerance
(maximum difference 2.1933e−6). After the user's cancellation of replay comparison,
the versioned continuation restored weights, optimizer and RNG and completed the
fixed budget. Both failures remain linked in the JSON. Actual integer IDs still
drive discrete evaluation. The linked G124 and G3 completion reviews verify retained
panels and decisions; the G4 shape review independently verifies the readout gain.
No failed model is removed from the ten-model denominator.

## G3 gradual quantization evidence — 2026-11-18

The [G3 contract](configs/physiology_semantic_tokenizer/dual_component_base_g3_v1.yaml)
and [prepared run](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261118_base_g3_v1/)
retain the audited dimension/budget selection, exact G1 warmup and initialization
references, executable source, synthetic checks, tests and concrete supervisor command.
The existing `base-train` entry performs device pilots and trains one schedule candidate.
The user-selected [GPU1 execution](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261118_base_g3_gpu1_v1/)
retains the original preparation and uses the same numerical contract. Its plan and
launch record pin both resource measurement and the single candidate to `cuda:1`;
source, logs, controller, runtime and checkpoints share this execution directory.
Its [completion review](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261118_base_g3_gpu1_v1/completion_review_20261118_v1.json)
checks three milestones / nine role panels, recorded NMSE, actual-ID code health,
decoder transition coefficients and the fixed-endpoint decision.

## Dense continuation, G2 and G4 — 2026-11-17

The [versioned contract](configs/physiology_semantic_tokenizer/dual_component_base_g124_v1.yaml)
and [run package](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261117_base_g124_v1/)
retain the user-requested removal of replay comparison, exact dense optimizer/RNG
continuation, the EEG latent-32 pair and the Hb local-shape/context pair. The dense
`resumption.json` identifies the unchanged source checkpoint/failure and read-only
reference to the completed 4,000-step evaluation. Other models use their own matched
new-structure warmups. Per-model evaluations retain IDs, reconstruction and shape
readouts, signed patch-boundary metrics, and fixed examples including G4 level/local/
context components. The same controller owns all five terminal tasks; the terminal
summary reports G2/G4 screens and recomputes G1 budget after dense completion.
The [completion review](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261117_base_g124_v1/completion_review_20261118_v1.json)
independently checks complete checkpoint state, migrated optimizer/RNG, paired inputs,
retained metrics, decoder components and frozen decisions. The
[shape-readout review](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261117_base_g124_v1/shape_readout_review_20261118_v1.json)
reaggregates the final Hb candidate and baseline single-ID errors.

## Base-tokenizer G1 matched baselines — 2026-11-17

The [G1 contract](configs/physiology_semantic_tokenizer/dual_component_base_g1_v1.yaml)
and [run package](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261117_base_g1_v2/)
retain the exact G0 references, five-model matrix, shared warmups, source snapshot,
supervised launch and measured concurrency trials. Per-model directories retain
resumable optimizer/RNG state and 4,000/7,000/10,000-step checkpoints, complete
train-score/validation/regression metrics and IDs, training-fitted local prototypes,
and fixed waveform examples. `controller.json` and `runtime.json` own process
progress; terminal model records and `summary.json` own outcomes and budget selection.
The [first resource-pilot failure](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261117_base_g1_v1/benchmark_failure_1.json)
retains the systemd file-limit issue before formal warmup; the successor keeps the
same numerical contract and bounds mmap handles against the actual process limit.

The [unified EEG G1 run](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261122_unified_base_g1_v1/summary.json)
owns the v3 terminal records. The [v2/v3 waveform and token comparison](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261122_unified_base_g1_v1/v2_comparison_20261122_v2/index.html)
links matched validation reconstruction, single-ID shape performance, code usage
and examples to the retained evaluations from both teacher versions.

## Base-tokenizer G0 population and preparation — 2026-11-17

The [G0 contract](configs/physiology_semantic_tokenizer/dual_component_base_g0_v1.yaml)
owns population, normalization, sampling and checkpoint-selection rules. The
[run package](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261117_base_g0_v2/)
retains its metadata-only `plan.json`, per-parent adaptation records, mmap inputs,
training-only `scales.json`, `sampling_audit.json`, complete `summary.json` and
`verification.json`, plus supervised launch, measured resources and frozen source.
The [initial planning failure](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261117_base_g0_v1/planning_failure.json)
preserves the one-native-sample boundary finding before any measured-array read.
Prepared inputs support subsequent G1 training; this package has no trained models.

## Matched Hb single-ID shape sequence — 2026-11-13

The [retained summary](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261113_hb_id_shape_v1/summary.json)
records the E0/R2/continuous reference analysis and the matched E1/E3/E4 seed-17
contrasts under the
[versioned contract](configs/physiology_semantic_tokenizer/dual_component_hb_id_shape_v1.yaml).
The package retains final checkpoints, training-only readout fits, all code groups,
per-color reconstruction metrics, same-patch context comparisons, source snapshots,
and the [independent numerical audit](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261113_hb_id_shape_v1/verification.json).
The fixed Hb example atlases for
[E1](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261113_hb_id_shape_v1/analysis/E1_seed_17/fixed_cases/fixed_cases.html),
[E3](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261113_hb_id_shape_v1/analysis/E3_seed_17/fixed_cases/fixed_cases.html), and
[E4](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261113_hb_id_shape_v1/analysis/E4_seed_17/fixed_cases/fixed_cases.html)
preserve the parent example identities and compare full reconstructions with
their centered shapes and slopes. Conditional E2 and repeat decisions are retained
alongside the complete negative promotion results.

On this four-subject development panel, E3 reduced the two-color Hb-S shape
and slope errors by 3.82% and 3.63%, below the frozen 10% criterion. E4 reduced
single-ID heldout real-shape prediction error by 27.58%, while HbR S and total
signal NMSE increased by 17.90% and 21.00%; it did not qualify for promotion.
E1 improved HbO shape/slope errors by 9.16%/8.17%, but increased HbO O-component
NMSE by 10.47%, so E2 was not triggered. Neither joint candidate triggered seed
repeats or unused-training-subject validation. The retained reference is E0.

The Git reading package includes the summary, contract and launch identities,
software/synthetic and independent numerical checks, final training summaries,
code-health records, real-group figures and selected fixed-example panels.
Full checkpoints, arrays, source snapshots and complete HTML atlases remain in
the local run directory at their original paths.

## Frozen contextual-token masked pretraining — 2026-11-13

The [2026-11-16 visual analysis](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261113_masked_state_v3/analysis_20261116_v3/index.html)
and [bitmap PDF](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261113_masked_state_v3/analysis_20261116_v3/RESULTS.pdf)
explain masked completion, paired interaction contrasts, observed-feature readouts,
dataset differences and context perturbations. Its
[audit](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261113_masked_state_v3/analysis_20261116_v3/verification.json)
independently recomputes retained per-window to per-subject aggregates and contrast
point estimates. The original training and numerical results remain unchanged.
Reproduction uses `scripts/analyze_masked_state_results.py --run <completed-run>
--output <fresh-export>`; figures are PNG images inside the selectable-text PDF.

The [execution contract](configs/physiology_semantic_tokenizer/dual_component_masked_state_v1.yaml)
and [design](../docs/EXPERIMENT_PLAN.md#tk-mask-state-v1固定上下文化词表的离线掩码预训练2026-11-13)
own the fixed-token temporal/spatial/multimodal comparison. The retained execution
package is [20261113_masked_state_v3](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261113_masked_state_v3/):
[launch](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261113_masked_state_v3/launch.json),
[frozen source](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261113_masked_state_v3/source_manifest.json),
[tokenizer and training-scale references](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261113_masked_state_v3/tokenizer_reference.json),
[input reuse](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261113_masked_state_v3/input_reuse.json),
and [software/GPU verification](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261113_masked_state_v3/software_validation.json).
The controller writes per-job masked scores, raw-observation feature probes,
context perturbations, subject-level tables and its final summary into this run.
The first metadata-serialization preparation failure and the interrupted
pretraining-free export generation remain at their original v1/v2 paths.
Current execution is read from the research-state registry and owning service.

## Bounded tokenizer dynamics iteration — 2026-11-13

The [retained summary](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261113_state_dynamics_v1/summary.json)
and [HTML atlas](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261113_state_dynamics_v1/index.html)
retain the three single-change rounds following the completed reconstruction matrix.
The fixed four-subject development panel, original 27 examples, target/mask/scale
contracts and K128 rate are preserved. All six candidates remain in the record;
none satisfied joint reconstruction, dynamics and health promotion. The original
Hb waveform K128 reference is retained; EEG slow-encoder training is a health-only
diagnostic result, not a promoted reconstruction model.

The compact reading package includes [all-model metrics](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261113_state_dynamics_v1/metrics.csv),
[per-dataset/color results](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261113_state_dynamics_v1/per_dataset_color_metrics.csv),
[complete health rules](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261113_state_dynamics_v1/code_health.csv),
[figure identities](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261113_state_dynamics_v1/figure_index.json),
[independent array audit](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261113_state_dynamics_v1/verification.json)
and [actual reproduction commands](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261113_state_dynamics_v1/reproduce.json).
The summary links each frozen evaluation, experiment card and actual visual review.
Source snapshots, checkpoints, full arrays and every PNG remain local. Initial
exports and the failed GPU re-evaluation are preserved alongside the completed
CPU replay; the original reconstruction run and its integer-replay failure audit
remain unchanged.

The [R2 HbO/HbR pattern detail atlas](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261113_state_dynamics_v1/round_2/token_patterns_hbo_hbr_20261113_v2/index.html)
separates chromophores and retains conditional means, complete real-patch overlays,
raw levels, slope distributions and the exact training-only code selection.
Its parent comparison uses identical samples grouped by R2 assignments.

## State-tokenizer reconstruction refinement — 2026-11-13

The [historical review and fixed design](../docs/EXPERIMENT_PLAN.md#tk-state-reconstruction-v1)
and [execution contract](configs/physiology_semantic_tokenizer/dual_component_state_refinement_v1.yaml)
compare extended dense training with sampled-waveform encoding/decoding and
paired continuous/K128/K512 controls. All inputs, targets, masks and scales
come from the retained training-only pilot; its already-viewed time holdout
is a development comparison. The
[training summary](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261113_state_reconstruction_v1/summary.json)
retains every fixed-budget outcome, including the initial waveform EEG replay
failures. Their [floating-point audit](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261113_state_reconstruction_v1/integer_replay_failure_audit.json)
identifies STE cancellation before integer decoding; the corrected evaluation
uses direct dictionary lookup without changing training or checkpoints.

The [frozen comparison](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261113_state_reconstruction_v1/evaluation_export_v3/comparison.json)
owns the final per-model reconstruction and health decisions. Its
[HTML figures](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261113_state_reconstruction_v1/evaluation_export_v3/index.html)
and [bitmap PDF atlas](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261113_state_reconstruction_v1/evaluation_export_v3/SO_RECONSTRUCTION_ATLAS.pdf)
show all-model error ratios and the unchanged previous example identities,
with old hard, new hard and matched continuous curves. Hb satisfies the declared
reconstruction/health screen; EEG retains the failed screen alongside its
reconstruction gain. The
[delivery verification](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261113_state_reconstruction_v1/evaluation_export_v3/delivery_verification.json)
recomputes macro errors, parent/dataset-balanced usage and example metrics,
and checks bitmap embedding, selectable captions and rendered pages.
Earlier training and figure exports remain at their original paths.

## State-tokenizer 200 Hz engineering pilot — 2026-11-12

The [bounded contract](configs/physiology_semantic_tokenizer/dual_component_state_v1.yaml)
and [training/acceptance design](../docs/EXPERIMENT_PLAN.md#tk-state-v1) distinguish
this training-only pilot from subsequent independent-subject A–F acceptance.
The [run summary](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261112_state_pilot_v1/summary.json)
owns all continuous/SO-quantized/raw-quantized outcomes. Its
[comparison table](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261112_state_pilot_v1/pilot_comparison.csv),
[input checks](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261112_state_pilot_v1/input_verification.json)
and [metric verification](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261112_state_pilot_v1/verification.json)
retain the 200 Hz X/S/O closure, original mask denominators, paired within-subject
input holdout, rate/quantization costs and Visual position-level error concentration.
Source snapshots, supervised launch, throughput trials, individual checkpoints
and per-position scores remain in the same run. No position is removed after
viewing its error, and the native teacher cache remains unchanged.

The [frozen-token figure index](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261112_state_pilot_v1/token_patterns_20261112_v3/index.html)
and [bitmap PDF atlas](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261112_state_pilot_v1/token_patterns_20261112_v3/TOKEN_PATTERN_ATLAS.pdf)
provide per-code target/observed patterns, full occupancy, training-fitted PCA
and two-seed t-SNE for both quantized controls. The
[analysis contract](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261112_state_pilot_v1/token_patterns_20261112_v3/analysis_config.json)
distinguishes all-crop usage from nonoverlapping, fully scored pattern patches;
holdout remains within the same training subjects. Numerical coordinates and
per-book summaries accompany the PNGs. The
[delivery check](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261112_state_pilot_v1/token_patterns_20261112_v3/delivery_verification.json)
reproduces the retained health statistics and checks bitmap embedding and
searchable PDF captions. Earlier failed exports remain at their original paths.

The [S/O reconstruction curve index](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261112_state_pilot_v1/reconstruction_curves_20261113_v1/index.html)
and [reconstruction PDF atlas](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261112_state_pilot_v1/reconstruction_curves_20261113_v1/SO_RECONSTRUCTION_ATLAS.pdf)
compare conditional S/O targets with integer-sequence outputs, their sum with
observed X, and the paired continuous student. The
[selection record](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261112_state_pilot_v1/reconstruction_curves_20261113_v1/selection.json)
retains within-dataset error quantiles and named short-parent/high-error
supplements from the same within-subject holdout. Each example keeps full curves,
masks, latents, IDs and frozen-scale metrics. The
[delivery verification](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261112_state_pilot_v1/reconstruction_curves_20261113_v1/delivery_verification.json)
checks per-channel agreement with retained evaluations, exact branch additivity,
unchanged model states, bitmap embedding and readable rendered pages.

## EEG spatial/temporal voltage separation — 2026-11-05

The [versioned contract](configs/physiology_semantic_tokenizer/dual_component_voltage_separation_v1.yaml)
tests state-guided spatial projection, neighbor prediction and independent hard
waveform decoding on the preceding verified public panel. The retained
[summary](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261105_voltage_separation_v1/summary.json)
and [subject-level interventions](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261105_voltage_separation_v1/intervention_subjects.csv)
own the numerical results; the [matched contrasts](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261105_voltage_separation_v1/paired_physical.csv)
separate physical guidance from capacity changes. Preserve the source snapshots,
training coordinates, selected projections, dictionaries, hard IDs, synthetic
controls and [complete fitting outcomes](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261105_voltage_separation_v1/physical_fits.json).

The [illustrated report and full validation atlas](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261105_voltage_separation_v1/export_v4/index.html)
distinguish major artifacts, fine texture, neural-like losses and coding errors.
[Array/decoder verification](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261105_voltage_separation_v1/verification.json)
and [PDF verification](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261105_voltage_separation_v1/export_v4/pdf_verification.json)
cover numerical replay, bitmap embedding and searchable body text. Export v4
corrects the Hb figure's redundant conversion using the
[owning cache-unit check](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261105_voltage_separation_v1/report_unit_check.json);
the underlying fits, voltage targets and metrics are unchanged. Earlier exports
and the initial formula-rendering failure remain retained for provenance, not
as the final delivery. Natural O is not assumed to be pure noise.

The subsequent [single-window conditional power-reference diagnostic](configs/physiology_semantic_tokenizer/dual_component_voltage_power_cap_v1.yaml)
retains its [paired results and complete outcomes](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261105_voltage_separation_v1/ocular_single_channel_check_v1/power_cap_check_v2/summary.json),
[independent replay and final-bound checks](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261105_voltage_separation_v1/ocular_single_channel_check_v1/power_cap_check_v2/verification.json)
and [illustrated PDF](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261105_voltage_separation_v1/ocular_single_channel_check_v1/power_cap_check_v2/report_v3/TECHNICAL_REPORT.pdf).
Its eye-perturbation response, neural-like positive controls, fixed-statistics
comparison and post-synthesis violations are separate evidence. Preserve the
[initial clock-adapter failure](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261105_voltage_separation_v1/ocular_single_channel_check_v1/power_cap_check_v1/physical_fits.json)
and the [explicit unchanged-input/result reuse](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261105_voltage_separation_v1/ocular_single_channel_check_v1/power_cap_check_v2/input_reuse.json).
This diagnostic neither replaces the parent labels nor trains a tokenizer.

The subsequent Hb-weighted paired comparison retains its
[cross-setting numerical comparison](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261105_voltage_separation_v1/ocular_single_channel_check_v1/power_cap_hb_weighted_v4/weight_comparison.json),
[full outcome summary](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261105_voltage_separation_v1/ocular_single_channel_check_v1/power_cap_hb_weighted_v4/summary.json),
[independent numerical replay](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261105_voltage_separation_v1/ocular_single_channel_check_v1/power_cap_hb_weighted_v4/verification.json)
and [illustrated report](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261105_voltage_separation_v1/ocular_single_channel_check_v1/power_cap_hb_weighted_v4/report_v2/TECHNICAL_REPORT.pdf).
Preserve the [first high-weight failures](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261105_voltage_separation_v1/ocular_single_channel_check_v1/power_cap_hb_weighted_v1/summary.json),
[interrupted same-objective extension](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261105_voltage_separation_v1/ocular_single_channel_check_v1/power_cap_hb_weighted_v2/interruption.json),
and [accepted second-setting fits plus original projection failures](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261105_voltage_separation_v1/ocular_single_channel_check_v1/power_cap_hb_weighted_v3/summary.json).
The [reuse record](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261105_voltage_separation_v1/ocular_single_channel_check_v1/power_cap_hb_weighted_v4/input_reuse.json)
and source snapshots distinguish the equivalent stable SVD implementation from
a change to the scientific target. Neural-like retention and post-synthesis
power violations remain part of the comparison. Earlier report exports are
retained; the revised export keeps the comparison table together and states the
neural-change error and baseline AC normalization explicitly.

The [five-example extension](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261106_hb_weighted_examples_v1/summary.json)
retains the original pair and four additional preselected validation subjects.
Its [numerical replay](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261106_hb_weighted_examples_v1/verification.json)
checks identical injections, frozen references, unchanged regional inputs,
weighted objectives, paired metrics and S/O closure. The
[illustrated gallery report](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261106_hb_weighted_examples_v1/export_v3/report/TECHNICAL_REPORT.pdf)
use common voltage axes and show only paired ΔO and the known addition in the
fourth row. Each case retains full-window and display-window model errors;
figure selection does not redefine the fixed panel. Preserve numerical source
snapshots, individual fitting records and the initial PDF font failure/export
history. The [original-case overlay revision](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261105_voltage_separation_v1/ocular_single_channel_check_v1/power_cap_hb_weighted_v4/ocular_overlay_v2/VP002_O_overlay.png)
is a display-only revision of the same original arrays.

The [two posterior examples](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261106_hb_weighted_posterior_v1/summary.json)
retain direct O1/O2 additions in the same VP002/VP005 windows, with the new
geometry-selected occipital coordinate and train-only 17-electrode reference.
The [verification](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261106_hb_weighted_posterior_v1/verification.json)
checks that the perturbed posterior EEG enters the joint fit, that reused
regional inputs are exact, and that metrics/weighted objectives replay. The
[illustrated posterior report](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261106_hb_weighted_posterior_v1/export_v3/report/TECHNICAL_REPORT.pdf)
keeps numerical convergence separate from the high model error of one example,
and separates local electrode response from full-panel response. Preserve the
registered geometry, eight preparation records, training calibration, four new
fits, four unchanged fit references, all target diagnostics and export history.
These two plots reuse subjects/windows from the five-example panel; they do not
add independent participants or establish an isolated anatomical effect.
The [normalization distribution audit](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261106_hb_weighted_examples_v1/normalization_audit_v1/summary.json)
and [per-window distribution table](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261106_hb_weighted_examples_v1/normalization_audit_v1/distribution_statistics.csv)
separate coordinate gains, frozen training-SD denominators and objective weights,
including within-window variance versus training-window mean shifts. This is a
retained-observation analysis with no new SSM fits; arithmetic rescaling factors
are not refitted-model outcomes.
The [detailed EEG voltage-supervision method report](../docs/reports/interpretability_analysis/20261106_eeg_voltage_supervision_method_v2/report_v3/TECHNICAL_REPORT.pdf)
and its [editable HTML companion](../docs/reports/interpretability_analysis/20261106_eeg_voltage_supervision_method_v2/report_v3/TECHNICAL_REPORT.html)
explain the retained PCA/SSM/log-power completion/local projection/overlap-add
chain using actual intermediate waveforms. The accompanying
[deterministic replay checks](../docs/reports/interpretability_analysis/20261106_eeg_voltage_supervision_method_v2/replay_verification.json)
compare against retained targets; this communication export adds no model fits,
participant evidence, or scientific qualification.

## EEG voltage S/O target feasibility — 2026-11-05

The [fixed public development contract](configs/physiology_semantic_tokenizer/dual_component_voltage_teacher_v1.yaml)
compares the retained actual voltage labels with EOG-supported covariance
estimation, its new-coordinate Tak power prior, and matched no-prior/shifted-prior
controls. The completed [numerical summary](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261105_voltage_teacher_v2/summary.json)
owns results; [independent array verification](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261105_voltage_teacher_v2/verification.json)
checks original-label replay and saved intervention scores. Retain the
[subject table](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261105_voltage_teacher_v2/intervention_subjects.csv),
[paired physical contrasts](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261105_voltage_teacher_v2/physics_paired_comparisons.csv),
[physical fit outcomes](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261105_voltage_teacher_v2/physical_fits.json)
and [confidence calibration](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261105_voltage_teacher_v2/physical_variance.json).

The [detailed illustrated report](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261105_voltage_teacher_v2/export_v3/index.html)
links its bitmap PDF, full-electrode atlas and per-page array evidence. It
distinguishes slow physical proxy/Hb reconstruction, native-voltage labels,
paired-label identities and estimator responses. This is a target-generation
pilot, not tokenizer training or clean-neural-voltage qualification.
Preserve the initial [metadata serialization failure](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261105_voltage_teacher_v1/interruption.json)
and completed inputs; the [explicit reuse record](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261105_voltage_teacher_v2/input_reuse.json)
identifies the unchanged numerical sources. The first report export remains
retained; the revised export embeds a complete text font, adds native EOG
evidence and the power-fusion explanation, and displays the neural intervention
at an injected central electrode. The experiment and all-channel scores are
unchanged. [PDF verification](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261105_voltage_teacher_v2/export_v3/pdf_verification.json)
checks bitmap objects, searchable text, source text identity and the corrected
illustrative electrode.

## All-subject drive versus Hb disagreement — 2026-11-05

The [paired comparison](runs/physiology_semantic_tokenizer/tak_mismatch/20261104_visual_corrected_v2/fixed_physiology_v2/four_dataset_disagreements_v2/summary.json)
references the retained [strict-coverage analysis](runs/physiology_semantic_tokenizer/tak_mismatch/20261104_visual_corrected_v2/fixed_physiology_v2/four_dataset_disagreements_v1/summary.json)
and adds the original-report coverage sensitivity on the same record pairs.
Preserve both resolved contracts, source snapshots, common-window masks,
record/subject maps, paired effects and complete multiple-testing families,
persistent-hotspot denominators, independent-prediction baselines and validation.
The comparison reads only retained public scalars and registered positions;
it adds no fit or raw/protected signal access. Coverage failures remain evidence.

The [Chinese comparison report](../docs/reports/interpretability_analysis/20261105_drive_vs_hb_disagreement_v3/report/TECHNICAL_REPORT.pdf)
and [bitmap figure atlas](../docs/reports/interpretability_analysis/20261105_drive_vs_hb_disagreement_v3/report/FIGURE_ATLAS.pdf)
separate matched statistical repeatability from unresolved physiological attribution.
These exports summarize the owning numerical tables rather than define new state.

## Fixed four-dataset physiological patterns — 2026-11-04

The [fixed-only synthesis](runs/physiology_semantic_tokenizer/tak_mismatch/20261104_visual_corrected_v2/fixed_physiology_v2/four_dataset_patterns_fixed_v2/summary.json)
joins the retained first three datasets with the corrected Visual owner. Its
[verification](runs/physiology_semantic_tokenizer/tak_mismatch/20261104_visual_corrected_v2/fixed_physiology_v2/four_dataset_patterns_fixed_v2/verification.json)
checks full denominators, per-location persistence and independent hotspot
intersection replay. Preserve the scalar tables, regional exploratory test
family, all-subject record-map comparisons, per-record high-quartile flags,
source snapshots and explicit missing support. No shared-parameter fits are
required or resumed by this analysis.

The [Chinese report](../docs/reports/interpretability_analysis/20261104_fixed_four_dataset_patterns_v6/report/TECHNICAL_REPORT.pdf),
[bitmap figure atlas](../docs/reports/interpretability_analysis/20261104_fixed_four_dataset_patterns_v6/report/FIGURE_ATLAS.pdf)
and [report provenance](../docs/reports/interpretability_analysis/20261104_fixed_four_dataset_patterns_v6/source_manifest.json)
separate persistent individual hotspots, population regional trends, model
residual geometry, prediction controls and unresolved physiological attribution.
The [display-only redraw verification](../docs/reports/interpretability_analysis/20261104_fixed_four_dataset_patterns_v6/redraw_verification.json)
retains the spherical angular projection, REFED planar exception, unchanged
statistics and MNE head-extrapolation boundary. Earlier export failures and
superseded renderings remain retained; they do not replace the owning tables.

The [complete Hb observation atlas](../docs/reports/interpretability_analysis/20261106_hb_reconstruction_mismatch_atlas_v1/index.html)
consolidates all seven retained images, plotting tables, selection records and
renderer snapshot from the former research-status atlas directory. The
[figure guide](../docs/reports/interpretability_analysis/20261106_hb_reconstruction_mismatch_atlas_v1/FIGURE_GUIDE.md)
distinguishes population maps, individual amplitudes, hotspot frequencies and
the original, revised and random-window displays. This is a versioned relocation
and navigation update; images and numerical tables are unchanged. Internal
references resolve within the new export, and the owning run evidence remains
at its existing location.

## Subject-calibrated τ/β reconstruction cache — 2026-11-04

The [paired native vs unified EEG refit review](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261121_unified_eeg_so_pilot_v1/review.html)
links subject-level reconstruction, injected changes, natural EOG associations
and the retained voltage-target failure. [Verification](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261121_unified_eeg_so_pilot_v1/verification.json)
checks the proxy/Hb scores and matched differences.

The [long-window S/O supervision plan](../data/cache/physiology_so_supervision_v2/plan.json)
and [v2 contract](configs/physiology_semantic_tokenizer/long_so_supervision_v2.yaml)
define full-electrode EEG voltage and all retained Hb-position targets from SSM
v4. Its [pilot](../data/cache/physiology_so_supervision_v2/pilot_summary.json),
[waveform diagnostics](../data/cache/physiology_so_supervision_v2/pilot_waveform_diagnostics.json)
and [execution](../data/cache/physiology_so_supervision_v2/execution.json) preserve
numerical qualification separately from signal attenuation and post-synthesis
power diagnostics. Completion is owned by the final [cache manifest](../data/cache/physiology_so_supervision_v2/cache_manifest.json),
[summary](../data/cache/physiology_so_supervision_v2/summary.json) and
[verification](../data/cache/physiology_so_supervision_v2/verification.json). The dated
[completion review](../data/cache/physiology_so_supervision_v2/completion_review_20261111_v1.json)
records per-dataset coverage, the four feature-replay floor discrepancies, three
SVD failures, independent Hb replay for all failed EEG windows, and final-cap diagnostics.
The [failed all-proxy pilot](../data/cache/physiology_so_supervision_v1/pilot_summary.json)
and [completion-condition comparison](../data/cache/physiology_so_supervision_v1/joint_reference_diagnostic.json)
remain retained; v2's reference link still depends on v1's completed training
statistics, so that reference tree is not disposable failed-run output.

The [S/O synthesis audit](runs/physiology_semantic_tokenizer/so_supervision_synthesis/20261111_v1/summary.json)
owns the complete-population conditional-reference comparisons and staged
synthesis controls. Its [subject-level position comparison](runs/physiology_semantic_tokenizer/so_supervision_synthesis/20261111_v1/position_summary.json)
uses diagnostic single-position voltage reconstructions with separate subject
denominators. [Population plots](runs/physiology_semantic_tokenizer/so_supervision_synthesis/20261111_v1/population.png),
[mechanism/position plots](runs/physiology_semantic_tokenizer/so_supervision_synthesis/20261111_v1/mechanism_and_positions.png)
and [same-electrode waveforms](runs/physiology_semantic_tokenizer/so_supervision_synthesis/20261111_v1/same_electrode_waveforms.png)
show the distinction between cross-position reference differences, local
projection, carrier overlap-add and post-synthesis reanalysis. The
[matched temporal control](runs/physiology_semantic_tokenizer/so_supervision_synthesis/20261111_v1/temporal_summary.json)
preserves mean log power while removing reference time variation. Original
supervision arrays and failure masks remain unchanged.
The [spectral and overlap extension](runs/physiology_semantic_tokenizer/so_supervision_synthesis/20261111_v1/spectral_overlap_v1/summary.json)
owns the matched-block Jensen/boxcar diagnostics and native-voltage spectral
comparisons. Its [overlap mechanism](runs/physiology_semantic_tokenizer/so_supervision_synthesis/20261111_v1/spectral_overlap_v1/overlap_mechanism.png),
[PSD curves](runs/physiology_semantic_tokenizer/so_supervision_synthesis/20261111_v1/spectral_overlap_v1/spectra.png),
[band retention](runs/physiology_semantic_tokenizer/so_supervision_synthesis/20261111_v1/spectral_overlap_v1/band_retention.png)
and [spectral shape](runs/physiology_semantic_tokenizer/so_supervision_synthesis/20261111_v1/spectral_overlap_v1/band_shapes.png)
keep inferred-reference violations separate from physical band power and
cross-spectral S/O closure.

The [tokenizer cache integrity and physiology audit](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261110_visual_usable_cache_v4/tokenizer_audit_20261110_v2/report_final.html)
combines the completed measurement/input/SSM generations. Its
[census and statistics](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261110_visual_usable_cache_v4/tokenizer_audit_20261110_v2/summary.json),
[sample-to-Hb replay](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261110_visual_usable_cache_v4/tokenizer_audit_20261110_v2/join_check.json)
and [robust review](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261110_visual_usable_cache_v4/tokenizer_audit_20261110_v2/review_summary.json)
own its denominators and findings. The earlier audit-v1 export and stopped
relative-offset join attempt remain retained diagnostic evidence.

The [Visual usable-channel v4 plan](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261110_visual_usable_cache_v4/plan.json)
and [contract](configs/physiology_semantic_tokenizer/shared_driver_tak_subject_cache_v4.yaml)
own the migration to measurement-v6 usable positions and downstream-v2 Hb scales.
Its [execution](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261110_visual_usable_cache_v4/execution.json)
records supervised Visual refits; other datasets retain exact v3 task provenance.
Completion requires the run's final summary and verification.

The [v3 individual-PCA 1:4:4 cache plan](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261109_subject_pca_hb4_cache_v3/plan.json)
retains the original identities and joins in a separate generation. Its
[execution record](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261109_subject_pca_hb4_cache_v3/execution.json),
[pilot](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261109_subject_pca_hb4_cache_v3/pilot/summary.json)
and [configuration](configs/physiology_semantic_tokenizer/shared_driver_tak_subject_cache_v3.yaml)
identify preparation, guarded warm starts and backend validation. Completion and
availability are determined by the run's final summary/verification, not this index.

The [v3 final summary](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261109_subject_pca_hb4_cache_v3/summary.json)
and [independent verification](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261109_subject_pca_hb4_cache_v3/verification.json)
own the terminal population and validity counts. The retained
[v1/v3 paired statistical audit](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261109_subject_pca_hb4_cache_v3/statistical_comparison_20261110_v1/summary.json)
and [illustrated comparison](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261109_subject_pca_hb4_cache_v3/statistical_comparison_20261110_v1/report_v1/report.html)
link the full metadata census, subject-level paired errors/correlations, and a
fixed spectral panel. Sampling, failed pairs and near-constant Hb denominators
are retained in that audit; it performs no refits.

The [fNIRS cancellation census](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261109_subject_pca_hb4_cache_v3/fnirs_cancellation_20261110_v1/summary.json)
and [dataset/channel comparison report](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261109_subject_pca_hb4_cache_v3/fnirs_cancellation_20261110_v1/report.html)
retain the complete v3 amplitude/morphology denominator, subject-level severity,
input-amplitude strata, the native Visual channel-reference grouping, and the
original figure panel as a separate population. Frequency comparisons reuse
the outcome-independent retained spectral panel; no model fits are added.
The [four-record HbO/HbR comparison](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261109_subject_pca_hb4_cache_v3/fnirs_cancellation_20261110_v1/examples_20261110_v2/report.html)
reuses frozen subject normalization and retains native unit/header checks,
exact selected identities and input/S/O arrays. Its source-header observation
about Visual's `Exception Ch` is local to the selected record.
The subsequent [publisher/device source review](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261109_subject_pca_hb4_cache_v3/fnirs_cancellation_20261110_v1/source_review_20261110_v1/report.html)
retains the admitted-record Visual header census, REFED quality metadata,
bounded calibration-moment replay and online author-code snapshots. It resolves
the Hitachi exclusion semantics and identifies their omission from existing
calibration; REFED flag polarity remains unresolved. Historical exports stay
unchanged.

The [REFED flag-group audit](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261109_subject_pca_hb4_cache_v3/fnirs_cancellation_20261110_v1/refed_flags_20261110_v1/summary.json)
and [frequency/statistical/waveform report](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261109_subject_pca_hb4_cache_v3/fnirs_cancellation_20261110_v1/refed_flags_20261110_v1/report_v2/report.html)
retain the subject-by-channel marker matrix, full-cache group denominators,
subject-paired intervals, duration/channel-composition sensitivity and matched
time-window examples. It preserves the frozen normalization and source bit
values; it does not infer validity polarity or refit the model.

The [REFED parameter/state/amplitude audit](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261109_subject_pca_hb4_cache_v3/fnirs_cancellation_20261110_v1/refed_state_amplitude_20261110_v1/summary.json)
retains [corrected significance, empirical amplitude ranges and raw/filter waveforms](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261109_subject_pca_hb4_cache_v3/fnirs_cancellation_20261110_v1/refed_state_amplitude_20261110_v1/report_v2/report.html).
Parameter/state tests use paired subjects and one declared Holm family; all
planned finite inputs contribute amplitude statistics, including numerical fit
failures. The three native examples reuse frozen subject scales and independently
replay the retained low-band cache; the existing SSM outcomes remain unchanged.

The [cross-dataset amplitude audit](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261109_subject_pca_hb4_cache_v3/fnirs_cancellation_20261110_v1/cross_dataset_amplitude_20261110_v1/summary.json)
and [amplitude/beta/cancellation report](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261109_subject_pca_hb4_cache_v3/fnirs_cancellation_20261110_v1/cross_dataset_amplitude_20261110_v1/report_v2/report.html)
compare frozen model-coordinate amplitudes and within-window channel spreads
across all four datasets, using completed usable-channel Visual preparation.
Missing inputs and numerical failures remain explicit. REFED parameter and
waveform diagnostics reuse completed v3 fits; posthoc gain is not a beta refit,
and no partial v4 solver outcomes enter this comparison.

The [REFED author loading/training comparison](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261109_subject_pca_hb4_cache_v3/fnirs_cancellation_20261110_v1/author_loader_review_20261110_v1/report.html)
pins the upstream commit and call graph, retains source snapshots, and verifies
channel/amplitude/baseline behavior with synthetic MATs. It establishes that
retaining all channels matches the author example, while our SSM normalization
and observation choices are distinct from the author's HbT training path.

The [Visual usable-channel normalization comparison](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261109_subject_pca_hb4_cache_v3/fnirs_cancellation_20261110_v1/visual_valid_normalization_20261110_v1/summary.json)
retains [MNE layouts and measured waveform comparisons](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261109_subject_pca_hb4_cache_v3/fnirs_cancellation_20261110_v1/visual_valid_normalization_20261110_v1/report_v2/report.html),
per-record EEG/Hb availability and per-subject old/usable-only common Hb scales.
It isolates Hb normalization with frozen EEG coordinates and no SSM refits.

The [individual-PCA 1:4:4 warm-start comparison](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261109_warmstart_pca_weight_v1/summary.json)
retains [paired precision/timing](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261109_warmstart_pca_weight_v1/report_v2/paired_metrics.csv),
[independent objective verification](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261109_warmstart_pca_weight_v1/verification.json),
[waveform report](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261109_warmstart_pca_weight_v1/report_v2/report.html)
and [four-subject waveform overview](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261109_warmstart_pca_weight_v1/report_v2/subjects_overview.png).
Native preparation, individual coordinate fitting and solver time are separated;
repeated pairs are timing replicates rather than independent subjects. The
versioned report corrects NRMSE column labels without changing the retained
numerical summary; the first export remains available in the same run.

The [1:4:4 S/O physiological feature audit](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261109_so_physiology_features_v1/summary.json)
retains [paired subject statistics](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261109_so_physiology_features_v1/subject_features.csv),
[training-only feature scales](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261109_so_physiology_features_v1/feature_scalers.json),
[embedding diagnostics](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261109_so_physiology_features_v1/embedding_diagnostics.csv)
and the [spectra, feature and t-SNE/PCA report](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261109_so_physiology_features_v1/report_v3/report.html).
Native replay, cross-spectral identities and subject/dataset aggregation remain
traceable to the exact retained windows in its plan.

The [ocular modality-weight comparison](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261109_ocular_modality_weight_v1/summary.json)
retains the [prespecified candidate decision](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261109_ocular_modality_weight_v1/selection.json),
[matched ROI effects](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261109_ocular_modality_weight_v1/paired_weight_effects.csv),
[objective/input verification](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261109_ocular_modality_weight_v1/verification.json)
and [six-subject four-configuration waveform report](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261109_ocular_modality_weight_v1/report/report.html).
The [paired τ/β parameter review](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261109_ocular_modality_weight_v1/parameter_review_v1/report.html)
compares changes on common qualified ROI support and retains a full 1:4:4
subject/ROI view, including direction and magnitude rather than only group means.
Direct SSM sensitivity, baseline observation fidelity and voltage target construction
are evaluated separately; failures remain in the decision denominator.

The [cached-window ocular confirmation](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261107_cache_ocular_confirmation_v1/summary.json)
retains [all actual refit statuses](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261107_cache_ocular_confirmation_v1/fit_status.csv),
[native-rate target metrics](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261107_cache_ocular_confirmation_v1/target_metrics.csv),
[cache/input replay checks](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261107_cache_ocular_confirmation_v1/verification.json)
and the [reviewed before/after waveform atlas](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261107_cache_ocular_confirmation_v1/report_v3/report.html).
The versioned atlas explicitly shows EEG, HbO and HbR residual branches before
and after injection. “Same input” labels only the unchanged measured Hb curves;
both their S and O decompositions can change after joint refitting.
Its frozen metadata selection, intervention strengths, unchanged model settings,
engineering check lines and failure denominators are owned by the resolved contract.

The [paired fixed/variable τ/β S/O comparison](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261107_tau_beta_so_v1_paired/summary.json)
retains [subject-level ocular pairs](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261107_tau_beta_so_v1_paired/ocular_paired.csv),
[frozen-prediction mechanism controls](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261107_tau_beta_so_v1_paired/mechanism_metrics.csv)
and the [theory and waveform report](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261107_tau_beta_so_v1_paired/report.html).
It reuses both numerical fit arms from the weight study and isolates parameter
freedom under identical inputs, scales, training references and voltage targets.

The [four-dataset weight/SO matrix](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261107_weight_so_v1/summary.json)
retains [all fit statuses](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261107_weight_so_v1/fit_status.csv),
[all target metrics](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261107_weight_so_v1/target_metrics.csv),
[Hb morphology](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261107_weight_so_v1/Hb_morphology_summary.csv),
[known-change projection diagnostics](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261107_weight_so_v1/neural_change_projection.csv)
and the [reviewed waveform report](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261107_weight_so_v1/report_v2.html).
The [review](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261107_weight_so_v1/review.json)
separates the prespecified relative screen from the recommendation about changing
production weights. Native rates/units and frozen normalization remain explicit;
the source reconstruction cache is unchanged.

The [four-dataset amplitude-frequency audit](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261106_amplitude_frequency_v1/summary.json)
retains [threshold and subject rates](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261106_amplitude_frequency_v1/rates.csv),
[threshold sensitivity](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261106_amplitude_frequency_v1/threshold_sensitivity.csv),
[array verification](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261106_amplitude_frequency_v1/verification.json),
[paired/failed cases](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261106_amplitude_frequency_v1/paired_and_failed_audit.json)
and a [reviewed report](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261106_amplitude_frequency_v1/report_v2.html).
It is a frozen-cutoff train/validation cache audit, with no new fits. Historical
high-Hb-weight examples have a separate illustrative denominator.

The [three-subject equal-weight normalization comparison](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261106_normalization_comparison_v1/summary.json)
retains the [input-only selection](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261106_normalization_comparison_v1/selection.json),
[independent numerical verification](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261106_normalization_comparison_v1/verification.json),
[per-window metrics](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261106_normalization_comparison_v1/window_metrics.csv)
and [reviewed HTML/bitmap waveform report](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261106_normalization_comparison_v1/report_v2.html).
It compares individual PCA and target-site scaling using the retained cache;
the explicit component weights and original objective denominators are fixed.
The original export and failed configuration preflight are retained in the same run.

The [cache contract](configs/physiology_semantic_tokenizer/shared_driver_tak_subject_cache_v1.yaml)
and [frozen population/window/sample plan](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261104_subject_calibrated_cache_v1/plan.json)
define this public generation. Retain its
[source snapshot identity](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261104_subject_calibrated_cache_v1/source_manifest.json),
[software checks](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261104_subject_calibrated_cache_v1/validation.json),
[long/short synthetic checks](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261104_subject_calibrated_cache_v1/synthetic_summary.json),
[resource inspection](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261104_subject_calibrated_cache_v1/resources.json)
and [supervised pilot launch](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261104_subject_calibrated_cache_v1/launch_pilot.json).
The [pilot readout](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261104_subject_calibrated_cache_v1/pilot/summary.json),
[production resource choice](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261104_subject_calibrated_cache_v1/production_resources.json)
and [full supervised launch](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261104_subject_calibrated_cache_v1/launch_production.json)
retain the transition from numerical/resource checks to cache production.
The same run's [resource-only continuation source](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261104_subject_calibrated_cache_v1/execution_source_v2.json),
[expanded resource inspection](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261104_subject_calibrated_cache_v1/parallel_resources_v2.json),
[continuation launch](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261104_subject_calibrated_cache_v1/launch_parallel_v2.json)
and [retained-file/input check](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261104_subject_calibrated_cache_v1/resource_continuation_v2_integrity.json)
preserve the execution change without relabelling the original model or calibration.

The [equivalent accelerated source](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261104_subject_calibrated_cache_v1/execution_source_v5.json),
[retained CPU/full-fit comparisons](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261104_subject_calibrated_cache_v1/accelerator_validation_v1/summary.json),
[shared-buffer GPU revalidation](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261104_subject_calibrated_cache_v1/accelerator_validation_v2/summary.json)
and [independent two-arm and failure checks](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261104_subject_calibrated_cache_v1/accelerator_validation_v2/verification.json)
retain numerical, execution and timing evidence. The validation protocol owns
the CPU-reference source; the independent check documents a summary metadata
variable correction. Preserve the earlier failed preflight and superseded
transport results. Retained CPU timings and new GPU timings do not substitute
for a sustained production throughput measurement.
The [mixed-worker execution source](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261104_subject_calibrated_cache_v1/execution_source_v6.json)
and [routing/source verification](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261104_subject_calibrated_cache_v1/accelerator_validation_v3/summary.json)
reuse those numerical comparisons without additional fitting. The
[all-GPU-dispatch timing](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261104_subject_calibrated_cache_v1/accelerated_throughput_v5.json)
retains the measured queueing bottleneck that motivated a smaller GPU subset.
The [mixed resource choice](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261104_subject_calibrated_cache_v1/hybrid_resources_v6.json),
[supervised launch](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261104_subject_calibrated_cache_v1/launch_hybrid_v6.json),
[retained-file check](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261104_subject_calibrated_cache_v1/accelerator_continuation_v6_integrity.json)
and [first outputs from each backend](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261104_subject_calibrated_cache_v1/hybrid_sample_verification_v6.json)
preserve the continuation and its array smoke checks. Earlier complete CPU and
GPU tasks retain their own backend identities.
The [sustained mixed-worker measurement](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261104_subject_calibrated_cache_v1/hybrid_throughput_v6.json)
records throughput, CPU use, memory, backend waiting and the limits of its
completion estimate; it is not a paired model-performance comparison.

The cache interface retains frozen public splits and training PCA, individual
calibration/support, native feature references, fixed and τ/β predictions,
residuals, states, numerical status and waveform quality. Short REFED uses its
actual support and remains distinguishable. Dense repeated observation
operators are reconstructed from their declared clock/reference. Keep all
failed/interrupted outcomes; the pilot's provisional coordinates and fits are
separate from production. Current execution is owned by the registry; this
retention entry does not establish successful full-cache completion.

## Four-dataset downstream input cache — 2026-11-04

The Visual-only [v2 migration contract](configs/physiology_semantic_tokenizer/downstream_input_v2.yaml)
produces the [measurement v6 manifest](../data/cache/physiology_semantic_clean_v6/cache_manifest.json)
and [downstream v2 manifest](../data/cache/physiology_downstream_v2/cache_manifest.json).
The [measurement verification](../data/cache/physiology_semantic_clean_v6/verification.json)
and [complete downstream verification](../data/cache/physiology_downstream_v2/verification.json)
own completion and exact support. The
[statistics and channel-distribution report](../data/cache/physiology_downstream_v2/analysis_20261110_v1/report.html)
links per-subject normalization, common/variable native channel identities and
matched-window spectral summaries. The original generations below remain
retained; SSM outputs are not migrated by this input-only producer.

The [input contract](configs/physiology_semantic_tokenizer/downstream_input_v1.yaml)
and [frozen sample/split plan](../data/cache/physiology_downstream_v1/input_plan.json)
define the independent downstream input generation. Its
[record manifest](../data/cache/physiology_downstream_v1/cache_manifest.json),
[complete record/sample verification](../data/cache/physiology_downstream_v1/verification.json)
and [independent Visual EDF check](../data/cache/physiology_downstream_v1/visual_native_verification.json)
own the numerical and identity checks. Source EEG is processed once per native
record; retained Hb arrays and event timing keep their original identities.
The [production source](../data/cache/physiology_downstream_v1/source_manifest.json),
[supervised launch](../data/cache/physiology_downstream_v1/launch_build.json),
[resource choice](../data/cache/physiology_downstream_v1/resource_choice.json)
and [consumer timing](../data/cache/physiology_downstream_v1/consumer_performance.json)
retain reproducibility and performance evidence. The consumer timing compares
identical cached samples before/after record-geometry memoization; it is not a
model-performance result. Preserve all exclusion identities and REFED tail masks.
SSM keeps its separate 90-second input route, and the old v5/benchmark artifacts
are not relabelled or overwritten by this cache.

## Find results by question

Suite names below are relative to `runs/physiology_semantic_tokenizer/`.
Follow an evidence entry to its exact run, owning summary, endpoint tables and
report links. The [entrypoint/config/test map](README.md#entrypoint-config-and-test-map)
provides the corresponding implementation route; [run-directory guidance](runs/README.md)
explains the path hierarchy and reading order.

| Research question | Suite root | Evidence entry |
| --- | --- | --- |
| Can complete Tak output and full residual be independently quantized and predicted from context? | `dual_component_tokenizer/` | [Independent component/residual vocabularies](#independent-componentresidual-vocabularies--2026-10-28) |
| What changes when the Tak/SPM hemodynamic equations, tied total Hb and original-prior reference are restored? | `shared_driver_reconstruction/` | [Tak hemodynamic migration](#tak-hemodynamic-migration--2026-10-27) |
| Does the unified filter change post-10.20 conclusions without adding components? | `shared_driver_reconstruction/` | [Selected-example filter sensitivity](#selected-example-filter-sensitivity--2026-10-27) |
| Which information survives hard tokens, and do time/region relations or a shape-plus-scale architecture help? | `functional_tokenizer/` | [Frozen relationships and local shape tokens](#frozen-relationships-and-local-shape-tokens--2026-10-25) |
| How do model-compatibility scores vary across the registered public inventory and frozen observation panels? | `model_compatibility/` | [Population distributions and typical curves](#model-compatibility-distributions-and-typical-curves--2026-10-23) |
| Can the frozen observation family meet separate EEG/Hb tolerances, and which failures remain numerical? | `source_observability/` | [Shared-driver conditional feasibility](#shared-driver-conditional-feasibility--2026-10-22) |
| Does the missing independent common-volume direction restrict sustained 30/90 s Hb reconstruction? | `shared_driver_reconstruction/` | [30/90 s volume-drive diagnostic](#continuous-hb-compatibility-and-independent-volume-direction--2026-10-22) |
| Do local channels, geometry and independent dynamics contribute separately? | `shared_driver_spatial/` | [Complete spatial experiment](#local-spatial-complete-experiment--2026-10-20), [initial software evidence](#local-spatial-software-and-metadata--2026-10-16) |
| How do the diagnostic families compare across datasets? | Multiple suites, resolved by the report evidence map | [REFED and four-dataset comparison](#refed-backfill-and-four-dataset-comparison--2026-10-13) |
| What does a fixed shared driver reconstruct, and how do observation and solver choices affect it? | `shared_driver_reconstruction/` | [Fixed-structure semantics](#fixed-structure-physiology-semantics--2026-09-28), [EEG proxy rates](#eeg-proxy-sampling-rate-comparison--2026-10-10), [reconstruction diagnostics](#reconstruction-and-measurement-diagnostics) |
| Are fitted parameters repeatable and supported away from boundaries? | `shared_driver_parameter_stability/` | [Parameter stability and common interior](#parameter-stability-and-common-interior--2026-10-10) |
| What output support and continuous-state constraints do the observations provide? | `ssm_output_support/` | [Output support and continuous states](#ssm-output-support-and-continuous-states--2026-10-10) |
| Which observation semantics survive mechanism and hardware controls? | `observation_semantics/` | [Observation semantics](#observation-semantics--git-retention-2026-10-10) |
| What do response dynamics and continuous representations recover? | `semantic_response_discovery/` | [Response dynamics and continuous semantics](#response-dynamics-and-continuous-semantics--2026-10-02-run) |
| Do finite responses and independent observations improve hidden-feature prediction? | `ssm_strengthening/` | [Finite response and independent observations](#finite-response-and-independent-observations--2026-10-03) |
| Do regional and spectral coordinates add shared information? | `shared_driver_modes/` | [Regional spectral shared drivers](#regional-spectral-shared-drivers--2026-10-02) |
| What can the fitted components be attributed to? | `shared_driver_attribution/` | [Structured-component attribution](#structured-component-attribution--2026-10-02) |
| How sensitive is the conditional teacher to observation mismatch and driver priors? | `shared_driver_teacher_robustness/` | [Conditional teacher robustness](#conditional-teacher-robustness--2026-10-01) |
| What do native Hb pairs and measurement processing show? | `data_quality_audit/` | [Native Hb direction prevalence](#native-hb-direction-prevalence--2026-09-28), [measurement diagnostics](#reconstruction-and-measurement-diagnostics) |
| What did earlier identifiability, inference and temporal diagnostics establish? | `t3_*`, `t3c_*`, `step5/`, `step5a_inference_consistency/`, `ssm_overnight/` | [T3 and Step5 evidence](#t3-identifiability-and-step5-inference), [overnight snapshot](#overnight-evidence-snapshot--2026-09-10), [Step5A0 snapshot](#step5a0-evidence-snapshot--2026-09-07) |
| What is retained from the original teacher and tokenizer qualification? | `e0_*`, `e1_*`, `e2_*`, `r0*`, `r1*`, `r2*` | [E0–E2 and R-series evidence](#e0e2-and-r-series-qualification-evidence), [Token Atlas](#token-atlas) |

[Comparison-method evidence](#comparison-methods) and [Croce validation](#croce-validation)
keep their separate package owners. [Retention and migration history](#retention-and-migration-history)
records storage changes and dated cleanup separately from the result-reading routes.

Some run and checkpoint paths below point to local Git-ignored artifacts that remain
useful in this workspace but are not part of the tracked paper record. For manuscript
Methods/Results, start with the linked human-readable reports and campaign tables;
use local payloads only when a report explicitly requires them.

## Spatial τ/β case selection and contour display — 2026-10-29

The [spatial contract](configs/physiology_semantic_tokenizer/shared_driver_tak_topography_v1.yaml),
[frozen candidate inventory](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261029_tau_beta_topography_v1/plan.json),
[selection scores](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261029_tau_beta_topography_v1/screen_summary.json)
and [user-requested stop record](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261029_tau_beta_topography_v1/measured_execution.json)
retain the exploratory scope and partial fitting denominator. Preserve all
source snapshots, synthetic controls, preparation, task JSON/NPZ and launch logs;
the incomplete matrix does not establish a full between-subject spatial result.
The [contour style preview](../docs/reports/interpretability_analysis/20261029_tau_beta_topomap_style_preview_v3/index.html)
uses a complete retained subject without refitting. The
[three-subject examples](../docs/reports/interpretability_analysis/20261029_tau_beta_topomap_examples_v1/index.html)
use a common first-window convention with missing locations visible and shared
parameter color scales. Their original points and
range-preserving display convention are explicit; finer image pixels do not
increase measurement resolution. Visual results inherit the
[documented EEG identity defect](../docs/DATA_CONTRACT.md#visual-eeg-channel-identity-finding--2026-10-29)
and are excluded from this preview.

## Matched τ/β and within-subject task parameters — 2026-10-28

The [versioned contract](configs/physiology_semantic_tokenizer/shared_driver_tak_task_parameters_v1.yaml)
owns the matched parameter-pair and task extension. Its
[frozen plan](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261028_tak_tau_beta_tasks_v1_run2/plan.json),
[complete fitting summary](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261028_tak_tau_beta_tasks_v1_run2/measured_summary.json)
and [read-only analysis](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261028_tak_tau_beta_tasks_v1_run2/task_parameter_analysis_v1/summary.json)
retain all requested/admitted identities, paired estimates, task predictions,
subject-level intervals and multiplicity-adjusted permutation results.
The [independent readout check](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261028_tak_tau_beta_tasks_v1_run2/analysis_validation.json)
recomputes every held-out decision with a scalar implementation. Parent task and
prepared-array identity is checked separately; reused results are not new repeats.

The [report candidates](../docs/reports/interpretability_analysis/staging/03_tau_beta_task_parameters_20261029_v2/index.html)
and [bitmap PDF atlas](../docs/reports/interpretability_analysis/staging/03_tau_beta_task_parameters_20261029_v2/FIGURE_ATLAS.pdf)
separate reconstruction benefit, individual-parameter distributions, held-out
task discrimination and synthetic bias. The full point population and negative
comparisons accompany any nominated figure. Retain resolved contracts, source
snapshots, supervised launches/logs, prepared observations, all task JSON/NPZ,
the versioned analysis source/tables/nulls, and the
[metadata-only first preflight failure](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261028_tak_tau_beta_tasks_v1/preflight_failure.json).
Original public data and protected comparison evidence remain unchanged.

## Complete public-inventory Tak mismatch — 2026-10-28

The [four-axis contract](configs/physiology_semantic_tokenizer/tak_mismatch_v1.yaml)
uses the current reduced Tak model and a complete public v5/none inventory.
The owning evidence root is
[`20261028_v1`](runs/physiology_semantic_tokenizer/tak_mismatch/20261028_v1/plan.json),
with [frozen source](runs/physiology_semantic_tokenizer/tak_mismatch/20261028_v1/source_manifest.json),
[numerical validation](runs/physiology_semantic_tokenizer/tak_mismatch/20261028_v1/software_validation.json),
[synthetic replay](runs/physiology_semantic_tokenizer/tak_mismatch/20261028_v1/synthetic_summary.json),
[preparation evidence](runs/physiology_semantic_tokenizer/tak_mismatch/20261028_v1/prepare_summary.json),
and [supervised commands and logs](runs/physiology_semantic_tokenizer/tak_mismatch/20261028_v1/launch.json).
Per-record `prepared/*.json` and `weak/*.npz` own continuous-support weak
residuals; `tasks/` and `current_dof/tasks/` own fixed and shared-parameter
fits. These are filtered-coordinate descriptive diagnostics, separate from the
historical inlet-balance compatibility evidence below. Registered lifecycle
and scientific interpretation remain in the research-state registry.
The bounded [subject/task plotting panel](runs/physiology_semantic_tokenizer/tak_mismatch/20261028_v1/plot_priority_v1/plan.json)
has its own [supervised launch](runs/physiology_semantic_tokenizer/tak_mismatch/20261028_v1/plot_priority_v1/launch.json)
and versioned [plot exports](runs/physiology_semantic_tokenizer/tak_mismatch/20261028_v1/plot_priority_v1/exports/).
Those exports preserve pending/failed denominators and do not imply completion
of the original full shared-parameter inventory.

The [fixed-parameter physiological exploration](runs/physiology_semantic_tokenizer/tak_mismatch/20261028_v1/fixed_physiology_v1/summary.json)
uses the [reviewed analysis contract](configs/physiology_semantic_tokenizer/tak_mismatch_fixed_physiology_v1.yaml)
and [frozen execution source](runs/physiology_semantic_tokenizer/tak_mismatch/20261028_v1/fixed_physiology_v1/source_pipeline_manifest_v1.json).
It retains full fixed-result distributions, paired task comparisons, repeatability,
residual direction geometry and a prespecified EOG panel with an amplitude-matched
preprocessing control. [Numerical checks](runs/physiology_semantic_tokenizer/tak_mismatch/20261028_v1/fixed_physiology_v1/verification.json)
and all failures remain with the analysis; no parent SSM is refitted.
The [physiological mismatch report](../docs/reports/interpretability_analysis/20261029_fixed_tak_physiology_mismatch_v3/TECHNICAL_REPORT.html)
([PDF](../docs/reports/interpretability_analysis/20261029_fixed_tak_physiology_mismatch_v3/TECHNICAL_REPORT.pdf),
[bitmap atlas](../docs/reports/interpretability_analysis/20261029_fixed_tak_physiology_mismatch_v3/FIGURE_ATLAS.pdf))
separates measured associations, preprocessing sensitivity and unverified
physiological attribution; it is a communication export of these owning tables.
The [Visual channel impact audit](runs/physiology_semantic_tokenizer/tak_mismatch/20261028_v1/fixed_physiology_v1/visual_channel_impact_audit_v1.json)
owns the revised interpretation boundary: Visual results involving EEG or
spatial geometry retain only their historical erroneous-mapping meaning;
independently audited Hb-only endpoints retain their original conditions.
The [v1 report](../docs/reports/interpretability_analysis/20261029_fixed_tak_physiology_mismatch_v1/TECHNICAL_REPORT.html)
and all numerical evidence remain unchanged.

The [spatial mismatch analysis](runs/physiology_semantic_tokenizer/tak_mismatch/20261028_v1/fixed_physiology_v1/spatial_patterns_v2/summary.json)
retains all record/channel metrics and exploratory candidate rankings. Its
[MNE-style gallery](../docs/reports/interpretability_analysis/20261029_fixed_tak_spatial_mismatch_v2/index.html)
and [PDF](../docs/reports/interpretability_analysis/20261029_fixed_tak_spatial_mismatch_v2/report/TECHNICAL_REPORT.pdf)
show selected subject maps, early/late checks and all native records by metric.
Partial time support remains visible; the stricter coverage threshold belongs
only to case selection. Visual maps are limited to the independently audited
Hb-only endpoints. [Numerical verification](runs/physiology_semantic_tokenizer/tak_mismatch/20261028_v1/fixed_physiology_v1/spatial_patterns_v2/verification.json)
checks the retained scalar values and record-equal aggregation. The initial
derived analysis and the first incomplete PDF export remain at their original
versioned paths; neither replaces the parent fixed evidence.

The [2026-11-03 mismatch synthesis](../docs/report/20261103_ssm_measured_mismatch_summary_v3/REPORT.md)
([PDF](../docs/report/20261103_ssm_measured_mismatch_summary_v3/TECHNICAL_REPORT.pdf),
[HTML](../docs/report/20261103_ssm_measured_mismatch_summary_v3/TECHNICAL_REPORT.html))
summarizes the fixed-model, completed bounded shared-parameter, spatial and EOG
evidence. It distinguishes corrected task tests from descriptive associations
and selected examples, retains failure coverage and the Visual interpretation
boundary, and adds no fits or statistical tests.

The [2026-11-04 mechanism-pattern review](../docs/report/20261104_ssm_mechanism_patterns_v6/report/TECHNICAL_REPORT.html)
([PDF](../docs/report/20261104_ssm_mechanism_patterns_v6/report/TECHNICAL_REPORT.pdf),
[bitmap atlas](../docs/report/20261104_ssm_mechanism_patterns_v6/report/FIGURE_ATLAS.pdf))
uses [versioned descriptive tables](runs/physiology_semantic_tokenizer/tak_mismatch/20261028_v1/fixed_physiology_v1/mechanism_patterns_v1/summary.json)
and their [independent scalar checks](runs/physiology_semantic_tokenizer/tak_mismatch/20261028_v1/fixed_physiology_v1/mechanism_patterns_v1/verification.json).
It combines complete-region subject comparisons, angular full-head fixed maps,
record stability, parameter/input-condition sensitivity and EOG controls.
Shared-parameter plots retain their three-position support and failed terminal
values; extrapolated display colour is distinguished from measured positions.
No original fit, spatial ranking or confirmatory verdict is changed.

The [Visual native-channel revision](configs/physiology_semantic_tokenizer/tak_mismatch_visual_corrected_v2.yaml)
has a separate [input plan](runs/physiology_semantic_tokenizer/tak_mismatch/20261104_visual_corrected_v2/plan.json),
[source migration](runs/physiology_semantic_tokenizer/tak_mismatch/20261104_visual_corrected_v2/source_execution_v2_manifest.json),
[input/numerical checks](runs/physiology_semantic_tokenizer/tak_mismatch/20261104_visual_corrected_v2/repair_pilot_verification.json),
and [supervised execution and report commands](runs/physiology_semantic_tokenizer/tak_mismatch/20261104_visual_corrected_v2/launch.json).
It retains the original Hb arrays and temporal supports, recomputes the corrected
native EEG coordinates, and keeps the old invalid-identity evidence unchanged.
The four-dataset comparison replaces only Visual and uses the original shared
three-pair panel for matched coverage. Execution state remains in the registry
and the linked run's completion artifacts.

## Sensor proxy interventions under fixed Tak — 2026-10-27

The [versioned contract](configs/physiology_semantic_tokenizer/shared_driver_sensor_proxy_v1.yaml)
and [protocol](../docs/EXPERIMENT_PLAN.md#传感器空间代理的固定-tak-首轮检验2026-10-27)
define the bounded public Single-Trial layer 0–3 comparison. Evidence is retained in
[`20261027_measured_v2`](runs/physiology_semantic_tokenizer/shared_driver_sensor_proxy_v1/20261027_measured_v2/launch.json),
including its frozen source, metadata plan, preparation records, training-frozen
selection, per-task predictions/residuals, failures and supervisor/resource records.
The [complete summary](runs/physiology_semantic_tokenizer/shared_driver_sensor_proxy_v1/20261027_measured_v2/summary.json),
[independent array audit](runs/physiology_semantic_tokenizer/shared_driver_sensor_proxy_v1/20261027_measured_v2/array_audit.json)
and [common-support residual analysis](runs/physiology_semantic_tokenizer/shared_driver_sensor_proxy_v1/20261027_measured_v2/residual_analysis_v1/residual_summary.json)
retain separate full-plan and common-success denominators.
The [2026-10-28 detailed report](runs/physiology_semantic_tokenizer/shared_driver_sensor_proxy_v1/20261027_measured_v2/report_20261028_v6/REPORT.pdf)
explains the configurations, selection and negative results; the
[complete waveform atlas](runs/physiology_semantic_tokenizer/shared_driver_sensor_proxy_v1/20261027_measured_v2/report_20261028_v6/WAVEFORM_ATLAS.pdf)
shows every development/evaluation target, including failed joint fits.
Both use bitmap figures and selectable body text. Their
[delivery checks](runs/physiology_semantic_tokenizer/shared_driver_sensor_proxy_v1/20261027_measured_v2/report_20261028_v6/delivery_checks.json)
record rendering and evidence verification; the report does not replace the run.
The [synthetic pilot](runs/physiology_semantic_tokenizer/shared_driver_sensor_proxy_v1/20261027_synthetic_v1/synthetic_summary.json)
is software evidence. The [versioned preparation repair](runs/physiology_semantic_tokenizer/shared_driver_sensor_proxy_v1/20261027_measured_v2/revision.json)
points to the preserved first attempt, which failed at its path-type boundary
before signal reading. Run records own live progress; the research registry owns
registered execution and scientific interpretation. These are development data,
and the Hb-only reference is a regularized conditional fit rather than a proof of
global physical unreachability.

Git retains the pilot/failure conclusions, metadata, summaries and audits of the
completed run. Prepared feature/operator arrays, task predictions and residuals,
and FIR predictions remain in the local archive. These inputs preserve training
coordinate and wrong-pair checks without rereading native datasets. Each frozen
source tree is retained locally byte-for-byte in its adjacent `source_snapshot.tar.gz`;
extract the archive in that run or analysis directory to restore the recorded
`source_snapshot/` paths. Runtime caches, Python bytecode and controller locks
remain local. No original measurement files or unrelated running campaigns are
part of this retained package.

## Tak hemodynamic migration — 2026-10-27

The [versioned contract](configs/physiology_semantic_tokenizer/shared_driver_tak_v1.yaml)
owns the paired inlet-balance/Tak design on newly prepared unified cached Hb.
The retained package is
[`20261027_tak_v1_run1`](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261027_tak_v1_run1/plan.json):
[measured comparisons](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261027_tak_v1_run1/measured_summary.json),
[parameter/initial-prior sensitivity](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261027_tak_v1_run1/sensitivity_summary.json),
[known-truth synthetic controls](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261027_tak_v1_run1/synthetic_summary.json),
and [independent array verification](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261027_tak_v1_run1/array_verification.json).
The [PDF report](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261027_tak_v1_run1/report_v4/REPORT.pdf)
and [complete waveform atlas](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261027_tak_v1_run1/report_v4/WAVEFORM_ATLAS.pdf)
are bitmap-figure communication exports; numerical task records remain the source.

Retain the resolved contract, exact public identities, new development-only
coordinates, prepared targets/operators, per-task fits and failures, summaries,
supervisor/resource records and frozen fitting source. The later array-audit and
report sources are retained separately. Git carries the summaries/endpoint rows,
run/source identities and final PDF report with its referenced bitmaps; the atlas
PDF retains every plotted record. Prepared inputs, complete task JSON records,
and the HTML export remain local. Frozen fitting source is stored locally
byte-for-byte in `source_snapshot.tar.gz`;
extract it in the run directory to restore the recorded `source_snapshot/` paths.
Dense task trajectory/operator NPZ files, numerical caches, superseded
exports and page previews remain local and can be regenerated from the saved
inputs and frozen implementation in a fresh run. Conditional states, parameter priors,
numerical search boundaries and offline feature completion do not establish
physiological truth or full Tak DCM replication. Earlier exports and the aborted
preflight retain their original identities and are not replacement results.

## Tak disjoint-subset parameter repeatability — 2026-10-28

The [versioned contract](configs/physiology_semantic_tokenizer/shared_driver_tak_repeatability_v1.yaml)
owns the new 10 Hz reestimation experiment on the retained Tak cohort, using
the same prefrontal montage and original development identities. Its
[frozen window/condition plan](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261028_tak_repeatability_10hz_v1_run2/plan.json),
[completed fitting summary](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261028_tak_repeatability_10hz_v1_run2/measured_summary.json)
and [read-only array-checked analysis](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261028_tak_repeatability_10hz_v1_run2/repeatability_analysis_v1/summary.json)
are the evidence entrypoints. Each dot is an actual estimate from a distinct
nonoverlapping data subset; native record/support membership remains explicit.
REFED same-emotion primary and other-emotion supplementary videos stay separate.

The [PNG/HTML export](../docs/reports/interpretability_analysis/staging/02_parameter_individuality_expanded_20261028_v3/index.html)
and [bitmap PDF atlas](../docs/reports/interpretability_analysis/staging/02_parameter_individuality_expanded_20261028_v3/FIGURE_ATLAS.pdf)
show all parameter estimates, within-support and across-support dispersion,
subject-cluster intervals, paired reconstruction and complete failure counts.
They preserve the distinction between numerical optimization stability and
stable individual characteristics; the old 4 Hz two-window export remains historical.

Retain the resolved contracts, frozen fitting source, development-coordinate
provenance, prepared arrays, per-task JSON/NPZ, all failures, supervisor/resource
records and the versioned analysis source/tables. The
[first metadata preflight](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261028_tak_repeatability_10hz_v1/preflight_failure.json)
stopped before signal reads because the Visual calibration-coordinate suffix
was omitted; the replacement preserves that montage identity. No original data
or protected comparison materials were changed.

## Independent component/residual vocabularies — 2026-10-28

The [versioned contract](configs/physiology_semantic_tokenizer/dual_component_tokenizer_v1.yaml)
defines the new full-output target and consumer generation. The
[v2 launch](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261028_v2/launch.json),
[frozen source](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261028_v2/source/manifest.json),
[verification](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261028_v2/verification.json)
and [complete identity plan](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261028_v2/inventory.json)
are the execution evidence route. Per-task records and the run's analysis
summary own numerical outcomes; project execution remains registry-owned.

Retain the complete planned/failure denominator, resolved configurations,
training coordinates, tokenizer checkpoints needed by the masked consumer,
integer IDs, decoded dictionaries, subject tables, sensitivity witnesses,
source snapshots and supervisor/resource records. Prepared caches and training
logs remain local. The
[v1 interruption](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261028_v1/interruption.json)
preserves the clock-roundoff failure and its original implementation; v2
recomputes preparation and coordinates without reusing its numerical targets.
Neither vocabulary reconstruction nor patch-boundary smoothness establishes
physiological truth or whole-trajectory Tak compatibility.

The [v2 GPU-budget interruption](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261028_v2/interruption.json)
retains the over-budget benchmark and original code. The
[v3 consumer launch](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261028_v3/launch.json)
uses committed code with separate training-step and GPU-memory budgets.
Its [input-reuse record](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261028_v3/input_reuse.json)
identifies the unchanged v2 target producer, complete failure denominator and
frozen scales. Benchmark and model checkpoints start fresh; the interrupted
benchmark is not a fixed-budget tokenizer result. The
[runtime profile](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261028_v3/runtime_profile.json)
measures synthetic compute throughput only, not scientific performance.

Read the [analysis summary](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261028_v3/analysis/summary.json)
with its [subject reconstruction table](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261028_v3/analysis/reconstruction_subjects.csv)
and [paired masked comparisons](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261028_v3/analysis/masked_paired_comparisons.csv).
The [teacher sensitivity record](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261028_v3/sensitivity/summary.json)
preserves the unavailable distinct-alternative comparison. Example curves are
under each explicit `masked/<route>/seed_<seed>/trace_eeg.png` and
`trace_hb.png`; they use the first retained validation identity for illustration.

The [30-second global latent health contract](configs/physiology_semantic_tokenizer/dual_component_latent_health_v1.yaml)
has a separate [public development plan](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261105_latent_health_v1/plan.json),
[frozen execution source](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261105_latent_health_v1/source_manifest.json),
[software checks](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261105_latent_health_v1/software_validation.json),
[synthetic interface replay](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261105_latent_health_v1/synthetic.json)
and [durable launch](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261105_latent_health_v1/launch.json).
The [input slice/scale audit](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261105_latent_health_v1/input_verification.json)
and [GPU concurrency measurements](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261105_latent_health_v1/benchmark.json)
retain independent preparation checks and the measured worker choice.
This generation evaluates paired HbO/HbR and separate S/O latent vocabularies;
EEG's proposed voltage supervision remains outside its measured training scope.
Its [complete fixed-matrix results](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261105_latent_health_v1/summary.json)
retain every seed, per-dataset/branch health failure, continuous-reference
reconstruction and context-replacement diagnostic. The
[independent verification](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261105_latent_health_v1/verification_v1.json)
recomputes usage and validation metrics, audits exact training budgets and
integer decoding, and separates subject-level mean bias from centered error.
The CPU/CUDA float32 replay difference is retained separately from the passing
same-backend replay; it does not change saved predictions or health thresholds.

Waveform/codebook refinement retains the parent teacher and training scales.
Read each finite round's own summary:
[`refine v1`](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261028_refine_v1/refinement_summary.json),
[`refine v2`](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261028_refine_v2/refinement_summary.json),
and [`refine v3 with seed repetitions`](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261028_refine_v3/refinement_summary.json).
Their versioned contracts use the same names under `configs/physiology_semantic_tokenizer/`.
`refinement/<candidate>/seed_<seed>/{continuous,vq1,vq2}/` holds validation
predictions, per-subject metrics and codebook usage; `waveform_dictionaries.npz`
and each level's integer IDs preserve independent hard decoding. The final
[`versioned figure export`](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261028_refine_v3/analysis_export_v2/figure_index.json)
shows fixed validation examples, the continuous-to-hard gap and seed variation.
Test subjects are excluded from refinement; same-validation seed repetitions do
not supply independent data confirmation or a new masked-prediction result.

The electrode-voltage generation is owned by
[`voltage v1`](configs/physiology_semantic_tokenizer/dual_component_voltage_v1.yaml)
and its decoder-only [`v2`](configs/physiology_semantic_tokenizer/dual_component_voltage_v2.yaml).
The [producer summary](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261029_voltage_v1/voltage_summary.json)
retains all trained candidates, including rejected Hb boundary/overlap approaches.
The [frozen synthesis selection](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261029_voltage_v2/voltage_selection.json)
and [completed-artifact reuse](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261029_voltage_v2/voltage_input_reuse.json)
explain the version transition without new fitting.
Read the [final comparison](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261029_voltage_v2/voltage_summary.json)
with [subject results](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261029_voltage_v2/voltage_analysis_subjects.csv)
and [waveform figures](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261029_voltage_v2/voltage_figure_index.json).
The [signed-change neighborhood audit](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261029_voltage_v2/boundary_neighborhood_audit_v1.json)
separates abrupt seam jumps from wider patch offsets; the
[fixed-word mean-range diagnostic](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261029_voltage_v1/voltage_quantization_diagnostic_v1.json)
localizes the EEG saturation failure. Neither post-evaluation diagnosis was used
to tune the retained models. The [delivery verification](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261029_voltage_v2/delivery_verification_v1.json)
checks fixed step budgets, target closure and independent Hb replay.

The [frozen S-token lag reanalysis](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261029_s_token_lags_v1/summary.json)
owns subsequent conditional token counts and within-subject random-pairing
controls. Its [report](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261029_s_token_lags_v1/REPORT.md)
and [three-panel heatmap atlas](runs/physiology_semantic_tokenizer/dual_component_tokenizer/20261029_s_token_lags_v1/heatmaps/index.html)
provide the same vocabulary order across datasets and subjects; figure definitions
and source identities remain in the run, under the
[analysis contract](configs/physiology_semantic_tokenizer/dual_component_token_lags_v1.yaml).

## Frozen relationships and local shape tokens — 2026-10-25

The completed [TK-FUNCTIONAL parent summary](runs/physiology_semantic_tokenizer/functional_tokenizer/20261011_v1/summary.json)
owns its eight-arm training, hidden-Hb comparisons and mechanism controls. Its
24 failed native trials remain in the original 5,008-trial denominator. New
probes use only the shared retained subset and frozen public subject split.

| Probe | Contract | Numeric evidence |
| --- | --- | --- |
| Frozen QT/Q0/CT patch semantics and temporal/regional feature comparisons | [Relation contract](configs/physiology_semantic_tokenizer/functional_relation_probe_v1.yaml) | [Per-subject summary](runs/physiology_semantic_tokenizer/functional_tokenizer/20261025_relation_v1/summary.json), [paired analysis](runs/physiology_semantic_tokenizer/functional_tokenizer/20261025_relation_v1/analysis.json) |
| New local shape IDs, continuous scales and current/past-token Hb prediction; SSM vs matched smoothing | [Shape contract](configs/physiology_semantic_tokenizer/functional_shape_probe_v1.yaml) | [Per-subject summary](runs/physiology_semantic_tokenizer/functional_tokenizer/20261025_shape_v1/summary.json), [paired analysis](runs/physiology_semantic_tokenizer/functional_tokenizer/20261025_shape_v1/analysis.json) |
| Correct temporal and regional pairing vs condition-matched donors, using frozen shape exports | [Pairing contract](configs/physiology_semantic_tokenizer/functional_shape_relations_v1.yaml) | [Per-subject summary](runs/physiology_semantic_tokenizer/functional_tokenizer/20261025_shape_relations_v1/summary.json), [paired analysis](runs/physiology_semantic_tokenizer/functional_tokenizer/20261025_shape_relations_v1/analysis.json) |

Retain each run's resolved configuration, source archive, launch/resource record,
atomic tasks and summary. Git retains the compact run records, paired analyses,
reports and figures. Atomic task payloads and numeric shape encoders with their
dictionaries remain local. The public
parent's coordinate/identity manifest, resolved contract, terminal summaries and
the cited QT mechanism records preserve the split, failure and interpretation
provenance. Dense hard-ID/scale exports, continuous references, parent signal
caches and old training checkpoints remain local; the new shape exports can be
rebuilt from the retained numeric encoders and the declared parent cache. Pilot
records retain throughput evidence without duplicating their model exports.
The [combined interpretation](runs/physiology_semantic_tokenizer/functional_tokenizer/20261025_shape_v1/REPORT.md)
is a communication view of these sources. Same-input waveform readability,
offline relationship classification and actual next-patch observed-Hb prediction
are distinct endpoints; none establishes physiological source recovery.

## Model-compatibility distributions and typical curves — 2026-10-23

The [versioned contract](configs/physiology_semantic_tokenizer/model_compatibility_v1.yaml)
and [design](../docs/EXPERIMENT_PLAN.md#五项模型相容性指标的总体分布与典型曲线2026-10-23)
separate the native public Hb inventory from the retained frozen output-support
and spatial panels. The numerical owners are the
[census summary](runs/physiology_semantic_tokenizer/model_compatibility/20261023_v1/summary.json),
its record/subject tables and per-record profiles, and the
[panel summary](runs/physiology_semantic_tokenizer/model_compatibility/20261023_v1/panels/summary.json)
with task JSON/NPZ and common-parameter tables. Keep the resolved configuration,
explicit identities, source snapshots, synthetic controls,
[supervised launches](runs/physiology_semantic_tokenizer/model_compatibility/20261023_v1/launch.json),
[resource measurements](runs/physiology_semantic_tokenizer/model_compatibility/20261023_v1/resources_resolved.json),
and [verification](runs/physiology_semantic_tokenizer/model_compatibility/20261023_v1/verification.json).

The Chinese [report](runs/physiology_semantic_tokenizer/model_compatibility/20261023_v1/report_v4/TECHNICAL_REPORT.pdf)
and [bitmap figure atlas](runs/physiology_semantic_tokenizer/model_compatibility/20261023_v1/report_v4/FIGURE_ATLAS.pdf)
show full distributions, subject weighting and explicitly selected waveform examples.
The [spatial stability migration](runs/physiology_semantic_tokenizer/model_compatibility/20261023_v1/derived_spatial_stability_v1/migration.json)
owns corrected raw spatial projections, and the
[dynamic-energy migration](runs/physiology_semantic_tokenizer/model_compatibility/20261023_v1/panels/dynamic_diagnostics_v2_migration.json)
owns corrected constant-nuisance diagnostics; original arrays, failed checks and
earlier exports remain retained. The cross-modal distance uses the actual discrete
observation operators; it is not the continuous third-order weak-form value.
Nonlinear values are legal conditional reconstruction witnesses under a finite
optimization budget, not converged optima. Wide common-parameter sets do not
identify physiology, and unscorable windows remain in the denominator record.

Git retains the census summaries, linked endpoint tables, correction/verification
records, and final v4 PDF, bitmap figures and formula sources. Panel task records,
arrays, source snapshots, launch logs and the duplicate HTML export remain local.
The earlier
[synthetic visual guide](runs/physiology_semantic_tokenizer/model_compatibility_guide/20261023_v7/report/TECHNICAL_REPORT.pdf)
keeps its PDF and provenance in Git, with its arrays archived locally as a
separate educational example.
Superseded report exports, rendered page previews and duplicate ZIP bundles
remain local; no retained experiment evidence is deleted by this selection.

## Shared-driver conditional feasibility — 2026-10-22

The [versioned contract](configs/physiology_semantic_tokenizer/shared_driver_feasibility_v1.yaml)
and [design](../docs/EXPERIMENT_PLAN.md#当前共享驱动模型的表达边界与联合可行性2026-10-22)
use the explicit retained public spatial parent. Evidence is owned by the
[run summary](runs/physiology_semantic_tokenizer/source_observability/20261022_feasibility_v1/summary.json),
its fixed stage manifests and task JSON/NPZ arrays. Preserve the resolved config,
source snapshot, [supervised launches](runs/physiology_semantic_tokenizer/source_observability/20261022_feasibility_v1/launch.json),
[resource choice](runs/physiology_semantic_tokenizer/source_observability/20261022_feasibility_v1/resources_resolved.json),
and [independent verification](runs/physiology_semantic_tokenizer/source_observability/20261022_feasibility_v1/verification.json).
The Chinese [PDF](../docs/report/20261022_shared_driver_feasibility_v1/TECHNICAL_REPORT.pdf)
and [HTML](../docs/report/20261022_shared_driver_feasibility_v1/TECHNICAL_REPORT.html)
are communication exports of this evidence.

Conservative float64 representation bounds, numerical minimum-norm residuals,
single-position vascular witnesses and hard-EEG-tolerance searches have distinct
interpretations. A legal low-error trajectory need not be an optimizer optimum
or a physiologically identified solution. The report retains numerical failures,
the separate strict joint criterion, conditional non-entry of parameter profiles,
and the mismatch controls that pass observation tolerances despite driver error.

## Selected-example filter sensitivity — 2026-10-27

The [bounded contract](configs/physiology_semantic_tokenizer/shared_driver_filter_retest_v1.yaml)
compares retained unfiltered arrays with freshly calibrated unified-cache inputs,
using only original, slow and no-decay arms. The numerical owner is
[summary.json](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261027_filtered_noextra_retest_v1/summary.json),
with [full metrics](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261027_filtered_noextra_retest_v1/metrics.csv)
and each task's saved prediction, state, driver and visibility mask.
The [verification](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261027_filtered_noextra_retest_v1/verification.json)
also owns a selection-denominator correction against the earlier run's
`evidence_v2`; selected identities and fitted arrays are unchanged, and the
executed plan is preserved.

The Chinese [report](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261027_filtered_noextra_retest_v1/report_v2/REPORT.pdf)
and [bitmap figure atlas](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261027_filtered_noextra_retest_v1/report_v2/FIGURES.pdf)
explain waveform shape, amplitude, common-scale error, hidden-segment baselines,
compatibility and the limits of changes to prior conclusions. Keep resolved
configuration, plan, preparation/calibration identities, task JSON/NPZ,
source snapshots, verification source, reports, and supervised
[launch](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261027_filtered_noextra_retest_v1/launch.json)
and [resource](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261027_filtered_noextra_retest_v1/resources.json)
records together. Earlier report exports and historical fits remain retained;
this selected-example diagnostic does not replace earlier population results.
The local archive retains the runtime source snapshot and patch, verification source and both
export renderers in `source_snapshot.tar.gz`; extract it in this run directory to restore
their recorded paths. Compiled caches and regenerable page previews stay local.

## Direct unforced p−v decay diagnostic — 2026-10-23

The [six-arm contract](configs/physiology_semantic_tokenizer/shared_driver_decay_v1.yaml)
changes only the p−v relaxation rate and its actual state-equation input, with
the retained public identities fixed by the
[plan](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261023_decay_v1/plan.json).
The numerical owner is the versioned
[corrected summary](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261023_decay_v1/evidence_v2/summary.json),
with [paired endpoints](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261023_decay_v1/evidence_v2/paired_contrasts.json)
and [fit metrics](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261023_decay_v1/evidence_v2/metrics.csv).
The [Chinese report](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261023_decay_v1/report_v4/REPORT.pdf)
and [bitmap figure atlas](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261023_decay_v1/report_v4/FIGURES.pdf)
summarize the retained arrays; [independent verification](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261023_decay_v1/evidence_v2/independent_verification.json)
checks their scores, dynamics, physical constraints and paired aggregation.
Earlier exports remain retained; v4 includes concise example identities,
visible fixed parameters and corrected comparison labels without changing results.
The [migration record](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261023_decay_v1/evidence_v2/migration.json)
separates physically infeasible fixed-upstream counterfactuals from valid original
fits. It preserves the original task records and fitted arrays, with no refits.
Keep both source snapshots, all original task JSON/NPZ and replay overlays,
resolved configuration, launch records, and
[resource measurements](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261023_decay_v1/resources.json).
The local archive retains both source snapshots and the per-export renderer sources in
`source_snapshot.tar.gz`; extract it in this run directory to restore their
recorded paths. The archive preserves source bytes and excludes compiled caches.
Fit failures, counterfactual failures, state recovery and observation errors have
separate denominators. The older output-component experiment below remains a
distinct retained result.

## Continuous Hb compatibility and independent volume direction — 2026-10-22

The versioned [contract](configs/physiology_semantic_tokenizer/shared_driver_volume_drive_v1.yaml)
reads the exact public continuous-record parents named in its
[plan](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261022_volume_drive_v1/plan.json).
Retain the [owning summary](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261022_volume_drive_v1/summary.json),
[paired endpoints](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261022_volume_drive_v1/metrics.csv),
[primary-source literature audit](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261022_volume_drive_v1/literature.json),
[Chinese bitmap report](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261022_volume_drive_v1/report_v2/REPORT.pdf),
and [independent score/observation checks](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261022_volume_drive_v1/report_v2/verification.json).
The original run's resolved configuration, source snapshot, launch records,
resource choices, complete synthetic/linear/measured task JSON and trajectory NPZ
remain the local audit package, including the byte-preserving `source_snapshot.tar.gz`;
extract it in this run directory to restore the recorded source paths and patch.
Report v1 is the retained first export; v2 corrects one
unsupported superscript glyph without changing numerical evidence.

Full-window reconstruction, Hb-only compatibility, blocked interpolation,
same-center shape comparisons and equal-capacity exchange controls have distinct
endpoints. A fitted common component does not identify its anatomical source;
linear minimum residuals may require nonphysical state excursions. This package
does not qualify a physiological teacher or replace the original measured data.

## Four independent fit/recovery diagnostics — 2026-10-21

The [owning design](../docs/EXPERIMENT_PLAN.md#拟合观测信息与生理恢复的四套独立诊断2026-10-21)
separates four scientific questions. Each suite retains its own fixed task plan,
resolved configuration, source snapshot, supervisor/resource records, complete
failures, endpoint tables and independent numerical verification. Current execution
and interpretation remain in the project registry.

| Question / suite | Owning numeric evidence | Independent technical report |
| --- | --- | --- |
| Data, priors and physiological recovery / `source_observability` | [Summary](runs/physiology_semantic_tokenizer/source_observability/20261021_v1/summary.json), [verification](runs/physiology_semantic_tokenizer/source_observability/20261021_v1/verification.json) | [PDF](../docs/report/20261021_source_observability_v2/TECHNICAL_REPORT.pdf), [HTML](../docs/report/20261021_source_observability_v2/TECHNICAL_REPORT.html) |
| Channels, geometry and dynamic dimension / `spatial_information` | [Summary](runs/physiology_semantic_tokenizer/spatial_information/20261021_v1/summary.json), [verification](runs/physiology_semantic_tokenizer/spatial_information/20261021_v1/verification.json) | [PDF](../docs/report/20261021_spatial_information_v3/TECHNICAL_REPORT.pdf), [HTML](../docs/report/20261021_spatial_information_v3/TECHNICAL_REPORT.html) |
| Conditional cross-modal information / `crossmodal_information` | [Summary](runs/physiology_semantic_tokenizer/crossmodal_information/20261021_v1/summary.json), [verification](runs/physiology_semantic_tokenizer/crossmodal_information/20261021_v1/verification.json); separately versioned matched-generator positive control under `20261021_positive_v1/` | [PDF](../docs/report/20261021_crossmodal_information_v3/TECHNICAL_REPORT.pdf), [HTML](../docs/report/20261021_crossmodal_information_v3/TECHNICAL_REPORT.html) |
| Physiological change versus observation mismatch / `mechanism_attribution` | [Summary](runs/physiology_semantic_tokenizer/mechanism_attribution/20261021_v1/summary.json), [verification](runs/physiology_semantic_tokenizer/mechanism_attribution/20261021_v1/verification.json) | [PDF](../docs/report/20261021_mechanism_attribution_v2/TECHNICAL_REPORT.pdf), [HTML](../docs/report/20261021_mechanism_attribution_v2/TECHNICAL_REPORT.html) |

The reports retain portable content JSON, searchable body text and tables, PNG
figures/formulas, LaTeX source, figure atlases and delivery checks. Retained measured
parents keep their original identity; no historical evidence is rewritten. Compact
plans, linked endpoint tables, summaries, verification results and source
identities are retained in Git. Full task tables and source snapshots remain
local. Each run's local `terminal_records.zip` losslessly retains
the original terminal JSON (and mechanism task CSV) files with their relative paths;
the archive was checked byte-for-byte against the local records. The spatial suite's
large `plan.json`, `information_results.json` and `profile_results.json` are retained
locally as lossless `.json.gz` copies; their working originals remain unchanged.
An evidence replay uses these local copies beside the archives.
Large per-task arrays and intermediate previews stay
local at the named run/export paths. Source-level replays require the explicit parent
arrays recorded by each contract; default tests use synthetic fixtures instead.
Resource pilots, including the mechanism suite's initial CLI startup rejection, stay
at their original versioned paths and do not count as formal scientific evidence.

## Local spatial complete experiment — 2026-10-20

The frozen `SSM-LOCAL-SPATIAL-v1` contract was executed on its registered public
Single-Trial panel, following the separate learned-calibration synthetic controls.

- [Complete synthetic summary](runs/physiology_semantic_tokenizer/shared_driver_spatial/20261020_synthetic_v1/summary.json)
  links the six independently calibrated scenario summaries, plans, training/selection
  records and terminal cells. Keep their known-truth diagnostics, resolved configuration,
  source snapshot, launch/resources records and independent `verification.json`.
- [Complete measured summary](runs/physiology_semantic_tokenizer/shared_driver_spatial/20261020_measured_v2/summary.json)
  retains numerical failures and unavailable wrong-EEG controls separately. Keep the
  immutable plan, coordinates, calibration/selection records, per-cell scores and arrays,
  [independent verification](runs/physiology_semantic_tokenizer/shared_driver_spatial/20261020_measured_v2/verification.json),
  [supervised launch](runs/physiology_semantic_tokenizer/shared_driver_spatial/20261020_measured_v2/launch.json),
  resources, execution history and source snapshot.
- `20261020_measured_v1` is resource-pilot evidence, not the final measured experiment.
  Its initial base-interpreter preparation failures and corrected repository-environment
  throughput measurements remain intact; final v2 preparation did not reuse those files.
- Communication export:
  [36-page PPT](../docs/report/20261020_local_spatial_v5/LOCAL_SPATIAL_REPORT.pptx),
  [slide PDF](../docs/report/20261020_local_spatial_v5/LOCAL_SPATIAL_REPORT.pdf),
  [39-page technical document](../docs/report/20261020_local_spatial_v5/TECHNICAL_REPORT.pdf)
  and [complete delivery bundle](../docs/report/20261020_local_spatial_v5/LOCAL_SPATIAL_DELIVERY.zip).
  The export retains per-page evidence links, full CSV tables, LaTeX source, PNG figures,
  and [numeric/layout/bitmap checks](../docs/report/20261020_local_spatial_v5/delivery_checks.json).
  Earlier report-export attempts remain local with their original identities.

Git retains the linked final plan, calibration/selection summaries, source identities,
execution and verification records, complete measured-cell CSV, report files and source
assets, plus the resource pilot's failure records. Prepared signal arrays, per-cell
JSON/NPZ payloads, preview images and the duplicate delivery ZIP remain in their existing
local directories together with full source snapshots and the duplicate measured-run
plan; array-level verification requires those retained local payloads.

## Local spatial software and metadata — 2026-10-16

The [versioned contract](configs/physiology_semantic_tokenizer/shared_driver_spatial_v1.yaml)
and [design](../docs/EXPERIMENT_PLAN.md#局部多通道观测与空间动态维数2026-10-16)
define the local multi-channel suite. Retain these bounded implementation checks:

Git retains the final v3 JSON evidence and source identities listed below. Source
snapshot copies, rebuildable
synthetic NPZ arrays, runtime locks and superseded v1/v2 directories remain local.

- [Synthetic smoke v3](runs/physiology_semantic_tokenizer/shared_driver_spatial/20261016_implementation_smoke_v3/summary.json):
  per-scenario known-readout checks, with scoring scales frozen from separate training
  seeds. Keep the resolved contract, source snapshot, execution record, scenario
  coordinates and complete cell diagnostics. This is not learned-calibration,
  measured-data or physiological qualification evidence.
- [Metadata plan v3](runs/physiology_semantic_tokenizer/shared_driver_spatial/20261016_metadata_plan_v3/plan.json):
  subject splits, frozen sensor identities, target-optode exclusions, window support,
  wrong-EEG availability and planned cells. Signal-array readers were disabled during
  this audit; no measured fit was performed.
- Preserve `20261016_implementation_smoke_v1` as superseded debugging evidence:
  its scales used evaluation statistics and must not support hidden-target claims.
  Preserve the v1 metadata plan and both v2 runs with their original source identities.
  The v3 checks reproduce v2 numerics and metadata while completing the read-dependency
  source snapshots and per-stage execution history.

## REFED backfill and four-dataset comparison — 2026-10-13

The [versioned protocol](../docs/EXPERIMENT_PLAN.md#refed-公开实验补齐与四数据集比较2026-10-13)
and [report evidence map](configs/physiology_semantic_tokenizer/refed_four_dataset_report_v1.yaml)
give the exact retained and REFED roots for the ten diagnostic families. Each
family keeps its own resolved contract, terminal task records, score tables,
failures, verification and source/supervisor identity. Shared/disjoint-optode
experiments are excluded. The base
[run](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261013_refed_physiology_semantics_v3/summary.json)
also retains planar-neighbour sensitivity and the separately versioned
[four-dataset transfer summary](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261013_refed_physiology_semantics_v3/four_dataset_transfer_v1/summary.json).
The response owner's
[four-dataset statistics](runs/physiology_semantic_tokenizer/semantic_response_discovery/20261013_refed_v2/four_dataset_comparison_v1/summary.json)
recompute dataset-equal effects and the registered nine-test family from the
disjoint old/new cell tables; they do not average previously reported intervals.

Retain fitted/profile arrays needed for numerical replay, native-record and
split identities, prepared representative windows, calibration inputs and the
explicit inherited-synthetic references. Frozen synthetic encoder checkpoints
remain under their original response run; public REFED probes retain that
encoder identity. Preparation caches are rebuildable and remain local. The new
artifacts stay local under the existing ignored run/report roots; reviewed
executable configs and report source are part of the code reading surface.
No historical evidence or failed attempt is removed or overwritten.

The [54-page Chinese PPT](../docs/report/20261013_refed_four_dataset_v1/REFED_FOUR_DATASET_REPORT.pptx),
[PDF](../docs/report/20261013_refed_four_dataset_v1/REFED_FOUR_DATASET_REPORT.pdf)
and [bitmap figure atlas](../docs/report/20261013_refed_four_dataset_v1/FIGURE_ATLAS.pdf)
are versioned communication exports. Keep their figure CSVs, LaTeX/PNG formula
sources, slide-to-evidence map, renderer snapshot and
[delivery checks](../docs/report/20261013_refed_four_dataset_v1/delivery_checks.json).
The report reads the final parameter
[summary](runs/physiology_semantic_tokenizer/shared_driver_parameter_stability/20261013_refed_v2/summary.json),
including the selected-sharing synthetic calibration and the preserved
summary-only software correction; it does not replace any run's fact source.

## Parameter stability and common interior — 2026-10-10

The [versioned contract](configs/physiology_semantic_tokenizer/shared_driver_parameter_stability_v1.yaml)
and [protocol](../docs/EXPERIMENT_PLAN.md#参数稳定性共同内点与拟合改进2026-10-10)
define the E1–E6 suite. The retained
[owning summary](runs/physiology_semantic_tokenizer/shared_driver_parameter_stability/20261010_v1/summary.json)
links the frozen metadata pairs, development coordinates/calibration, method
selection, measured and synthetic results, full profile nodes, and numerical
audits. `pair_metrics.csv` and `parameter_estimates.csv` retain the registered
denominators. Original fit files and the failed numerical audit are preserved;
the summary records the qualification exclusions without changing that evidence.

The versioned [Chinese PPT](../docs/report/20261010_parameter_stability_v2/PARAMETER_STABILITY.pptx)
and [PDF](../docs/report/20261010_parameter_stability_v2/PARAMETER_STABILITY.pdf)
retain PNG figures, slide provenance and export checks in Git. Renderer source
and numerical replay payloads remain at their original local paths. Retain terminal task
JSON, full profile nodes, original fitted trajectories for numerical replay,
cross-fit residuals, calibration inputs, source snapshots, supervisor logs and
software recovery records. The three report examples also retain prepared
targets so the delivered figures can be regenerated. Other prepared targets are
rebuildable caches and stay local; array-only tests do not require run artifacts.
The earlier presentation export remains local at its original versioned path.

## SSM output support and continuous states — 2026-10-10

The [contract](configs/physiology_semantic_tokenizer/ssm_output_support_v1.yaml)
and [protocol](../docs/EXPERIMENT_PLAN.md#ssm-输出支持范围连续状态与跨模态约束2026-10-10)
define output-function profiles, native continuous-record comparisons with
matched boundary priors, and paired-EEG controls. Read the
[Chinese technical report](../docs/report/20261010_ssm_output_support_v1.md)
alongside the [owning summary](runs/physiology_semantic_tokenizer/ssm_output_support/20261010_v1/summary.json)
and [verification](runs/physiology_semantic_tokenizer/ssm_output_support/20261010_v1/verification.json).
Retain the resolved contracts, metadata plan, training coordinates, source
snapshots, supervisor/resource records, terminal task JSON, comparison tables,
and fitted/profile arrays needed to audit decomposition closure, hidden scores
and alternative solutions. The initial power calibration remains intact; its
separately versioned [background refinement](runs/physiology_semantic_tokenizer/ssm_output_support/20261010_v1/power_calibration_v2/summary.json)
retains the empirical training bank, moment checks, terminal tasks and paired
results. `report_analysis_v1/` holds the report's derived tables and PNG figures.
The summaries, comparison tables and report assets remain in Git. The local
arrays include every standard full-observation measured fit for report/state
audits, the prespecified records across all fitted conditions, the numerical
failure, all output-profile vectors, and seed-zero synthetic examples. The
development prepared records needed to regenerate the empirical background
and the prespecified profile records are also retained. Other fitted arrays,
evaluation preparation caches, pilot
arrays and power-example arrays remain local; repeating the full numerical
array audit requires those local payloads or regenerating them from the frozen
sources and declared native datasets. Full terminal task records remain local;
retained metric/profile/comparison tables include unsuccessful outcomes.
No previous evidence package is replaced or deleted.

## EEG proxy sampling-rate comparison — 2026-10-10

The [versioned contract](configs/physiology_semantic_tokenizer/eeg_proxy_rate_v1.yaml)
and [protocol](../docs/EXPERIMENT_PLAN.md#eeg-功率代理采样率与实测重建2026-10-10)
define the native EEG rate comparison, fixed Hb target and driver-grid control.
The Git-retained package is
[`20261010_eeg_proxy_rate_v1`](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261010_eeg_proxy_rate_v1/summary.json):
`metrics.csv` and `paired_comparisons.csv` hold the per-fit and subject-block
comparisons; `preparation_summary.json` audits native 4 Hz replay;
`verification.json` checks arrays, metrics and the original baseline replay.
It includes the resolved contract, exact window/coordinate plan, source identity,
supervisor/resource summaries, synthetic checks, and the final PNG overview/examples
in `figures_v2/`. Full source snapshots, terminal fit JSON/NPZ files and prepared
proxy/target arrays remain local. The runtime lock and superseded
run-root PNG export remain local. Native-record regeneration and historical
baseline replay still require the explicitly referenced datasets and parent
evidence. No old parent evidence is changed. The common
4 Hz EEG compatibility score and each method's own-rate EEG fit are distinct
endpoints; the former is not an inverse log-power aggregation.

## Observation semantics — Git retention 2026-10-10

The observation-semantics evidence is retained in Git at
[`observation_semantics/20261009_v2`](runs/physiology_semantic_tokenizer/observation_semantics/20261009_v2/summary.json)
and its bounded
[`C/D refinement`](runs/physiology_semantic_tokenizer/observation_semantics/20261009_refinement_v1/summary.json).
Git keeps the resolved contracts, supervisor/source identities, metric and
comparison tables, and verification. Frozen source copies, per-unit result JSON,
fitted readouts, semantic-stability range/mask arrays and saved mechanism and
event/hardware example arrays remain local. The
[`Chinese PPT/PDF export`](../docs/report/20261009_observation_semantics_v3/observation_semantics_20261009.pptx)
and its adjacent `slide_sources.json`, validation and 23 source PNG figures trace
the report back to those owners. The superseded
[`pilot conclusion`](runs/physiology_semantic_tokenizer/observation_semantics/20261009_v1/pilot_conclusion.json)
and its contract/launch/provenance records are retained without changing their
bytes. Prepared native input NPZ caches, compiled caches, rendered page/contact
sheet previews and earlier presentation attempts remain local; full verification
and report regeneration require the prepared caches and the explicitly referenced
parent evidence. Current execution and interpretation are recorded only in the
research-state registry.

## Finite response and independent observations — 2026-10-03

The [strengthening contract](configs/physiology_semantic_tokenizer/ssm_strengthening_v1.yaml)
and [owning protocol](../docs/EXPERIMENT_PLAN.md#有限响应适配与独立观测约束2026-10-03)
define response selection, cross-fitted spatial residual readouts, mechanism
controls and the development factorial. Use the
[versioned evaluation summary](runs/physiology_semantic_tokenizer/ssm_strengthening/20261003_v3/summary.json),
[paired endpoints](runs/physiology_semantic_tokenizer/ssm_strengthening/20261003_v3/paired_hidden_metrics.csv),
[decision](runs/physiology_semantic_tokenizer/ssm_strengthening/20261003_v3/decision.json)
and [verification](runs/physiology_semantic_tokenizer/ssm_strengthening/20261003_v3/verification.json).
The [correction record](runs/physiology_semantic_tokenizer/ssm_strengthening/20261003_v3/correction.json)
explains why raw-observation ridge predictions must not inherit SSM fit failures.
This version reuses all other fitted results and their original arrays; it does
not represent another training campaign.

Keep the [original fit run](runs/physiology_semantic_tokenizer/ssm_strengthening/20261003_v2/run_manifest.json)
with its frozen sources, input hashes, training/selection identities, calibration
objects, terminal task records, decomposition/profile arrays, resource pilot and
supervisor logs. The v3 array paths depend explicitly on v2. Retain the
[prelaunch failure](runs/physiology_semantic_tokenizer/ssm_strengthening/20261003_v1/run_manifest.json)
and its validation/source record; that version launched no scientific fits.
Response curves, spatial maps, mechanism attribution, null comparisons,
confounding profiles and risk/coverage tables accompany the v3 summary.

The separately versioned [continuous-state contract](configs/physiology_semantic_tokenizer/ssm_state_continuity_v1.yaml)
has its own [summary](runs/physiology_semantic_tokenizer/ssm_strengthening/20261003_s3_v1/summary.json),
[state comparisons](runs/physiology_semantic_tokenizer/ssm_strengthening/20261003_s3_v1/state_continuity.csv),
[restricted profiles](runs/physiology_semantic_tokenizer/ssm_strengthening/20261003_s3_v1/confounding_profiles.csv)
and [verification](runs/physiology_semantic_tokenizer/ssm_strengthening/20261003_s3_v1/verification.json).
Retain its continuous truth/fit arrays, training scales, source identity,
validation and supervised launch. The phase-one decision's S3 field describes
that run's scope; this separate synthetic S3 run is indexed here and in the
registry. It uses future context for offline smoothing, with no continuous
measured-data confirmation. The reused public panel remains development evidence;
neither run authorizes fresh/protected evaluation or physical-teacher promotion.

## Response dynamics and continuous semantics — 2026-10-02 run

The [response contract](configs/physiology_semantic_tokenizer/semantic_response_discovery_v1.yaml)
and [owning protocol](../docs/EXPERIMENT_PLAN.md#响应动力学与连续语义原型2026-10-02)
define the EEG-only response comparisons, synthetic counterfactuals, independent
modality encoders and frozen public readouts. The
[terminal summary](runs/physiology_semantic_tokenizer/semantic_response_discovery/20261002_v1/summary.json)
and [verification](runs/physiology_semantic_tokenizer/semantic_response_discovery/20261002_v1/verification.json)
index execution and denominators. Retain the resolved contract, metadata split,
per-cell records, calibration choices, supervised launch/resource records, failed
training-resume logs, and immutable preparation/training/analysis source snapshots.

Use the [dataset-equal paired comparisons](runs/physiology_semantic_tokenizer/semantic_response_discovery/20261002_v1/dataset_equal_comparisons.csv)
and [primary null family](runs/physiology_semantic_tokenizer/semantic_response_discovery/20261002_v1/primary_null_specificity.csv)
for measured SSM endpoints. The
[synthetic counterfactual table](runs/physiology_semantic_tokenizer/semantic_response_discovery/20261002_v1/synthetic_counterfactual_response.csv)
preserves paired mechanism responses. The
[tokenizer summary](runs/physiology_semantic_tokenizer/semantic_response_discovery/20261002_v1/tokenizer/summary.json)
contains every fit, synthetic evaluation and public-probe record; the
[scenario/variant table](runs/physiology_semantic_tokenizer/semantic_response_discovery/20261002_v1/tokenizer/scenario_variant_seed_summary.csv)
keeps intervention and control separate and labels optimization seeds as repeats
of the same evaluation identities. Per-model `paired_changes.csv` retains false
and true semantic changes. Public-probe `records.csv`, `selection.json` and
`record.json` retain the common-context, O→O+S and equal-capacity comparisons.

The dated [detailed presentation](../docs/report/20261003_semantic_response_discovery_v1/SSM_SEMANTIC_RESPONSE_REPORT_v2.pptx)
and [bitmap-figure PDF](../docs/report/20261003_semantic_response_discovery_v1/SSM_SEMANTIC_RESPONSE_REPORT_v2.pdf)
connect the discussion, frozen design, aggregate results, native waveforms and
conditional component plots. The [export validation](../docs/report/20261003_semantic_response_discovery_v1/export_validation.json)
and per-slide source manifest accompany the communication export; the run records
remain the scientific evidence owner.

Keep selected encoder checkpoints for frozen representation reuse and probe
reproduction. Versioned `features/batch_v2` adds reversible training-gain
provenance without overwriting the earlier feature batches. Reconstructed units
refer to parent prepared coordinates, not raw native waveforms. This is exposed
public-cohort development evidence; synthetic recovery does not confer measured
physiological semantics, teacher qualification or VQ promotion.

## Regional spectral shared drivers — 2026-10-02

The [mode-driver contract](configs/physiology_semantic_tokenizer/shared_driver_modes_v1.yaml)
and [owning protocol](../docs/EXPERIMENT_PLAN.md#区域与谱模式共享驱动检验2026-10-02)
define fixed regional broadband/spectral coordinates, the training-selected
vascular readout, and equal-temporal-capacity reconstruction and hidden-feature
comparisons. The [terminal summary](runs/physiology_semantic_tokenizer/shared_driver_modes/20261002_v1/summary.json)
indexes the numerical evidence. Retain the resolved contract, separate pilot and
formal source snapshots, supervised launch/resource/completion records, fixed
window and calibration identities, all cell records including failures and
unavailable matched donors, and full-observation decomposition arrays.

Use the [common-success paired comparisons](runs/physiology_semantic_tokenizer/shared_driver_modes/20261002_v1/measured_paired.csv)
and [pairing nulls](runs/physiology_semantic_tokenizer/shared_driver_modes/20261002_v1/pairing_nulls.csv)
for gains; successful-arm marginal means are descriptive and can have different
denominators. [Synthetic recovery](runs/physiology_semantic_tokenizer/shared_driver_modes/20261002_v1/synthetic_summary.csv)
separates reference-centered modes, vascular input, and observation mismatch.
The [verification](runs/physiology_semantic_tokenizer/shared_driver_modes/20261002_v1/verification.json)
checks identities, failure denominators, numerical metrics, and decompositions.
The [Chinese bitmap-figure PDF](runs/physiology_semantic_tokenizer/shared_driver_modes/20261002_v1/report_v2/REPORT.pdf)
is a communication export with a retained renderer source and
[export validation](runs/physiology_semantic_tokenizer/shared_driver_modes/20261002_v1/report_v2/render_validation.json).
The Git review package retains the metric and comparison tables, calibration
identities, launch/configuration and verification records, and the reviewed PDF.
The [source identity map](runs/physiology_semantic_tokenizer/shared_driver_modes/20261002_v1/source_snapshot_identity_git_export_v1.json)
resolves each pilot/formal source file to its recorded Git base or an unchanged
retained snapshot file. Full prediction/state arrays, prepared signals and page
previews remain local; original cell metrics and failure denominators are in the
retained CSVs. Parent prepared arrays and historical results retain their original
identities.

## Structured-component attribution — 2026-10-02

The [four-group contract](configs/physiology_semantic_tokenizer/shared_driver_attribution_v1.yaml)
and [owning protocol](../docs/EXPERIMENT_PLAN.md#结构性成分归属与分级语义检验2026-10-02)
define the attribution audit, equal-capacity direction and independent-region
completion, known-truth counterfactuals, EOG anchor check, and finite synthetic
typed-token prototype. The
[terminal summary](runs/physiology_semantic_tokenizer/shared_driver_attribution/20261002_v1/summary.json)
indexes their numerical endpoint tables. Retain the resolved contract, original
fitting source snapshot, supervised launch/resource records, frozen calibration
identities, all task records and failures, decomposition arrays, prototype
selection evidence, and the separate post-run verification/report source snapshot.
The [verification](runs/physiology_semantic_tokenizer/shared_driver_attribution/20261002_v1/verification.json)
checks complete denominators, exact parent prediction replay, decomposition,
training/evaluation separation, spatial target exclusion and EOG source identity.
Spatial and null support are reported separately; original parent evidence stays
at its existing paths.

The [Chinese PPT](../docs/report/20261002_ssm_component_attribution_v3/SSM_COMPONENT_ATTRIBUTION.pptx)
and [bitmap-figure PDF](../docs/report/20261002_ssm_component_attribution_v3/SSM_COMPONENT_ATTRIBUTION.pdf)
are communication exports with per-slide sources and
[export validation](../docs/report/20261002_ssm_component_attribution_v3/export_validation.json).
Earlier exports retain their layout-revision evidence. Source semantics remain
unresolved; the synthetic continuous-token prototype does not establish measured
teacher, tokenizer or VQ qualification.

The Git review package retains the endpoint CSVs (including failed fits), plans,
stage manifests, training coordinates/calibration choices, prototype selection
records, software/evidence checks, supervised launch logs, and exact fitting and
report source snapshots. The
[source bundle](runs/physiology_semantic_tokenizer/shared_driver_attribution/20261002_v1/source_bundle_git_v1.tar.gz)
preserves the original snapshot, report sources, launch patch and request bytes;
extracting it in the run directory restores their recorded paths. The delivered PPT embeds its
figure bitmaps; the companion PDF and both exports' source/validation records
are tracked. Original task arrays, derived auxiliary signals, prototype weights,
generated training batches, and earlier presentation binaries remain local.
Earlier export validation records retain the layout failures. This selection
does not delete or rewrite the local experiment evidence. The
[commit checks](runs/physiology_semantic_tokenizer/shared_driver_attribution/20261002_v1/git_review_20261003_v1/verification_v2.json)
record tests and contract validation against an isolated staged checkout.

## Conditional teacher robustness — 2026-10-01

The [four-arm contract](configs/physiology_semantic_tokenizer/shared_driver_teacher_robustness_v1.yaml)
and [owning protocol](../docs/EXPERIMENT_PLAN.md#观测失配与驱动先验的四臂检验2026-10-01)
define the fixed-H0 observation/prior comparison. Retain the
[run summary](runs/physiology_semantic_tokenizer/shared_driver_teacher_robustness/20261001_v1/summary.json),
resolved configuration, source snapshot, supervised launch and resource records,
calibration identities, all task records (including numerical failures), paired
endpoint tables, and teacher sensitivity/decomposition sidecars. The
[verification](runs/physiology_semantic_tokenizer/shared_driver_teacher_robustness/20261001_v1/verification.json)
checks record completeness, training separation, wrong-subject identities and
prediction decomposition. The public parent arrays and frozen coordinates remain
at their original 2026-09-28 evidence paths.

The [PPT](../docs/report/20261001_ssm_teacher_robustness_v3/SSM_TEACHER_ROBUSTNESS.pptx)
and [companion PDF](../docs/report/20261001_ssm_teacher_robustness_v3/SSM_TEACHER_ROBUSTNESS.pdf)
are communication exports; per-slide sources and export validation accompany
them. Earlier v1/v2 exports retain their font/layout failure records and are not
the delivered version. These artifacts do not confer tokenizer or physiological
teacher qualification.

## Main-method evidence

### Fixed-structure physiology semantics — 2026-09-28

The [terminal summary](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260928_physiology_semantics_v1/summary.json)
owns this campaign's numerical conclusions. The requested
[Chinese presentation](../docs/report/20260928_ssm_physiology_semantics_v3/SSM_PHYSIOLOGY_SEMANTICS.pptx)
distinguishes matched synthetic recovery, conditional measured reconstruction,
parameter repeatability, hidden-feature completion and observation-source limits.
Its [executable contract](configs/physiology_semantic_tokenizer/shared_driver_physiology_semantics_v1.yaml)
keeps the existing dynamics and single driver without an independent slow common
component. Retain phase source snapshots, native QC and geometry exclusions,
training coordinates and splits, all parameter fits and failure denominators,
paired sharing comparisons, nulls, integration replays/refits and negative outcomes.

The [software verification](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260928_physiology_semantics_v1/verification.json)
and [presentation verification](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260928_physiology_semantics_v1/presentation_verification_v3.json)
record distinct checks. Preserve the interrupted hierarchy launch, failed technical
attempts, aggregation corrections, and earlier presentation exports with their
revision evidence. Presentation v3 is the reviewed delivery; LibreOffice PDF
previews are internal layout checks, not an additional technical report.

The Git review package retains the existing summaries, comparison tables,
completed and interrupted phase records, analysis corrections, software checks,
and reviewed presentation at their original paths. Start with the terminal
summary above, then follow these evidence routes:

| Review question | Retained evidence |
| --- | --- |
| Matched synthetic recovery and observation mismatch | [State recovery](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260928_physiology_semantics_v1/synthetic_state_recovery.csv), [stress and hierarchy summary](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260928_physiology_semantics_v1/synthetic_diagnostics_summary.json) |
| Reconstruction and paired parameter-sharing comparisons | [Common-window full denominators](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260928_physiology_semantics_v1/reconstruction_common_later_windows.csv), [paired comparisons](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260928_physiology_semantics_v1/sharing_paired_comparisons.csv), [regional and QC summary](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260928_physiology_semantics_v1/reconstruction_summary.json) |
| Individual-parameter stability and failed fits | [Training parameters](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260928_physiology_semantics_v1/training_parameters.csv), [repeat pairs](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260928_physiology_semantics_v1/repeatability_pairs.csv), [task-stratified ICC](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260928_physiology_semantics_v1/repeatability_icc.csv) |
| Missing-feature completion and pairing nulls | [Completion summary](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260928_physiology_semantics_v1/completion_summary.csv), [null comparisons](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260928_physiology_semantics_v1/completion_null_comparisons.csv) |
| Integration precision | [Full-observation and masked replay summary](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260928_physiology_semantics_v1/integration_audit_summary.json) |
| Exact source and environment used by each phase | [Frozen source identity](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260928_physiology_semantics_v1/source_snapshot_identity_git_export_v1.json), [environment](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260928_physiology_semantics_v1/environment_snapshot.json), [resolved configuration](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260928_physiology_semantics_v1/resolved_config.yaml) |

The source identity maps each phase's recorded file set to the existing Git
commit or a retained differing source version. Identical differing versions are
kept once at an original snapshot path; the map gives the replacement path for
each phase. This is provenance for the dated experiment, not an active launcher
or a new scientific result. The original evidence bytes and verdicts are unchanged.
Native/derived arrays, caches, complete reconstruction/prediction tables and
earlier presentation binaries remain local. Figure bitmaps are embedded in the
tracked presentation. Historical-focus references to earlier runs remain local
where their separately indexed evidence has not been released.

### Native Hb direction prevalence — 2026-09-28

The [completed census](runs/physiology_semantic_tokenizer/data_quality_audit/20260928_hbo_hbr_prevalence_v1/manifest.json)
retains native/released Hb pair statistics, record provenance, subject summaries,
the executable contract, source snapshots and supervised launch logs. The
[report](runs/physiology_semantic_tokenizer/data_quality_audit/20260928_hbo_hbr_prevalence_v1/report_v3/REPORT.pdf)
explains the physiology, processing sensitivity, subject/channel variation and
limits of the retained-model association. Its main numerical source is
[summary.csv](runs/physiology_semantic_tokenizer/data_quality_audit/20260928_hbo_hbr_prevalence_v1/summary.csv).
Only `model_cases_v2.csv` / `model_association_v2.csv` are valid auxiliary model
tables; the [revision record](runs/physiology_semantic_tokenizer/data_quality_audit/20260928_hbo_hbr_prevalence_v1/analysis_revision_v2.json)
preserves the correction of synthetic cells mistakenly included in the first
auxiliary aggregation. Native census statistics were unaffected. Earlier failed
launch/export evidence stays retained; report v3 is the reviewed delivery.

Shared-driver results using the retained V3 optical motion branch remain dated
fits to those processed targets. The [same-window motion audit](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260926_optical_motion_audit_v1/report_v1/REPORT.pdf)
identifies algorithm-induced slow drift; those scores cannot establish recovered
physiology. The optical observation contrast retains separate targets and scales.

### Reconstruction and measurement diagnostics

| Stage | Retained authority / artifact | Why it remains |
| --- | --- | --- |
| Shared nonlinear gain and driver-amplitude prior | [Manifest](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260926_gain_prior_v1/manifest.json), [summary](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260926_gain_prior_v1/summary.json), [Chinese report](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260926_gain_prior_v1/report_v1/REPORT.md), [bitmap PDF](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260926_gain_prior_v1/report_v1/REPORT.pdf), [contract](configs/physiology_semantic_tokenizer/shared_driver_gain_prior_v1.yaml) | Preserve frozen source, supervised launches, synthetic truth, all shared-parameter starts, training failures and validation denominators, four-arm paired comparisons, state excursions and visual checks. Signal-SD ridge bias, optimization-budget limits and changing Hb locations prevent a physiological subject-parameter claim. |
| Shared-gain optimization-budget warm restart | [Manifest](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260926_gain_prior_budget_v1/manifest.json), [summary](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260926_gain_prior_budget_v1/summary.json), [Chinese report](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260926_gain_prior_budget_v1/report_v1/REPORT.md), [bitmap PDF](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260926_gain_prior_budget_v1/report_v1/REPORT.pdf), [contract](configs/physiology_semantic_tokenizer/shared_driver_gain_prior_budget_v1.yaml) | Preserve parent lineage, frozen source, supervised launches, objective-continuity checks, optimization traces and call accounting, all failed starts, and paired identity transitions. Inherited synthetic evidence is not an independent replication; added validation coverage does not improve previously successful predictions or establish physiological parameter validity. |
| Optical motion processing audit | [Summary](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260926_optical_motion_audit_v1/measured_summary.json), [independent analysis](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260926_optical_motion_audit_v1/analysis/independent_analysis.json), [bitmap PDF](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260926_optical_motion_audit_v1/report_v1/REPORT.pdf), [contract](configs/physiology_semantic_tokenizer/shared_driver_optical_motion_audit_v1.yaml) | Preserve all 72 input identities, source provenance, 216 reproduction checks, all three pipeline traces, synthetic trend controls and fixed-identity figures. Algorithm intervention explains the retained slow-decline component; neither no-motion nor MNE is physiological truth. Units remain relative Hb. |
| Conditional optical observation map and shared gain | [Manifest](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260926_conditional_optical_gain_v1/manifest.json), [pilot](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260926_conditional_optical_gain_pilot_v1/manifest.json), [synthetic bitmap report](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260926_conditional_optical_gain_v1/report_synthetic_v3/REPORT.pdf), [full report](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260926_conditional_optical_gain_v1/report_v1/REPORT.pdf), [all-curve atlas](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260926_conditional_optical_gain_v1/report_v1/FULL_CURVE_ATLAS.pdf), [independent audit](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260926_conditional_optical_gain_v1/preparation_audit/final_verification.json), [contract](configs/physiology_semantic_tokenizer/shared_driver_conditional_optical_gain_v1.yaml) | Preserve exact within-pipeline parent targets and training SD, inherited baseline failures, new paired synthetic truth, engineering gain-recovery screen, actual beta/reference/relative gain, state/driver errors and conditional calibration assumptions. Low reconstruction error alone does not validate latent trajectory recovery. |
| Paired same-objective solver step control | [Manifest](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260928_conditional_step_control_panel_v2/manifest.json), [pilot](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260928_conditional_step_control_pilot_v2/manifest.json), [contract](configs/physiology_semantic_tokenizer/shared_driver_conditional_step_control_v2.yaml), [audit](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260928_conditional_step_control_panel_v2/report_v1/audit.json), [bitmap report](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260928_conditional_step_control_panel_v2/report_v1/REPORT.pdf), [PPT](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260928_conditional_step_control_panel_v2/report_v1/SOLVER_RESULTS.pptx) | Retain both fresh arms, historical failures, exact prepared/training target and SD identities, all start traces and convergence reasons, CPU/wall timing, forward budgets, integration checks, source snapshot and supervisor/resource records. Training numerics only; no validation or physiology qualification. |
| Hb waveform mechanism and extra volume loading diagnostics | [Mechanism run](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260928_waveform_diagnostic_v1/manifest.json), [volume loading run](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260928_waveform_volume_fraction_v1/manifest.json), [bitmap report](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260928_waveform_diagnostic_v1/report_v2/REPORT.pdf), [waveform figure](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260928_waveform_diagnostic_v1/report_v2/figures/waveform_mechanisms.png), [numerical failure recheck](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260928_waveform_diagnostic_v1/integration_failure_recheck_v1/summary.json) | Preserve the named difficult identity, exact parent targets and training SD, training-only parameter/loading selection, equal-dimension mechanism contrasts, original failed outcomes and versioned failure detail. Added-component reconstruction does not establish independent prediction or a unique physiological source. |
| Lower-bound tau versus driver-curvature diagnostic | [Run](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261010_tau_curvature_v1/manifest.json), [owning summary](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261010_tau_curvature_v1/summary.json), [paired metrics](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261010_tau_curvature_v1/metrics.csv), [waveforms](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261010_tau_curvature_v1/figures_v4/focus_waveforms.png), [all controls](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261010_tau_curvature_v1/figures_v4/constraint_comparison.png), [contract](configs/physiology_semantic_tokenizer/shared_driver_tau_curvature_v1.yaml) | Exact public MNE TDDR subject_01 fold-3 validation evidence; preserve fixed-target tau/curvature contrasts, EEG/flow/initial-prior controls, synthetic checks, failed iterations and linear out-of-domain screens. Git retains the linked conclusions, compact resource/audit records and reading figures. Full terminal JSON/NPZ, source snapshots, logs and the six original parent files required by this reader (manifest, config, named preparation metadata, training selection, cell result and trajectories) remain in the local replay archive, together with earlier figure exports and the runtime lock. Full-window conditional reconstruction in one subject does not establish physiological truth or population generalization. |
| Optical observation reconstruction contrast | [Manifest](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260926_fixed_roi_optical_v1/manifest.json), [bitmap report](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260926_fixed_roi_optical_v1/report_v1/REPORT.pdf), [all curves](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260926_fixed_roi_optical_v1/report_v1/FULL_CURVE_ATLAS.pdf), [synthetic optical controls](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260926_fixed_roi_optical_v1/optical_controls/results.json), [contract](configs/physiology_semantic_tokenizer/shared_driver_fixed_roi_optical_v1.yaml) | Preserve both pipelines and all identities, training-only Hb scales, unchanged EEG, complete new measured failures, exact nonindependent synthetic inheritance, parameter/state diagnostics, and known-response loss controls. Different targets and SDs do not support a same-task NRMSE ranking. |
| Initial total-Hb / volume constraint | [Manifest](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260926_fixed_roi_initial_v1/manifest.json), [synthetic bitmap PDF](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260926_fixed_roi_initial_v1/synthetic_report_v1/REPORT.pdf), [pilot](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260926_fixed_roi_initial_pilot_v1/manifest.json), [contract](configs/physiology_semantic_tokenizer/shared_driver_fixed_roi_initial_v1.yaml) | Preserve frozen source, all fresh paired synthetic initial-ratio conditions, reduced-coordinate initialization, parameter/state recovery, and resource evidence. The planned old-target measured phase was not executed after the optical artifact finding. The equality is a model restriction, not an observed baseline or physiological normal-range assertion. |
| Fixed ROI log-flow sensitivity | [Manifest](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260926_fixed_roi_flow_v1/manifest.json), [full report](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260926_fixed_roi_flow_v1/report_v2/REPORT.md), [bitmap PDF](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260926_fixed_roi_flow_v1/report_v2/REPORT.pdf), [all 72 curves](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260926_fixed_roi_flow_v1/report_v2/FULL_CURVE_ATLAS.pdf), [contract](configs/physiology_semantic_tokenizer/shared_driver_fixed_roi_flow_v1.yaml) | Preserve immutable pilot/formal source snapshots, exact parent prepared and baseline inheritance including failures, distinct new/inherited denominators, all weight arms, tau/driver/flow recovery, and the stationary baseline null check. Flow weights are engineering anchors, not empirical physiological ranges; inherited evidence is not an independent replication. |
| Fixed Hb location and shared nonlinear tau | [Manifest](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260926_fixed_roi_tau_v1/manifest.json), [summary](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260926_fixed_roi_tau_v1/summary.json), [Chinese report](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260926_fixed_roi_tau_v1/report_v3/REPORT.md), [bitmap PDF](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260926_fixed_roi_tau_v1/report_v3/REPORT.pdf), [contract](configs/physiology_semantic_tokenizer/shared_driver_fixed_roi_tau_v1.yaml) | Preserve frozen source, supervised pilot and phase launches, fixed-AF7Fp1 preparation with unchanged EEG, paired synthetic truth, every training start and validation identity, and tau information/state diagnostics. Historical changing-channel scores are not same-target paired baselines; the montage and amplitude gauge are not physiological calibration. |
| Constrained nonlinear shared-driver reconstruction | [Manifest](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260926_nonlinear_fit_v1/manifest.json), [summary](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260926_nonlinear_fit_v1/summary.json), [Chinese report](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260926_nonlinear_fit_v1/report_v3/REPORT.md), [bitmap PDF](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260926_nonlinear_fit_v1/report_v3/REPORT.pdf), [contract](configs/physiology_semantic_tokenizer/shared_driver_nonlinear_fit_v1.yaml) | Preserve frozen source, launch and resource records, both phases, every start/failure, same-identity comparisons, observation-map metadata and state excursions. Retain the earlier report export. Low full-observation error is conditional on convergence and does not qualify hidden recovery or physiological parameters. |
| Original nonlinear dynamics with frozen shared driver | [Manifest](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260926_nonlinear_replay_v1/manifest.json), [summary](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260926_nonlinear_replay_v1/summary.json), [Chinese report](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260926_nonlinear_replay_v1/report_v2/REPORT.md), [bitmap PDF](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260926_nonlinear_replay_v1/report_v2/REPORT.pdf), [contract](configs/physiology_semantic_tokenizer/shared_driver_nonlinear_replay_v1.yaml) | Preserve exact parent linear fits, frozen-driver nonlinear trajectories, both integration resolutions, complete domain-failure denominator and same-success-subset comparisons. This is deterministic replay, not nonlinear refitting or parameter qualification. |
| Shared-driver reconstruction and physiological-parameter freedom | [Manifest](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260926_linear_screen_v1/manifest.json), [summary](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260926_linear_screen_v1/summary.json), [Chinese report](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260926_linear_screen_v1/report_v2/REPORT.md), [bitmap PDF](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20260926_linear_screen_v1/report_v2/REPORT.pdf), [contract](configs/physiology_semantic_tokenizer/shared_driver_reconstruction_v1.yaml) | Preserve frozen measurement folds/scales, synthetic truth, tau profiles, single-driver trajectories, unconstrained numerical residual diagnostics, state-domain failures and SVD rank sensitivity. Low linear Hb residual is not nonlinear physiology or teacher qualification. |
| Multi-band and geometry structural screen | [Corrected report, 2026-09-18](runs/physiology_semantic_tokenizer/ssm_overnight/20260917_band_geometry_v2/analysis_20260918_v2/REPORT.md), [corrected PDF](runs/physiology_semantic_tokenizer/ssm_overnight/20260917_band_geometry_v2/analysis_20260918_v2/REPORT.pdf), [annotated analysis](runs/physiology_semantic_tokenizer/ssm_overnight/20260917_band_geometry_v2/analysis_20260918_v2/analysis.json). [2026-09-18 geometry selection correction audit](runs/physiology_semantic_tokenizer/ssm_overnight/20260917_band_geometry_v2/geometry_selection_audit_20260918_v1.json); the original report's geometry-selection interpretation is withdrawn pending corrected predictions. [Chinese report](runs/physiology_semantic_tokenizer/ssm_overnight/20260917_band_geometry_v2/analysis_20260917_v1/REPORT.md), [PDF](runs/physiology_semantic_tokenizer/ssm_overnight/20260917_band_geometry_v2/analysis_20260917_v1/REPORT.pdf), [analysis tables](runs/physiology_semantic_tokenizer/ssm_overnight/20260917_band_geometry_v2/analysis_20260917_v1/analysis.json), [main summary](runs/physiology_semantic_tokenizer/ssm_overnight/20260917_band_geometry_v2/summary.json), [template noise correction](runs/physiology_semantic_tokenizer/ssm_overnight/20260917_band_geometry_template_correction_v1/summary.json), [retained preparation failure](runs/physiology_semantic_tokenizer/ssm_overnight/20260917_band_geometry_v1/manifest.json), [contract](configs/physiology_semantic_tokenizer/ssm_band_geometry_v1.yaml) | Paired local scalar/multichannel, merged/split bands and true/permuted geometry; preserve independent synthetic panels, complete measured identity denominators, same-feature linear controls and numerical/domain failures. Corrected template controls explicitly link to retained originals; primary endpoints unchanged. No structure promotion or teacher qualification. Generated evidence remains local. |
| Independent observation information and nonlinear counterfactuals | [Run manifest](runs/physiology_semantic_tokenizer/data_quality_audit/20260918_hbo_hbr_calibration_v1/manifest.json), [record calibration table](runs/physiology_semantic_tokenizer/data_quality_audit/20260918_hbo_hbr_calibration_v1/calibration_information.csv), [launch and resume](runs/physiology_semantic_tokenizer/data_quality_audit/20260918_hbo_hbr_calibration_v1/launch.json), [pilot evidence](runs/physiology_semantic_tokenizer/data_quality_audit/20260918_hbo_hbr_calibration_pilot_v1/summary.json), [pilot export recovery](runs/physiology_semantic_tokenizer/data_quality_audit/20260918_hbo_hbr_calibration_pilot_v1/export_recovery.json), [contract](configs/physiology_semantic_tokenizer/hbo_hbr_calibration_v1.yaml) | Retain metadata provenance, immutable source snapshot, independent synthetic calibration identities, paired physiology/observation counterfactuals, per-panel fits, approximate coverage and complete failure denominators. Conditional deterministic recovery only; no measured calibration or teacher qualification follows automatically. |
| Calibration attribution and oracle localization | [Full Chinese report](runs/physiology_semantic_tokenizer/data_quality_audit/20260924_hbo_hbr_calibration_v2/report_v3/REPORT.md), [PDF](runs/physiology_semantic_tokenizer/data_quality_audit/20260924_hbo_hbr_calibration_v2/report_v3/REPORT.pdf), [bitmap figure atlas](runs/physiology_semantic_tokenizer/data_quality_audit/20260924_hbo_hbr_calibration_v2/report_v3/FIGURES.pdf), [analysis](runs/physiology_semantic_tokenizer/data_quality_audit/20260924_hbo_hbr_calibration_v2/report_v3/analysis.json), [actual source audit](runs/physiology_semantic_tokenizer/data_quality_audit/20260924_hbo_hbr_calibration_v2/source_audit.json), [contract](configs/physiology_semantic_tokenizer/hbo_hbr_calibration_v2.yaml) | Retain paired factorials, complete failure denominators, common-center continuous support, projected information, profile resolution and basin checks as separate immutable runs, source snapshots, actual-file identities and all report exports. Synthetic recovery remains conditional; missing independent measured constraints keep calibrated C/D unexecuted. |
| New-measurement A–E retest | [Chinese report](runs/physiology_semantic_tokenizer/ssm_overnight/20260917_measurement_retest_v1/analysis_20260917_v1/REPORT.md), [PDF](runs/physiology_semantic_tokenizer/ssm_overnight/20260917_measurement_retest_v1/analysis_20260917_v1/REPORT.pdf), [analysis tables](runs/physiology_semantic_tokenizer/ssm_overnight/20260917_measurement_retest_v1/analysis_20260917_v1/analysis.json), [summary](runs/physiology_semantic_tokenizer/ssm_overnight/20260917_measurement_retest_v1/summary.json), [aggregation recovery](runs/physiology_semantic_tokenizer/ssm_overnight/20260917_measurement_retest_v1/aggregation_recovery.json), [contract](configs/physiology_semantic_tokenizer/ssm_measurement_retest_v1.yaml) | Fixed W, explicit relative Hb loading, chromophore attribution, W curves and bidirectional controls. Preserve the complete task denominator, numerical/physical failures and conditional nonexecution of gain/Q; no teacher qualification. Generated evidence remains local. |
| Measurement alignment revision | [Detailed Chinese alignment report](runs/physiology_semantic_tokenizer/data_quality_audit/20260916_dataset_alignment_report_v2/REPORT.md), [PDF](runs/physiology_semantic_tokenizer/data_quality_audit/20260916_dataset_alignment_report_v2/REPORT.pdf), [self-contained HTML](runs/physiology_semantic_tokenizer/data_quality_audit/20260916_dataset_alignment_report_v2/REPORT.html), [bitmap figure atlas](runs/physiology_semantic_tokenizer/data_quality_audit/20260916_dataset_alignment_report_v2/FIGURES.pdf), [Execution and fixed-denominator summary](runs/physiology_semantic_tokenizer/ssm_overnight/20260916_measurement_alignment_v3/summary.json), [generated report](runs/physiology_semantic_tokenizer/ssm_overnight/20260916_measurement_alignment_v3/OVERNIGHT_REPORT.md), [contract](configs/physiology_semantic_tokenizer/ssm_measurement_alignment_v3.yaml), [public loader smoke](runs/physiology_semantic_tokenizer/data_quality_audit/20260916_dataset_alignment_v3/public_loader_smoke.json), [independent MBLL check](runs/physiology_semantic_tokenizer/data_quality_audit/20260916_dataset_alignment_v3/mbll_independent_check.json), [Visual CH6 audit](runs/physiology_semantic_tokenizer/data_quality_audit/20260916_dataset_alignment_v3/visual_ch6_quality.json) | Versioned unit/precision/support repair; retain source snapshot, task identities, original-input manifests, numerical/physical failures and first failed public join smoke. These interfaces do not grant teacher or tokenizer qualification. All generated payload remains local. |
| Four-dataset scaling audit and bounded SSM diagnostic | [Chinese report](runs/physiology_semantic_tokenizer/data_quality_audit/20260915_dataset_scaling_report_v1/REPORT.md), [PDF](runs/physiology_semantic_tokenizer/data_quality_audit/20260915_dataset_scaling_report_v1/REPORT.pdf), [self-contained HTML](runs/physiology_semantic_tokenizer/data_quality_audit/20260915_dataset_scaling_report_v1/REPORT.html), [summary](runs/physiology_semantic_tokenizer/data_quality_audit/20260915_dataset_scaling_report_v1/report_summary.json), [contract](configs/physiology_semantic_tokenizer/dataset_scaling_report_v1.yaml) | Actual raw/current amplitude and Hb-pair ratio audit, known-truth scaling controls, and fixed-fold pointwise measured sensitivity; distinct from v3 temporal qualification and tokenizer training. Generated report/evidence package remains local. |
| Training-frozen observation gain and real Hb prediction | [Report](runs/physiology_semantic_tokenizer/data_quality_audit/20260924_hbo_hbr_predictive_separation_v1/REPORT.md), [manifest](runs/physiology_semantic_tokenizer/data_quality_audit/20260924_hbo_hbr_predictive_separation_v1/manifest.json), [contract](configs/physiology_semantic_tokenizer/hbo_hbr_predictive_separation_v1.yaml) | Retain blocked identities, synthetic controls, frozen training gains and physiology, hidden-HbR per-window errors, supervisor and source snapshots. Reference-anchored gain is not independent calibration; no C/D or teacher qualification. |
| Hb observation-layer and metric separation | [Report](runs/physiology_semantic_tokenizer/data_quality_audit/20260918_hbo_hbr_observation_v1/REPORT.md), [manifest](runs/physiology_semantic_tokenizer/data_quality_audit/20260918_hbo_hbr_observation_v1/manifest.json), [contract](configs/physiology_semantic_tokenizer/hbo_hbr_observation_v1.yaml) | Retain shared-gain profiles, paired metric/repair costs, exact gain aliases, synthetic independent-noise calibration and total-whitening negative control. Conditional effective-parameter recovery does not establish unique measured physiology or qualify the six-state model. |
| Hb-pair dynamic constraints and shared parameter adaptation | [Fixed-parameter dynamics](runs/physiology_semantic_tokenizer/data_quality_audit/20260918_hbo_hbr_dynamics_v1/REPORT.md), [term decomposition](runs/physiology_semantic_tokenizer/data_quality_audit/20260918_hbo_hbr_terms_v1/REPORT.md), [adaptation report with smooth-repair sensitivity](runs/physiology_semantic_tokenizer/data_quality_audit/20260918_hbo_hbr_adaptation_v1/REPORT_v2.md), [adaptation manifest](runs/physiology_semantic_tokenizer/data_quality_audit/20260918_hbo_hbr_adaptation_v1/manifest.json), [adaptation contract](configs/physiology_semantic_tokenizer/hbo_hbr_adaptation_v1.yaml), [boundary-mechanism report](runs/physiology_semantic_tokenizer/data_quality_audit/20260918_hbo_hbr_boundary_v1/REPORT.md), [boundary manifest](runs/physiology_semantic_tokenizer/data_quality_audit/20260918_hbo_hbr_boundary_v1/manifest.json), [boundary contract](configs/physiology_semantic_tokenizer/hbo_hbr_boundary_v1.yaml) | Retain window/split identities, heldout metrics, parameter equivalence and bounds, conditional corrections, profiles, synthetic perturbation controls and source snapshots. Original discrete projections and v1 exports remain evidence; smooth v2 export identifies quadrature artifacts. Descriptive necessary-constraint diagnostics, not a complete stochastic-model rejection or unique physiological attribution. |
| SSM observation-contract v3 diagnostics | [Chinese visual report](runs/physiology_semantic_tokenizer/ssm_overnight/20260911_observation_contract_v3_continuation_v1/analysis_20260911_v2/REPORT.md), [PDF](runs/physiology_semantic_tokenizer/ssm_overnight/20260911_observation_contract_v3_continuation_v1/analysis_20260911_v2/REPORT.pdf), HTML export (local), [summary](runs/physiology_semantic_tokenizer/ssm_overnight/20260911_observation_contract_v3_continuation_v1/summary.json), [continuation identity](runs/physiology_semantic_tokenizer/ssm_overnight/20260911_observation_contract_v3_continuation_v1/continuation.json), [contract](configs/physiology_semantic_tokenizer/ssm_overnight_v3.yaml) | Temporal mean/covariance ablations, independent gain/Q panels, measured failures and technical continuation; synthetic recovery evidence does not establish measured teacher qualification |
| SSM overnight N1–N7 diagnostics | [Chinese visual report](runs/physiology_semantic_tokenizer/ssm_overnight/20260910_overnight_n7_v1/analysis_20260910_v2/REPORT.md), [full PDF](runs/physiology_semantic_tokenizer/ssm_overnight/20260910_overnight_n7_v1/analysis_20260910_v2/REPORT.pdf), HTML export (local), [vector figure atlas](runs/physiology_semantic_tokenizer/ssm_overnight/20260910_overnight_n7_v1/analysis_20260910_v2/FIGURES.pdf), [contract](configs/physiology_semantic_tokenizer/ssm_overnight_v2.yaml) | Complete task denominators, failure evidence, synthetic/measurement boundaries and G/W ablations; exploratory evidence without teacher qualification |
| SSM overnight N1–N6 predecessor | [retained automatic report](runs/physiology_semantic_tokenizer/ssm_overnight/20260909_overnight_v2_verified/OVERNIGHT_REPORT.md), [manifest](runs/physiology_semantic_tokenizer/ssm_overnight/20260909_overnight_v2_verified/manifest.json), [contract](configs/physiology_semantic_tokenizer/ssm_overnight_v1.yaml) | Original evidence and numerical comparison source for the N7 extension; repeated inputs/seeds are not independent replications |
| Step5 flow-domain and mask-specific observation repair | [`20260909_observation_repair_v2_verified/summary.md`](runs/physiology_semantic_tokenizer/step5/20260909_observation_repair_v2_verified/summary.md), [update histories and drift roots](runs/physiology_semantic_tokenizer/step5/20260909_observation_repair_v2_verified/replay.json), [contract](configs/physiology_semantic_tokenizer/step5_observation_repair_v2.yaml) | matrix-exponential drift-domain classification and visible-only interpolation operators; synthetic full/center/whole-modality comparison; nonlinear temporal qualification remains a prerequisite to a new measured comparison |
| Step5 observation contract repair and regression (retained v1) | [`20260908_observation_repair_v1/summary.md`](runs/physiology_semantic_tokenizer/step5/20260908_observation_repair_v1/summary.md), [numerical compatibility and refined replay](runs/physiology_semantic_tokenizer/step5/20260908_observation_repair_v1/verification_review.json), [contract](configs/physiology_semantic_tokenizer/step5_observation_repair_v1.yaml) | log-domain extraction repair, known-scale invariance on reused and independent synthetic inputs, explicitly approximate temporal reference, identical-input failure continuation and same-fold fixed SSM/linear control; numerical corrections work, measured teacher remains unqualified |
| Step5 observation adaptation diagnostic | [`20260908_observation_diagnostic_v1/summary.md`](runs/physiology_semantic_tokenizer/step5/20260908_observation_diagnostic_v1/summary.md), [numerical review](runs/physiology_semantic_tokenizer/step5/20260908_observation_diagnostic_v1/diagnostic_review.json), [contract](configs/physiology_semantic_tokenizer/step5_observation_diagnostic_v1.yaml) | controlled preprocessing bridge, original-training-only modality curves/residuals, nested-CV lag control and retained saturation failures; exploratory, no teacher admission |

### E0–E2 and R-series qualification evidence

| Stage | Retained authority / artifact | Why it remains |
| --- | --- | --- |
| E0 final teacher revalidation (stopped) | [`20260723_adaptive_teacher_e0_v3_line_clean_v4_revalidation_v1`](runs/physiology_semantic_tokenizer/e0_teacher_validity/20260723_adaptive_teacher_e0_v3_line_clean_v4_revalidation_v1/summary.md) | retained development teacher surface and claim boundary |
| E1 K128 health (stopped) | [`20260722_e1_health_coupling_visual_report_v1`](runs/physiology_semantic_tokenizer/e1_quantizer_correctness/20260722_e1_health_coupling_visual_report_v1/summary.json) and retained multi-seed summaries | software/occupancy reference |
| E2 weight calibration (stopped) | [`20260723_e2_v4_training_gradient_weight_calibration_v1`](runs/physiology_semantic_tokenizer/e2_weight_calibration/20260723_e2_v4_training_gradient_weight_calibration_v1/analysis/summary.md) | explains frozen semantic-objective scale |
| E2 final decision (stopped) | [`20260723_e2_v4_semantic_objective_suite_v1/decision`](runs/physiology_semantic_tokenizer/e2_semantic_objectives/20260723_e2_v4_semantic_objective_suite_v1/decision/summary.md) | no semantic row admitted; T0 retained |
| R0-P (stopped) | [`20260728_r1p_raw_lag_formal_v1`](runs/physiology_semantic_tokenizer/r0p_raw_lag_baseline/20260728_r1p_raw_lag_formal_v1/summary.json) | registered raw-lag negative result |
| R1-D (stopped) | [`20260728_e0_v3_reanalysis_v1`](runs/physiology_semantic_tokenizer/r1d_teacher_geometry/20260728_e0_v3_reanalysis_v1/summary.json) | exploratory correction geometry |
| R1-P structure (stopped) | [`20260728_r1p_bundle_qualification_structure_v2`](runs/physiology_semantic_tokenizer/r1p_structural_audit/20260728_r1p_bundle_qualification_structure_v2/AUDIT.md) | confirms formal bundle integrity |
| R1-P formal panel (stopped) | [`20260728_r1p_population_frozen_formal_v3`](runs/physiology_semantic_tokenizer/r1p_teacher_qualification/20260728_r1p_population_frozen_formal_v3/panel_summary.json) | G2 failure and final qualification decision |
| R1-P post-formal (stopped) | [`20260728_r1p_formal_v3_postformal_v1`](runs/physiology_semantic_tokenizer/r1p_cross_session_hemodynamic_adaptation/20260728_r1p_formal_v3_postformal_v1/summary.json) | failure interpretation without gate revision |
| D1B (abandoned) | [`20260728_d1b_train_only_grid_v1`](runs/physiology_semantic_tokenizer/r1p_d1b_train_only_hyperparameter_seal/20260728_d1b_train_only_grid_v1/summary.json) | incomplete train-only evidence; validation remained undetermined and the lane is not continued |
| R2-D formal (stopped) | [`20260728_r2d_cj_seed20260728_formal_v1`](runs/physiology_semantic_tokenizer/r2_continuous_observability/20260728_r2d_cj_seed20260728_formal_v1/summary.json) | bilateral observability failure |
| R2-D statistical audit (stopped) | [`20260728_r1d_cj_seed20260728_v2_stat_audit`](runs/physiology_semantic_tokenizer/r2_continuous_observability_analysis/20260728_r1d_cj_seed20260728_v2_stat_audit/diagnostic_summary.json) | uncertainty and diagnostic reference |

### T3 identifiability and Step5 inference

| Stage | Retained authority / artifact | Why it remains |
| --- | --- | --- |
| T3 Step 2 identifiability (complete exploratory negative) | [`detailed report`](../docs/analysis/20260902_T3_IDENTIFIABILITY_STEP2_REPORT.md) and local [`v3 summary`](runs/physiology_semantic_tokenizer/t3_identifiability/20260902_step2_identifiability_v3/summary.md) | fit-only beta/kappa/tau practical-identifiability endpoint unsupported; no qualification or promotion |
| T3 Step 3 three-session LOSO (complete exploratory negative) | [`detailed report`](../docs/analysis/20260902_T3_MULTISESSION_LOSO_STEP3_REPORT.md) and local [`v2 summary`](runs/physiology_semantic_tokenizer/t3_multisession_loso/20260902_step3_multisession_loso_v2/summary.md) | fit-only effective-kappa candidate worsened held-out recovery NLL versus fixed M0; parameter screen failed; no trait, qualification, or promotion claim |
| T3c Step 4 hierarchical admission (complete blocked gate) | [`detailed report`](../docs/analysis/20260903_T3C_HIERARCHICAL_STEP4_ADMISSION_REPORT.md) and local [`v3 summary`](runs/physiology_semantic_tokenizer/t3c_hierarchical_composite_admission/20260903_step4_admission_v3/summary.md) | array-free admission found 6/8 prerequisites unmet; measured partial pooling not started; no trait, qualification, or promotion claim |
| T3c Step 4 composite synthetic T-P2 (complete negative) | [`detailed report`](../docs/analysis/20260903_T3C_COMPOSITE_SYNTHETIC_TP2_REPORT.md) and local [`v1 summary`](runs/physiology_semantic_tokenizer/t3c_composite_synthetic_t2/20260903_step4_composite_t2_v1/summary.md) | both C1 gain/time directions failed; C2 not run; synthetic identifiability evidence only, measured hierarchy remains blocked |
| Step5A0 inference consistency (complete localization) | Local [`panel report`](runs/physiology_semantic_tokenizer/step5a_inference_consistency/20260907_step5a_localization_v1/summary.md), [`same-data oracle refinement`](runs/physiology_semantic_tokenizer/step5a_inference_consistency/20260907_step5a_oracle_quadrature_refinement_v1/summary.json), and [`reference CDF figure`](runs/physiology_semantic_tokenizer/step5a_inference_consistency/20260907_step5a_localization_v1/reference_cdf.pdf) | parameterization/Kalman checks passed; resolved G/Z short references reveal score/posterior differences; W reference unresolved; no calibration or teacher admission claim |
| Step5 staged continuation | Local [`detailed stage review`](runs/physiology_semantic_tokenizer/step5/20260907_b_measured_output_recovery_v3/stage_review.md), [`measured report`](runs/physiology_semantic_tokenizer/step5/20260907_b_measured_output_recovery_v3/summary.md), and [`UQ prerequisite decision`](runs/physiology_semantic_tokenizer/step5/20260907_b_measured_output_recovery_v3/uq_stage_report.md) | A0 limited calibration passed; A1 admitted W only; B did not qualify a measured teacher; comprehensive UQ was not executed |

The v3 package also retains its fixed task table, terminal ledger, split identities,
numerical audits, report metric tables and renderer identity. Per-trial trajectories,
prepared arrays, frozen source directories and detailed controller residual/replay
tables remain local under the named run. The interrupted predecessor's evidence is
retained separately; the continuation binding records inherited results without
replacing their original identities.

### Overnight evidence snapshot — 2026-09-10

The Git package retains Markdown/PDF visual reports, their bitmap figures,
aggregate metric views, run manifests, resolved configurations, software pilots,
candidate-rule summaries and source identities. The Markdown reports display
their figures on GitHub; the N7 report-linked figure atlas also remains tracked.
Self-contained HTML, vector originals, the duplicate v3 atlas and detailed
per-fit/truth tables are local after the
[2026-10-03 retention update](#git-retention-update--2026-10-03).
The frozen reports and their scientific conclusions are unchanged.

Per-task/per-trial tables, their compressed copies, task/status ledgers,
selection records, native inputs and prepared arrays remain local. They are not
required to read the published results. Rebuilding figures with the
[read-only renderer](README.md#overnight-observation-diagnostics) requires the retained local
run evidence; a cloud checkout is a result-reading package, not a per-output
audit or native-data replay package. Frozen manifests can name these local
artifacts without making them part of the published surface.

### Step5A0 evidence snapshot — 2026-09-07

The Git evidence package retains the stage summaries, manifests, resolved
configurations, failure diagnostics, report-linked sources and key figures in
their original run paths. Unreferenced frozen runner/inference copies and
superseded diagnostic grids are local after the
[2026-10-03 retention update](#git-retention-update--2026-10-03).
Per-case arrays, prepared measured inputs and full numerical grids also remain
local; manifest references identify that audit/replay surface.

The staged continuation adds a separate
[`Step5A0 joint-inference/calibration report`](runs/physiology_semantic_tokenizer/step5/20260907_a0_calibration_v1/summary.md)
and [`particle-reference comparison`](runs/physiology_semantic_tokenizer/step5/20260907_a0_joint_reference_v1/summary.json).
Its 180 fresh independent cases passed the frozen numerical and parameter
calibration screens. G/W/Z parameter 95% coverage was `93.33% / 95.00% / 95.00%`,
versus `81.67% / 88.33% / 80.00%` for the legacy marginal score on the same data.
The new joint-reference CDF differences were `0.00669 / 0.00908 / 0.01700`.
W's likelihood precision passed while its ancestry-diversity check remained
failed; no reference smoothed-state claim is made. Z's rank KS p was `0.04851`,
above the frozen `0.01` threshold but still a residual-calibration diagnostic.
This qualifies only the bounded synthetic inference screen. State teacher,
parameter-mixture, null, and measured qualifications are separate stages.

The [`A1 candidate-scope review`](runs/physiology_semantic_tokenizer/step5/20260907_a1_candidate_scope_review_v2/summary.md)
accounts for 240 registered cases: 231 complete and nine retained failures.
U1_W completed its own 60-case panel and passed state recovery, uncertainty,
stability and all eight matched-model shared-information increments. Its
driver NRMSE/correlation were `0.4640 / 0.8835`; r/clean EEG/HbO/HbR coverage
was `94.61% / 94.61% / 95.01% / 94.93%`. G/Z panels retained five/four failures;
U0 failed cross-parameter sensitivity. U3's three diagnostic grids remained
unresolved and were never selection-eligible. The review corrects the initial
aggregation's propagation of independent G/Z incompleteness to W, without
altering case metrics, thresholds or seeds. Prior snapshots remain retained.

The [`B output recovery`](runs/physiology_semantic_tokenizer/step5/20260907_b_measured_output_recovery_v3/summary.md)
evaluated the admitted W candidate and fixed baseline on subjects 01–18,
sessions 01/03/05, with eight training and two held-out trials per session.
Masking precedes native information-propagating transforms; projections,
channel selection, noise scales and parameter weights use training only.
U1_W completed 106/108 held-out trials. Both candidates encountered physical
domain exceptions on subject_07/session_03 and subject_14/session_01; these
were retained. The 16 complete-subject summaries are descriptive and do not
replace the incomplete registered cohort.

For center EEG, W's joint-minus-own-context log score was `-0.9896`
(`95% CI [-1.1910, -0.7815]`). Center fNIRS improved slightly over own context
(`+0.0689 [0.0235, 0.1125]`) but lost to the training task-template control
(`-2.5864 [-3.4106, -1.7699]`) and did not beat pairing or shift nulls.
EEG/HbO/HbR NRMSE was `1.9554 / 1.1928 / 2.5521`; noisy-observation 95%
coverage was `74.87% / 26.95% / 36.46%`. These are not latent-state coverage
claims. Whole-modality predictions also lost to the all-missing prior.

All 18 W posterior grids resolved at CDF difference at most `0.01980`;
the three preselected 13/17-order checks differed by at most `0.000629`.
Nevertheless all posterior mass was effectively in the lower boundary band
(W means `-0.49973` to `-0.49849`). The 17 completed mixture-resolution checks
were numerically stable, but one designated trial failed; removing the
boundary band changed driver NRMSE by up to `0.2247`, exceeding `0.20`.
No individual physiological-parameter interpretation is granted.

The retained [`v1`](runs/physiology_semantic_tokenizer/step5/20260907_b_measured_v1/manifest.json)
and [`v2`](runs/physiology_semantic_tokenizer/step5/20260907_b_measured_v2/manifest.json)
record the coarse-grid/native-channel and diagnostic JSON-write failures.
V2 kept the full support while locally resolving posterior mass and selecting
only training-valid fNIRS pairs. Recovery reused 102 case outcomes with
digests and recomputed only subject_01's six missing outcomes; three retained
training-likelihood check points matched exactly. These continuations add
zero independent statistical replicates and do not erase earlier failures.

The [`synthetic/measured null figure`](runs/physiology_semantic_tokenizer/step5/20260907_b_measured_output_recovery_v3/shared_information_diagnostic.pdf)
and [`full review`](runs/physiology_semantic_tokenizer/step5/20260907_b_measured_output_recovery_v3/stage_review.md)
separate inference calibration from measured shared-information failure.
With no qualified measured core teacher, comprehensive UQ, ICC, conformal,
precision weighting and training exports were not executed. No replication
subjects 19–23 or protected subjects 24–29 signal arrays were read. The original
Step 1–4 implementation and evidence remain unchanged.

The following paragraphs retain the initial small-panel snapshot, before the
staged continuation above.

The [versioned configuration](configs/physiology_semantic_tokenizer/step5a_inference_consistency_v1.yaml)
ran four independent cases per G/W/Z axis, with separate known-driver oracle,
matched discrete-model generation, and Step 4 mismatch stress branches. The
12-case panel completed in 204 seconds with three workers. No measured or
protected data were read. Original Step 1–4 evidence and decisions were retained.

Forward trajectories agree exactly in the checked cases; state Jacobian and
GWZ chain-rule errors are below `1e-11`. In the linear Gaussian specialization,
the production smoother agrees with exact Kalman/RTS to `3.01e-14` in means and
`3.74e-16` in covariance. Its marginal score nevertheless differs from the
joint log likelihood by `-0.192924`. This is a check of the distinct statistical
objects, not evidence that the nonlinear approximation is calibrated.

For six-second nonlinear reference cases, G and Z pass the frozen particle
precision checks, while their EKF-score and particle-likelihood posterior CDFs
differ by up to `0.08418` and `0.09715`. W remains
`INCONCLUSIVE_REFERENCE_PRECISION`: maximum log-likelihood SE `0.36554` exceeds
`0.20`, and surviving ancestor fraction `0.002686` is below `0.005`. Its apparent
CDF agreement cannot validate the approximation.

The original oracle grids (65 versus 129 points) passed the CDF refinement
threshold in only 1/12 cases. A separate retained numerical refinement used
129 versus 257 points on **the same parameter draws and data**, without changing
the `0.02` threshold: all 12 then passed; worst CDF differences were
`0.01351 / 0.00874 / 0.01587` for G/W/Z. Oracle mean biases remained
`0.00571 / 0.02214 / 0.00306`; parameter coverage was `4/4, 3/4, 4/4`.
This adds zero independent calibration cases and does not replace the original
coarse-grid failure record. The main run retains its exact runner snapshot;
the refinement has its own source and configuration identities.

The matched score-based posterior biases were `+0.10002 / +0.02091 / -0.10834`;
the stress biases were `+0.00370 / +0.07585 / -0.08689`. With four replicates per
axis these are localization observations, not estimates of systematic bias.
The state reports separately compare U0 fixed, true parameters, and fitted
parameters against true `r` and clean EEG/HbO/HbR, including masked-center
coverage and replicate bootstrap intervals. Their intervals condition on
parameters and are Gaussian-moment approximations, without parameter UQ.
The evidence does not isolate a single cause for Step 4's failures or qualify
a teacher. Full 60-repeat calibration, W reference repair, parameter-integrated
UQ, shared-information nulls, and Step5A1/5B were not executed in this snapshot.

All E/R entries above are stopped historical evidence surfaces except D1B, which is
an abandoned incomplete lane. They can be read or replayed where their exact
artifacts remain, but they do not define a current queue.

The compact decision snapshot is
[`06_EXPERIMENT_LOG.md`](../docs/physiology_semantic_tokenizer/06_EXPERIMENT_LOG.md);
the integrated report is
[`20260728_R_SERIES_EXPERIMENT_REPORT.md`](../docs/physiology_semantic_tokenizer/analysis/20260728_R_SERIES_EXPERIMENT_REPORT.md).
The R1-P source/config/test package remains together as a dated result surface.

## Token Atlas

The frozen 2026-07-30 E2 T0 Core artifact remains retained:

[`token_physiology_atlas_standard_loader_core_20260730`](runs/physiology_semantic_tokenizer/e2_semantic_objectives/20260723_e2_v4_semantic_objective_suite_v1/runs/t0_seed20260719/analysis/token_physiology_atlas_standard_loader_core_20260730/)

It contains the manifest, summaries, 12 figures with sidecars/alt text, source
tables, compact assignments, measurement cache, and sequence counts. It is a
stopped development artifact and did not open protected data. The unexecuted
Statistical-tier continuation in this lineage is abandoned; a new flow must define
its own question and evidence contract.

## Comparison methods

The [five-method frozen classification contract](../comparative_methods/downstream_frozen_classification_v1.yaml)
retains its [fixed population and binary-label plan](../comparative_methods/runs/performance_analysis/20261105_frozen_classification_v1/plan.json),
[source revision](../comparative_methods/runs/performance_analysis/20261105_frozen_classification_v1/source_manifest_v2.json),
[versioned job matrix](../comparative_methods/runs/performance_analysis/20261105_frozen_classification_v1/jobs_v2.json),
[smoke/resource evidence](../comparative_methods/runs/performance_analysis/20261105_frozen_classification_v1/throughput.json),
and [persistent launch](../comparative_methods/runs/performance_analysis/20261105_frozen_classification_v1/launch.json).
The [owning summary](../comparative_methods/runs/performance_analysis/20261105_frozen_classification_v1/summary.json),
[independent prediction checks](../comparative_methods/runs/performance_analysis/20261105_frozen_classification_v1/verification.json),
[binary-label checks](../comparative_methods/runs/performance_analysis/20261105_frozen_classification_v1/label_verification.json),
[complete numeric table](../comparative_methods/runs/performance_analysis/20261105_frozen_classification_v1/metrics.csv),
[Excel export](../comparative_methods/runs/performance_analysis/20261105_frozen_classification_v1/tables_v2.xlsx)
and [workbook readback](../comparative_methods/runs/performance_analysis/20261105_frozen_classification_v1/table_export_verification_v2.json)
preserve the common validation population, both subject SDs, baseline deficits
and method-specific provenance. Workbook exports are communication views only.
Original smoke failures remain in `smoke/`; successful revised REFED geometry
and CBraMod packaging checks remain in `smoke_revision_v2/`. This task derives
window-level arousal classes and does not overwrite continuous-regression evidence.

The [pure fNIRS development probe](../comparative_methods/downstream_fnirs_probe_v1.yaml)
retains its [subject/sample plan](../comparative_methods/runs/performance_analysis/20261105_fnirs_probe_v1/plan.json),
[frozen source](../comparative_methods/runs/performance_analysis/20261105_fnirs_probe_v1/source_manifest.json),
[official-encoder and software checks](../comparative_methods/runs/performance_analysis/20261105_fnirs_probe_v1/software_checks.json),
[CPU/GPU resource measurements](../comparative_methods/runs/performance_analysis/20261105_fnirs_probe_v1/resource_summary.json),
and [persistent launch](../comparative_methods/runs/performance_analysis/20261105_fnirs_probe_v1/launch.json).
It compares MtReNIRS with Hb statistics and block-Riemannian readouts using only
the retained original train/validation population. Pretraining overlap is
explicitly accepted for this probe and does not change its information labels.
The [owning result summary](../comparative_methods/runs/performance_analysis/20261105_fnirs_probe_v1/summary.json)
and [independent verification](../comparative_methods/runs/performance_analysis/20261105_fnirs_probe_v1/verification.json)
retain all candidates; the [CSV export](../comparative_methods/runs/performance_analysis/20261105_fnirs_probe_v1/comparison_v1.csv)
is a communication view of that summary, including subject SD and null baselines.

The [2026-11-05 frozen-input diagnostic](../comparative_methods/downstream_input_audit_v1.yaml)
retains the [production failure audit](../comparative_methods/runs/performance_analysis/20261105_downstream_input_audit_v1/production_diagnostics.json),
[fixed train/validation sample plan](../comparative_methods/runs/performance_analysis/20261105_downstream_input_audit_v1/plan.json),
[per-arm results](../comparative_methods/runs/performance_analysis/20261105_downstream_input_audit_v1/summary.json),
[paired controls](../comparative_methods/runs/performance_analysis/20261105_downstream_input_audit_v1/paired_controls.json),
and [independent prediction checks](../comparative_methods/runs/performance_analysis/20261105_downstream_input_audit_v1/verification.json).
The [dated diagnostic report](../comparative_methods/runs/performance_analysis/20261105_downstream_input_audit_v1/report_v1.html)
explains the production candidates, convergence limits and unresolved Visual/REFED
results; the [complete endpoint table](../comparative_methods/runs/performance_analysis/20261105_downstream_input_audit_v1/cells.csv)
retains all selected settings and controls.
The [best classification table export](../comparative_methods/runs/performance_analysis/20261105_best_classification_tables_v2/best_classification_tables.pptx)
and [editable workbook](../comparative_methods/runs/performance_analysis/20261105_best_classification_tables_v2/tables.xlsx)
use each model/task's highest-F1 eligible retained candidate for both ACC and F1;
subject SD is recomputed from that same candidate's predictions. The
[provenance](../comparative_methods/runs/performance_analysis/20261105_best_classification_tables_v2/selection_and_provenance.json)
and [delivery checks](../comparative_methods/runs/performance_analysis/20261105_best_classification_tables_v2/delivery_verification.json)
preserve the fixed-validation scope, missing/unsupported cells, and separate
Visual three-fold appendix. This dated export is not a final five-fold ranking.
The [STA-Net completion run](../comparative_methods/runs/performance_analysis/20261105_sta_completion_v1/summary.json)
and [independent checks](../comparative_methods/runs/performance_analysis/20261105_sta_completion_v1/verification.json)
add WG, n-back and DSR under the same fixed-validation protocol, using the
[retained input references](../comparative_methods/runs/performance_analysis/20261105_sta_completion_v1/input_reference.json)
and original frozen STA-Net source. The updated
[v3 table deck](../comparative_methods/runs/performance_analysis/20261105_best_classification_tables_v3/best_classification_tables.pptx)
and [workbook](../comparative_methods/runs/performance_analysis/20261105_best_classification_tables_v3/tables.xlsx)
preserve each selected candidate's paired ACC/F1 and subject SD; previous exports
remain retained, and BrainFusion DSR remains unsupported.
The later [planning analysis](../comparative_methods/runs/performance_analysis/20261105_downstream_input_audit_v1/final_plan_analysis_v1.json)
and [method/task gap table](../comparative_methods/runs/performance_analysis/20261105_downstream_input_audit_v1/final_plan_gap_cases_v1.csv)
compare strong-baseline deficits, convergence, Visual label attributes and REFED
dynamic/calibration errors from those retained predictions; they do not refit a
model or read new test signals. The [v2 design](../docs/EXPERIMENT_PLAN.md#downstream-rebench-v2)
uses this evidence without relabeling the completed diagnostic as final metrics.
Its [bounded follow-up](../comparative_methods/downstream_input_followup_v1.yaml)
checks the physical HRF time grid and actual REFED temporal output. Preserve the
original controls, frozen sources, per-phase services and negative results.
These validation-selected diagnostics share the new cache's partitions and
cannot replace final test scores or be subtracted from the old five-fold means.

The versioned repair probes retain [round 1's complete aggregate](../comparative_methods/runs/performance_analysis/20261105_downstream_repair_probe_v1/summary.json)
and [independent arithmetic verification](../comparative_methods/runs/performance_analysis/20261105_downstream_repair_probe_v1/verification.json).
[Round 2's frozen plan](../comparative_methods/runs/performance_analysis/20261105_downstream_repair_probe_v2/plan.json)
and [job matrix](../comparative_methods/runs/performance_analysis/20261105_downstream_repair_probe_v2/jobs.json)
cover reference, per-window normalization, trajectory readout and separate
within-person record controls. Their original development subjects and sample
identities remain fixed. Each run retains its sources, service launch, failures,
fold predictions and scalar summaries; registered execution is held by the
project registry, and task repair is judged by the v2 metric acceptance owner.
[Round 3](../comparative_methods/runs/performance_analysis/20261105_downstream_repair_probe_v3/summary.json)
retains native-Hb REFED comparisons and the failed Visual clock replay; its
verification covers completed outputs without promoting the failed suite.
[Round 4](../comparative_methods/runs/performance_analysis/20261105_downstream_repair_probe_v4/summary.json)
preserves the corrected-clock Visual comparison separately.
[Round 5's manifest](../comparative_methods/runs/performance_analysis/20261105_downstream_repair_probe_v5/jobs.json)
holds the fixed encoder-FT and temporal regularization probes. These versioned
diagnostics do not overwrite frozen cache arrays or qualify final paper metrics.
[Round 6's optimization failure recheck](../comparative_methods/runs/performance_analysis/20261105_downstream_repair_probe_v6/smoke/visual/optimization_control_recheck.json)
and [mode diagnostic](../comparative_methods/runs/performance_analysis/20261105_downstream_repair_probe_v6/smoke/visual/dropout_fastpath_diagnostic.json)
are retained beside [round 7's encoder-mode comparison](../comparative_methods/runs/performance_analysis/20261105_downstream_repair_probe_v7/summary.json).
[Round 8](../comparative_methods/runs/performance_analysis/20261105_downstream_repair_probe_v8/summary.json)
contains signal-to-stimulus students and mask-only controls; its versioned
`source_v2/jobs_v2/launch_v2` migration retains the rejected initial launch.
[Round 9](../comparative_methods/runs/performance_analysis/20261105_downstream_repair_probe_v9/summary.json)
uses additional unlabelled person context and remains a separate information condition.
[Round 10](../comparative_methods/runs/performance_analysis/20261105_downstream_repair_probe_v10/summary.json)
compares native EEG highpass cutoffs after exact original-band replay.
[Round 11's manifest](../comparative_methods/runs/performance_analysis/20261105_downstream_repair_probe_v11/jobs.json)
holds fold-specific EFRM temporal feature extraction and readouts.
[Round 12's manifest](../comparative_methods/runs/performance_analysis/20261105_downstream_repair_probe_v12/jobs.json)
continues the fixed same-fold temporal head with actual updates to both signal encoders.
[Round 13's manifest](../comparative_methods/runs/performance_analysis/20261105_downstream_repair_probe_v13/jobs.json)
compares compact shared temporal/spatial heads on raw Visual EEG and frozen
per-second CBraMod representations; target events and four-class scoring stay fixed.
[Round 14](../comparative_methods/runs/performance_analysis/20261105_downstream_repair_probe_v14/summary.json)
is the paired within-window frontal-proxy projection diagnostic; it retains every
event and the removed-component RMS ratios without claiming clean neural truth.
[Round 15's manifest](../comparative_methods/runs/performance_analysis/20261105_downstream_repair_probe_v15/jobs.json)
holds the fixed-budget EFRM encoder learning-rate comparison.
[Round 16](../comparative_methods/runs/performance_analysis/20261105_downstream_repair_probe_v16/summary.json)
compares native positional BIOT transfer with eight exact source bipolar
derivations available within the same physical electrode budget.
[Round 17's manifest](../comparative_methods/runs/performance_analysis/20261105_downstream_repair_probe_v17/jobs.json)
holds the fixed regularization grid on retained Visual event, covariance and
relative-band features, preserving all candidates and the same subject folds.
[Round 18's manifest](../comparative_methods/runs/performance_analysis/20261105_downstream_repair_probe_v18/jobs.json)
holds the complete-record CCC objective comparison with the same record-batched
MSE control on raw and fold-specific frozen EFRM temporal features.
[Round 19's manifest](../comparative_methods/runs/performance_analysis/20261105_downstream_repair_probe_v19/jobs.json)
holds paired encoder FT and frozen-encoder continuation from the same round-18
head, with the longest complete-record gradient/memory smoke retained.
[Round 20's manifest](../comparative_methods/runs/performance_analysis/20261105_downstream_repair_probe_v20/jobs.json)
compares subject-equal Visual kernel fitting without inverse class weights to
the retained otherwise identical round-1/2 class-balanced fits.
[Round 21's manifest](../comparative_methods/runs/performance_analysis/20261105_downstream_repair_probe_v21/jobs.json)
holds single-modality EEG/Hb temporal fits with the same round-18 record objective
and training budget, using only the retained development features.
The [dated iteration report](../comparative_methods/runs/performance_analysis/20261105_downstream_repair_probe_v14/iteration_report_v1.html),
[complete metric/SD table](../comparative_methods/runs/performance_analysis/20261105_downstream_repair_probe_v14/probe_cells_v1.csv)
and [export verification](../comparative_methods/runs/performance_analysis/20261105_downstream_repair_probe_v14/report_export_verification_v1.json)
summarize the retained candidates and failures. They are communication exports;
owning run summaries and the registered state remain authoritative.
The [round-18 dated report](../comparative_methods/runs/performance_analysis/20261105_downstream_repair_probe_v18/iteration_report_v1.html),
[full numeric/SD table](../comparative_methods/runs/performance_analysis/20261105_downstream_repair_probe_v18/probe_cells_v1.csv)
and [export verification](../comparative_methods/runs/performance_analysis/20261105_downstream_repair_probe_v18/report_export_verification_v1.json)
retain the later learning-rate, montage, regularization and record-objective
comparisons, including constant-target record denominators.
The [round-21 dated report](../comparative_methods/runs/performance_analysis/20261105_downstream_repair_probe_v21/iteration_report_v1.html),
[full numeric/SD table](../comparative_methods/runs/performance_analysis/20261105_downstream_repair_probe_v21/probe_cells_v1.csv)
and [export verification](../comparative_methods/runs/performance_analysis/20261105_downstream_repair_probe_v21/report_export_verification_v1.json)
also include class-weight and modality controls, the
[EFRM paired encoder effect](../comparative_methods/runs/performance_analysis/20261105_downstream_repair_probe_v21/refed_paired_encoder_effect_v1.json)
and [record-wise error decomposition](../comparative_methods/runs/performance_analysis/20261105_downstream_repair_probe_v21/refed_error_components_summary_v1.json).
These are dated derivations from retained predictions and summaries; exploratory
subject intervals do not replace the final five-fold repair inference.
The [solver replay](../comparative_methods/runs/performance_analysis/20261105_downstream_convergence_probe_v1/summary.json)
keeps the original selected objectives and original fixed split; it is not another
three-fold repair result.

The [2026-10-29 one-page downstream result brief v2](../docs/reports/interpretability_analysis/20261029_downstream_best_available_v2/REPORT.pdf)
and [editable table](../docs/reports/interpretability_analysis/20261029_downstream_best_available_v2/best_available.csv)
show only admitted complete current-protocol LP/FT values with explicit tracks.
Unadmitted cells retain a visible status; all original values remain in the
[negative-result appendix](../docs/reports/interpretability_analysis/20261029_downstream_best_available_v2/negative_results.csv).
The [Visual prediction audit](../comparative_methods/runs/downstream_rebench_v1/20261016_v2/interim_20261029_115043_brief/visual_diagnostics_20261029_v1.json)
checks the current public prediction identities, confusion and class support.
The MA 30-second development diagnostic remains separate. The prior v1 export is
retained; the dated source manifest identifies the owning aggregates.

The separate [MA 30-second adaptation audit](../comparative_methods/ma_adaptation_audit_v1.yaml)
retains its [sample plan](../comparative_methods/runs/performance_analysis/20261028_ma30_v1/plan.json),
[identical-input audit](../comparative_methods/runs/performance_analysis/20261028_ma30_v1/input_audit.json),
[complete results](../comparative_methods/runs/performance_analysis/20261028_ma30_v1/summary.json),
[source checks](../comparative_methods/runs/performance_analysis/20261028_ma30_v1/software_audit.json),
and [BrainFusion stacking inspection](../comparative_methods/runs/performance_analysis/20261028_ma30_v1/brainfusion_stacking_inspection.json).
This is a single development split/seed diagnostic on common event-relative
`[-5,25)` observations. Preserve the negative results, retained throughput trials,
source snapshots and service records; do not substitute these validation-selected
scores for the historical five-fold results or final paper rankings.

The [2026-10-28 two-round comparison report](../docs/reports/interpretability_analysis/20261028_downstream_comparison_v3/REPORT.md)
and [PDF](../docs/reports/interpretability_analysis/20261028_downstream_comparison_v3/REPORT.pdf)
explain input-window accounting, channel/configuration changes, aggregation
sensitivity, same-round LP/FT contrasts and author-paper comparability. They are
dated communication exports; their source manifest links the owning run evidence.

The [2026-11-06 user-requested local sequence closure](../comparative_methods/runs/downstream_rebench_v1/20261016_v2/stop_archive_20261106T092508Z/closure.json)
retains the [stop-time aggregate](../comparative_methods/runs/downstream_rebench_v1/20261016_v2/stop_archive_20261106T092508Z/aggregate/summary.json),
[per-job retention index](../comparative_methods/runs/downstream_rebench_v1/20261016_v2/stop_archive_20261106T092508Z/retained_jobs.json),
and [compact evidence archive](../comparative_methods/runs/downstream_rebench_v1/20261016_v2/stop_archive_20261106T092508Z/retained_evidence.tar.gz).
Full predictions, checkpoints and failure records remain at their original paths;
the archive is a compact metadata/result package, not a duplicate of all payloads.
It also indexes the completed frozen-classification and STA optimization,
normalization and REFED source-v3 evidence. Earlier reports and source snapshots
retain their dated identities. Current lifecycle state is owned by the registry.

The independent [downstream rebenchmark v1](../docs/EXPERIMENT_PLAN.md#downstream-rebench-v1)
retains its [frozen inventory, splits and job manifest](../comparative_methods/runs/downstream_rebench_v1/20261016_v2/),
[resource measurements](../comparative_methods/runs/downstream_rebench_v1/20261016_v2/resource_summary.json),
source snapshot and service record in the shared owning run. Method-specific final
fits remain under `<method>/runs/downstream_rebench_v1/20261016_v2/`; the final
`aggregate/` consumes the current versioned manifest recorded by the controller.
The [2026-10-27 scope revision](../comparative_methods/runs/downstream_rebench_v1/20261016_v2/jobs_20261027_without_normwear.json)
removes the unstarted NormWear jobs at the user's request; its
[service handover record](../comparative_methods/runs/downstream_rebench_v1/20261016_v2/launch_20261027_scope_revision.json)
preserves the original manifest and existing worker identities. Keep the original smoke failures,
corrected REFED smoke and `input_audit_v2/` multimodal coverage audit together.
The superseded `20261016_v1/` dispatch retains its initial baselines and interrupted
work. The revised run preserves its first failed BrainFusion smoke and uses
`source_v2/` after the constant-channel fix; no dated source or failure is replaced.
These new public development outputs do not replace the dated evidence below.

| Method | Retained surface | Policy |
| --- | --- | --- |
| STA-Net | complete [`20260727` formal run](../comparative_methods/STA-Net-PyTorch/runs/fivefold/20260727_sta_net_no_artifact_mask_converged_5fold_v1/) including 140 retained formal checkpoints and [`aggregate`](../comparative_methods/STA-Net-PyTorch/runs/fivefold/20260727_sta_net_no_artifact_mask_converged_5fold_v1/aggregate/paper_table.md) | **stopped** method-native historical reference |
| Joint protected campaign | tracked [`42-cell result report`](../docs/comparisons/PROTECTED_CAMPAIGN_RESULTS_20260814.md), dated local (Git-ignored) 540-job status, unblind record, aggregate, and traceability manifest | **stopped**; 22 ready-with-note, 12 rejected, 2 overlap-only, 6 unsupported; run payload remains ignored |
| EFRM v2 | entire [`efrm_lodo_full_target_fivefold_v2`](../comparative_methods/EFRM-PyTorch/runs/formal/efrm_lodo_full_target_fivefold_v2/) run/protocol/status plus method runs and caches | **stopped**; retained as frozen campaign evidence |
| BIOT / CBraMod / REVE | source-fidelity and alignment evidence plus frozen public/protected campaign identities | **stopped**; protected payload remains ignored |
| BrainFusion / NormWear | reimplementation/adaptation evidence plus frozen public/protected campaign identities | **stopped**; labels and track boundaries remain mandatory |
| EFRM v1 | aggregate/status and lightweight tables/figures | **stopped** different-estimand context |
| UMAP | code, configs, README, design, and [historical UMAP note](../comparative_methods/EXPERIMENT_PLAN.md#umap) | **abandoned** diagnostic candidate; no old run directory retained |

The STA-Net checkpoints outside the latest formal run were older tuning,
smoke, personalized, or earlier formal payloads. Their configs, manifests,
metrics, aggregates, logs, and figures remain.

## Croce validation

The `croce_validation` design documents, scripts, reports, manifests, figures,
and the expensive retained `cache/croce_local/highwl_v2/` surface are **stopped**
evidence. Historical archive NPZ payloads are rebuildable from the retained
manifests/configuration and measured data, but no regeneration is implied. The
redesigned Synthetic Phase 1 and Real Phase 2 were not run and are **abandoned**;
they do not form a current dependency lane. A future clean flow must establish a
new owner, protocol, and evidence identity.

## Retention and migration history

These dated records explain which payloads are tracked, local, rebuildable or
historically removed. They preserve the scope and identities of the original
storage actions; they do not authorize another cleanup or define a new run queue.

### Historical checkpoint removal — 2026-11-24

The user requested removal of all 796 files in the [local checkpoint inventory](../.tmp/checkpoint_inventory_20261124.csv).
The removed files occupied 177,152,806,912 allocated bytes (164.99 GiB): 265
superseded or early trial files, 175 files from experiments that missed their
development targets, and 356 intermediate or recovery files. The inventory
identifies each path, its evidence and its allocated size.

This removal includes the archived X3 pair, historical EFRM Stage A weights,
70 STA-Net five-fold recovery files and the listed tokenizer replay inputs.
Earlier retention counts describe their dated snapshots. Exact replay through a
listed checkpoint path now requires restoring that file; the recorded metrics,
predictions and selection decisions remain at their original paths.

### Git retention update — 2026-11-06

This user-requested archive keeps a compact remote reading package and the full
local evidence at its original paths. It supersedes the Git/local classifications
in earlier storage records; experiment results and frozen artifact bytes are unchanged.

| Tracked working-tree surface | Files | Uncompressed size |
| --- | ---: | ---: |
| Before this archive | 36,125 | 2,435.2 MiB |
| Archived locally and removed from the Git index | 33,153 | 1,635.1 MiB |
| Remaining reading/source package | 2,972 | approximately 800.1 MiB |

The removed reading/search load includes 21,977 detailed JSON files, 8,546 NPZ
arrays, 1,339 frozen Python source copies, 808 compressed detail files, and
secondary report exports and logs. All formerly tracked registry evidence and
direct documentation-link targets remain tracked. Selected reports retain their
image assets, formula sources and provenance; the presentation PDFs remain with
their editable slides. Complete local records retain the unsuccessful cases and
the original planned denominators.

The superseded report generations archived as complete local exports are:

| Run below `shared_driver_reconstruction/` | Local earlier exports | Git reading report |
| --- | --- | --- |
| `20261022_volume_drive_v1` | `report_v1/` | [`report_v2/REPORT.pdf`](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261022_volume_drive_v1/report_v2/REPORT.pdf) |
| `20261023_decay_v1` | `report_v1/`, `report_v2/`, `report_v3/` | [`report_v4/REPORT.pdf`](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261023_decay_v1/report_v4/REPORT.pdf) |
| `20261027_filtered_noextra_retest_v1` | `report_v1/` | [`report_v2/REPORT.pdf`](runs/physiology_semantic_tokenizer/shared_driver_reconstruction/20261027_filtered_noextra_retest_v1/report_v2/REPORT.pdf) |

The duplicate full plans in `shared_driver_sensor_proxy_v1/20261027_measured_v1/`
and `shared_driver_spatial/20261020_measured_v2/` remain local; their identical,
already-linked counterparts remain in Git. The running subject-cache and EEG-O
run roots, protected comparison packages and sealed R-series material were
excluded from this archive.

The local maintenance record is
`runs/physiology_semantic_tokenizer/data_quality_audit/20261106_git_retention_v1/`.
Its `inventory.json` lists every removed path, size and original Git blob,
retained-file reasons, excluded live runs and controller identity;
`verification.json` records the preservation and checkout checks. These files
are local audit material rather than another tracked result tree. Index removal
preserved every file's size, inode and modification time without moving files.

The [pre-archive Git revision](https://github.com/Kevin65536/PID-MCM/tree/529c5c3b03ae24dcb1f05bbf0fac3a7ddc8ee9b9)
retains the earlier tracked tree. This archive reduces the current checkout and
remote search surface; existing Git history is unchanged.

### Git retention update — 2026-10-08

The response-discovery and strengthening suites retain their executable contracts,
implementation and tests together with the following selected evidence in Git.
All newly registered evidence paths and the final response report's 57 source PNGs
are included. Existing dated evidence files are retained without modification.

| Suite | Retained in Git | Retained locally for audit/replay |
| --- | --- | --- |
| Response discovery, 2026-10-02 | Resolved contract, metadata split and plan, calibration, source snapshots/identities, launch/completion and failure logs, aggregate SSM comparisons/nulls, tokenizer summaries and paired changes, public-probe records/selection, final v2 PPT/PDF and figure provenance | Per-cell SSM tables/records/arrays, synthetic tokenizer per-example records, prepared/feature/mode caches, selected encoder weights and resumable optimizer checkpoints, pilot payloads and earlier report exports |
| Strengthening, 2026-10-03 v1/v2/v3 | Prelaunch failure record, original and correction source/launch identities, input/split/calibration records, original summaries/decisions, v3 measured and aggregate synthetic tables, response/spatial/profile/risk comparisons, correction record and verification | Per-task training/evaluation/profile payloads and full synthetic metric tables; v3 still refers to the retained local v2 arrays |
| Continuous-state S3, 2026-10-03 | Frozen contract/source, scales, pilot/launch/completion records, all terminal task JSON, state/profile/paired tables and verification | Continuous truth and fitted trajectory arrays and compiled caches |

A checkout supports review of the reported comparisons and failure denominators;
replaying individual fits or regenerating all report panels requires the local
payloads listed above. These payloads remain unchanged on disk.

### Git retention update — 2026-10-03

This update removes 165 historical run files (130.8 MiB of uncompressed
tracked content) from the Git reading surface. Their original local files remain
unchanged, and their previous tracked copies remain available at commit
`87402efbeb3dd6ebd6104d0f9a6629b696c5971d`. The later reports and consolidated
stage reviews in the result sections own the reading routes; this changes
storage, not numerical results or scientific verdicts.

| Historical group | Retained in Git | Retained locally for audit/replay |
| --- | --- | --- |
| Step5A / Step5, 2026-09-07–09 | Stage summaries and reviews, manifests, resolved contracts, failure diagnostics, registered observation-repair evidence and report-linked sources/images | Unreferenced runner/inference copies, unresolved U3 numerical grids and redundant standalone figures |
| Overnight N1–N7 / observation v3, 2026-09-09–11 | Markdown/PDF reports, their bitmap figures, the report-linked N7 atlas, aggregate comparisons, manifests, source/continuation identities and verification records | Self-contained HTML, vector originals, the duplicate v3 atlas, task/status ledgers and detailed per-fit/truth tables |
| Hb calibration v1/v2 and pilots, 2026-09-18/24 | Final reports, figures, summaries, paired effects, failure tables, manifests and source audit | Pilot metric tables, compressed task records, source copies and detailed parameter/profile records |

All previously tracked registry evidence paths and all images embedded by the
retained Markdown reports remain tracked. The frozen v3 report's four appendix
links to `fit_status.csv`, `synthetic_state_truth.csv`,
`missing_support_truth.csv` and `processed_visible_truth.csv` now require the
local evidence or the historical Git copies. Historical report bytes are unchanged.
The full-tree Git history is retained; this pruning reduces a future checkout's
files, not an existing clone's object history. Recent shared-driver evidence,
protected comparison packages and sealed R-series material keep their boundaries.

Generated runs are ignored as one directory. Add any newly selected evidence by
explicit file path with `git add -f -- <file>` and describe its reading route here;
adding another run does not require another `.gitignore` exception list.

### Measurement cache migration — 2026-09-16

The [migration inventory](runs/physiology_semantic_tokenizer/data_quality_audit/20260916_measurement_cache_migration_v4/migration.json)
records authorized cleanup, retained metadata, cache validation and before/after
allocated disk usage. That migration selected the v4 measurement cache;
model-specific normalization belongs to SSM/tokenizer consumers. Retired general
v1 and public smoke arrays are rebuildable; preserve their manifests, event and
geometry metadata in this migration package before deleting those directories.
The v3 SSM native cache and historical teacher sidecars remain retained inputs.
This is a data preparation migration, not a new model result or protected evaluation.

The subsequent [public-subject extension](runs/physiology_semantic_tokenizer/data_quality_audit/20260917_all_subject_cache_v4/manifest.json)
records retirement of the inherited subject embargo and the independently supervised
cache expansion. Its [validation and 30-second inventory](runs/physiology_semantic_tokenizer/data_quality_audit/20260917_all_subject_cache_v4/validation.json)
verify new signal/event/geometry coverage and unchanged existing arrays/events.
Compressed pre-extension indices and manifests preserve the earlier cache inventory;
the 2026-09-16 migration evidence remains unchanged.

### No-motion cache migration — 2026-09-28

The [migration record](runs/physiology_semantic_tokenizer/data_quality_audit/20260928_motion_cache_v5/migration.json)
retains the decision sources, exact supervised commands, worker/IO measurements,
source patch and test results. The [validation](runs/physiology_semantic_tokenizer/data_quality_audit/20260928_motion_cache_v5/validation.json)
compares the new cache with the previous record inventory, EEG arrays, units,
support, events, geometry and actual unified/sequence loading. Preserve both
cache identities and this evidence; this migration does not authorize deletion
of the old cache. Method choice and processing boundaries are owned by
[DATA_CONTRACT](../docs/DATA_CONTRACT.md#无运动校正的通用缓存--2026-09-28).

### Historical source/observation generation

The pre-2026-07 physiology-semantic archive retains its README/inventory,
resolved configs, manifests, metric logs, summaries, CSV/JSON tables, figures,
and reports. Two X3 causal-exchange checkpoints are retained because this is
the most frequently referenced audited control:

- `archive/pre_forward_implementation_20260824/snapshot/experiments/archive/pre_physiology_semantic_20260701/runs/tokenizer_cross_modal_exchange/20260626_173718_causal_cross_adapter_v1/tokenizer_interventions/k128_dim128_x3_causal_exchange_seed20260651/checkpoints/best_model.pt`
- `archive/pre_forward_implementation_20260824/snapshot/experiments/archive/pre_physiology_semantic_20260701/runs/tokenizer_cross_modal_exchange/20260626_173718_causal_cross_adapter_v1/tokenizer_interventions/k128_dim128_x3_causal_exchange_seed20260652/checkpoints/best_model.pt`

All other archived `.pt` and `.npz` payloads were removed. Their conclusions
remain readable and comparable, but exact checkpoint/array replay is no longer
locally available without rebuilding from retained code/configuration and raw
data.

### 2026-07-30 pruning record

The cleanup was frozen after checking all local processes. The only active
project compute was EFRM LODO v2; none of the targets below intersected an
open file. The Atlas and EFRM paths were outside every deletion scope.

| Removed payload | Files | Bytes |
| --- | ---: | ---: |
| `experiments/archive/**/*.npz` | 7,264 | 510,838,674,895 |
| `experiments/archive/**/*.pt`, except the two X3 controls | 423 | 75,775,750,670 |
| `experiments/runs/.../software_smoke/**/*.pt` | 46 | 874,468,394 |
| STA-Net `.pt` outside the retained 20260727 formal run | 2,369 | 94,131,041,391 |
| `croce_validation/archive/**/*.npz` | 2,343 | 8,702,201,778 |
| **Total binary payload** | **12,445** | **690,322,137,128** |

That is approximately `690.3 GB` decimal (`642.9 GiB`). Generated
`__pycache__` and `.pytest_cache` directories were also removed separately and
are excluded from this byte total.

This deletion is not recoverable from the local working tree. Git-tracked
source/docs were not removed by the payload cleanup; ignored binary payloads
would require a backup or experiment rebuild.
