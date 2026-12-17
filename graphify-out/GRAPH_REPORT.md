# Graph Report - final  (2026-12-09)

## Corpus Check
- Corpus is ~12,529 words - fits in a single context window. You may not need a graph.

## Summary
- 114 nodes · 157 edges · 10 communities (9 shown, 1 thin omitted)
- Extraction: 93% EXTRACTED · 7% INFERRED · 0% AMBIGUOUS · INFERRED: 11 edges (avg confidence: 0.85)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- Model Wrapper & Detection
- De-shading & Fusion Pipelines
- Ablation Study Script
- Research Questions & Hypotheses
- Training Script
- Evaluation Script
- Experiments & Datasets
- Proposal & Project Plan
- Distribution Shift & Robustness
- Shading Channel Models

## God Nodes (most connected - your core abstractions)
1. `main()` - 7 edges
2. `Intrinsic Image Decomposition (I = R ⊙ S)` - 7 edges
3. `CNN-based De-shading (reflectance-like R-hat)` - 7 edges
4. `run_val_once()` - 6 edges
5. `YoloDetector` - 6 edges
6. `_plot_losses()` - 6 edges
7. `main()` - 6 edges
8. `_ensure_test_split()` - 5 edges
9. `main()` - 5 edges
10. `Overall results: E1 beats E3 (test mAP@0.5:0.95 0.482 vs 0.431)` - 5 edges

## Surprising Connections (you probably didn't know these)
- `Pipeline 1: de-shading as preprocessing` --semantically_similar_to--> `CNN-based De-shading (reflectance-like R-hat)`  [INFERRED] [semantically similar]
  presentation-3.pdf → report.pdf
- `Intrinsic image model I = R ⊙ S (and log domain)` --semantically_similar_to--> `Intrinsic Image Decomposition (I = R ⊙ S)`  [INFERRED] [semantically similar]
  presentation-3.pdf → report.pdf
- `Controlled comparison ladder (baseline, test-time, matched, mixed)` --conceptually_related_to--> `E1: Train RGB, Test RGB (baseline)`  [INFERRED]
  presentation-3.pdf → report.pdf
- `RQ1: Does de-shading improve detection?` --semantically_similar_to--> `RQ1: Does de-shading improve indoor detection?`  [INFERRED] [semantically similar]
  presentation-3.pdf → report.pdf
- `RQ2: When/why can de-shading hurt detection (information loss, distribution shift)` --semantically_similar_to--> `RQ2: When/why does de-shading hurt detection?`  [INFERRED] [semantically similar]
  presentation-3.pdf → report.pdf

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Controlled experiment ladder E1/E2/E3** — report_e1_rgb_baseline, report_e2_test_time_deshading, report_e3_matched_deshading [EXTRACTED 1.00]
- **Dataset to reflectance dataset pipeline** — report_sun_rgbd, report_dataset_pipeline, report_niid_net, report_reflectance_dataset [EXTRACTED 1.00]
- **Evidence for de-shading degradation** — report_overall_results, report_per_class_analysis, report_pr_curves_confusion, report_ablation_study, report_qualitative_comparison [INFERRED 0.85]

## Communities (10 total, 1 thin omitted)

### Community 0 - "Model Wrapper & Detection"
Cohesion: 0.15
Nodes (4): build_argparser(), Detection, main(), YoloDetector

### Community 1 - "De-shading & Fusion Pipelines"
Cohesion: 0.12
Nodes (18): Fusion plan: baseline RGB, de-shaded R, RGB+S 4-channel early fusion, Intrinsic image model I = R ⊙ S (and log domain), Pipeline 1: de-shading as preprocessing, Pipeline 2: shading map as auxiliary cue (RGB + S fusion), RQ4: How to fuse RGB and shading S, CNN-based De-shading (reflectance-like R-hat), Fusion of RGB with shading cue (future work), Intrinsic Image Decomposition (I = R ⊙ S) (+10 more)

### Community 2 - "Ablation Study Script"
Cohesion: 0.19
Nodes (6): _extract_metrics(), main(), run_val_once(), save_rows(), sweep_conf(), sweep_iou()

### Community 3 - "Research Questions & Hypotheses"
Cohesion: 0.14
Nodes (11): Controlled comparison ladder (baseline, test-time, matched, mixed), Hypotheses H1-H3, Probabilistic view: information loss and dependence, RQ1: Does de-shading improve detection?, RQ2: When/why can de-shading hurt detection (information loss, distribution shift), Evaluation-parameter ablation (NMS IoU and confidence sweeps), Overall results: E1 beats E3 (test mAP@0.5:0.95 0.482 vs 0.431), Per-class analysis (lamp and sofa_chair largest drops) (+3 more)

### Community 4 - "Training Script"
Cohesion: 0.23
Nodes (5): build_argparser(), _find_results_csv(), main(), _parse_device(), _plot_losses()

### Community 5 - "Evaluation Script"
Cohesion: 0.26
Nodes (5): build_argparser(), _ensure_test_split(), main(), _metrics_to_dict(), _parse_device()

### Community 6 - "Experiments & Datasets"
Cohesion: 0.24
Nodes (10): YOLO-format dataset preparation pipeline (OUT_ROOT_CLEAN), E1: Train RGB, Test RGB (baseline), E3: Train R-hat, Test R-hat (matched de-shading), Phan, SUN-RGBD 2D Kaggle dataset, Song et al. 2015, SUN RGB-D benchmark suite, Jocher et al. 2023, Ultralytics YOLOv8, Redmon et al. 2016, You Only Look Once, Reflectance dataset RHAT_ROOT (mirrored labels/splits) (+2 more)

### Community 7 - "Proposal & Project Plan"
Cohesion: 0.29
Nodes (6): Group F Proposal Presentation (Dec 17, 2025), 5-week Gantt progress plan, Problem motivation: indoor soft shading hurts detection, Implementer-Reviewer role matrix, Final Project Report: Improving Indoor Object Detection by Decomposing Soft Shading, Implementer/reviewer collaboration workflow

### Community 8 - "Distribution Shift & Robustness"
Cohesion: 0.50
Nodes (4): Train-test mismatch (distribution shift), E2: Train RGB, Test R-hat (test-time de-shading, future work), Mao et al. 2023, COCO-O, Michaelis et al. 2019, Benchmarking Robustness in Object Detection

## Knowledge Gaps
- **23 isolated node(s):** `Soft Shading / Non-uniform Illumination`, `E2: Train RGB, Test R-hat (test-time de-shading, future work)`, `Per-class analysis (lamp and sofa_chair largest drops)`, `Qualitative comparison RGB vs reflectance-like inputs`, `Evaluation-parameter ablation (NMS IoU and confidence sweeps)` (+18 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 49 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **1 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `E1: Train RGB, Test RGB (baseline)` connect `Experiments & Datasets` to `Research Questions & Hypotheses`?**
  _High betweenness centrality (0.079) - this node is a cross-community bridge._
- **What connects `Soft Shading / Non-uniform Illumination`, `E2: Train RGB, Test R-hat (test-time de-shading, future work)`, `Per-class analysis (lamp and sofa_chair largest drops)` to the rest of the system?**
  _23 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `De-shading & Fusion Pipelines` be split into smaller, more focused modules?**
  _Cohesion score 0.12418300653594772 - nodes in this community are weakly interconnected._
- **Why does `Intrinsic Image Decomposition (I = R ⊙ S)` connect `De-shading & Fusion Pipelines` to `Proposal & Project Plan`?**
  _High betweenness centrality (0.072) - this node is a cross-community bridge._
- **Should `Research Questions & Hypotheses` be split into smaller, more focused modules?**
  _Cohesion score 0.14285714285714285 - nodes in this community are weakly interconnected._
- **Why does `Controlled comparison ladder (baseline, test-time, matched, mixed)` connect `Research Questions & Hypotheses` to `Experiments & Datasets`?**
  _High betweenness centrality (0.072) - this node is a cross-community bridge._