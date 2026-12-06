# Measured CPU pilot results

The [updated Czech CPU cohort](research-update/README.md) records 12 later one-epoch fits with SGD, including three seeds each for YOLOv8n and the integrated candidate. The [Czech–India pilot](research-update/reports/country/README.md) adds bidirectional transfer and within-country controls. The runs below use earlier settings and separate audit receipts.

The three-epoch architecture matrix and balancing check produced **10 trained checkpoints and 20 held-out reports**. The separate 15-epoch UAV runs produced **3 held-out reports**. Both used Python 3.12.14, Ultralytics 8.3.70 and PyTorch 2.5.1 CPU on an Intel Core i5-5300U. Runs used 160-pixel input, batch 8, AdamW and training seed 26.

The pilot used 96 official Czech RDD2022 image/XML pairs and 96 official UAV-PDD2023 v4 pairs. UAV crops with the same parent image name were grouped together. The Czech pilot has no capture-route metadata. The audit found three perceptual edges within the 192 pairs. Cross-source tests used the shared audit and excluded any target group found in the fitting source. RDD2022 held out 11 test images with 7 target boxes. UAV-PDD2023 held out 15 test images with 134 target boxes.

![Measured class support by dataset and split](pilot/inventory/split_inventory.png)

## 1. Three-epoch architecture ablation

| RDD2022 variant | Precision | Recall | Macro F1 | mAP50 | mAP50–95 | Fused parameters | Checkpoint MiB | End-to-end FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 3,006,428 | 5.91 | 11.2 |
| p2 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 2,881,408 | 5.70 | 19.2 |
| attention | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 3,006,428 | 5.91 | 21.0 |
| fusion | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 3,006,436 | 5.91 | 19.1 |
| proposed | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 2,881,418 | 5.70 | 16.2 |

20 of 20 three-epoch reports recorded zero mAP50. These runs verified training, checkpoint loading and the reporting path. They provide no evidence for an accuracy improvement. Timing is an eight-image batch-one smoke measurement and includes decoding, preprocessing, forward inference and postprocessing at confidence 0.25 and NMS IoU 0.70.

[All measured runs as CSV](pilot/comparison/runs.csv) · [Grouped comparison as CSV](pilot/comparison/comparison.csv) · [Three-epoch accuracy and throughput figure](pilot/comparison/comparison-1.png)

![Baseline training and validation metrics](pilot/training/rdd2022-baseline-s26/results.png)

![Proposed training and validation metrics](pilot/training/rdd2022-proposed-s26/results.png)

## 2. Cross-dataset and pooled evaluation

| Training view | Test view | Variant | mAP50 | mAP50–95 | Images |
| --- | --- | --- | ---: | ---: | ---: |
| pooled | rdd2022 | baseline | 0.0000 | 0.0000 | 11 |
| pooled | uav-pdd2023 | baseline | 0.0000 | 0.0000 | 15 |
| pooled | rdd2022 | proposed | 0.0000 | 0.0000 | 11 |
| pooled | uav-pdd2023 | proposed | 0.0000 | 0.0000 | 15 |
| rdd2022 | uav-pdd2023 | attention | 0.0000 | 0.0000 | 15 |
| rdd2022-balanced | rdd2022 | proposed | 0.0000 | 0.0000 | 11 |
| rdd2022-balanced | uav-pdd2023 | proposed | 0.0000 | 0.0000 | 15 |
| rdd2022 | uav-pdd2023 | baseline | 0.0000 | 0.0000 | 15 |
| rdd2022 | uav-pdd2023 | fusion | 0.0000 | 0.0000 | 15 |
| rdd2022 | uav-pdd2023 | p2 | 0.0000 | 0.0000 | 15 |
| rdd2022 | uav-pdd2023 | proposed | 0.0000 | 0.0000 | 15 |
| uav-pdd2023 | rdd2022 | baseline | 0.0000 | 0.0000 | 11 |
| uav-pdd2023 | uav-pdd2023 | baseline | 0.0000 | 0.0000 | 15 |
| uav-pdd2023 | rdd2022 | proposed | 0.0000 | 0.0000 | 11 |
| uav-pdd2023 | uav-pdd2023 | proposed | 0.0000 | 0.0000 | 15 |

The train-only balanced Czech view used 82 training-list entries drawn from the 74 original training images. Alligator box exposures rose from 4 to 8 and pothole exposures rose from 6 to 12. The paired proposed runs share the same held-out split and settings.

## 3. Longer UAV fit

| Variant | Precision | Recall | Macro F1 | mAP50 | mAP50–95 | End-to-end FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 10.4 |
| proposed | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 10.3 |
| proposed with batch-wise updates | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 9.9 |

The batch-wise update run also used milder translation and scaling. It is an optimization pilot with a different schedule. Each row comes from the same 15 aerial test images. The pilot has one seed and few capture groups. Potholes are absent from this test split. Per-class AP for an absent class is null in the JSON report. All 23 held-out reports returned zero mAP50 and mAP50–95. Ultralytics emitted no precision–recall traces because the runs recorded no true-positive matches. The archive contains the per-class AP charts, confusion matrices and training curves that were available.

- [Baseline report](pilot/uav-pdd2023-baseline-extended-s26-to-uav-pdd2023/metrics.json) · [Per-class AP](pilot/uav-pdd2023-baseline-extended-s26-to-uav-pdd2023/per_class.png) · [Confusion matrix](pilot/uav-pdd2023-baseline-extended-s26-to-uav-pdd2023/confusion_matrix_normalized.png)
- [Proposed report](pilot/uav-pdd2023-proposed-extended-s26-to-uav-pdd2023/metrics.json) · [Per-class AP](pilot/uav-pdd2023-proposed-extended-s26-to-uav-pdd2023/per_class.png) · [Confusion matrix](pilot/uav-pdd2023-proposed-extended-s26-to-uav-pdd2023/confusion_matrix_normalized.png)
- [Batch-wise update report](pilot/uav-pdd2023-proposed-dense-s26-to-uav-pdd2023/metrics.json) · [Per-class AP](pilot/uav-pdd2023-proposed-dense-s26-to-uav-pdd2023/per_class.png) · [Confusion matrix](pilot/uav-pdd2023-proposed-dense-s26-to-uav-pdd2023/confusion_matrix_normalized.png)

## 4. Reproduce the pilot

Acquire and prepare the two pilot inputs using the commands in the [project README](../README.md#3-obtain-and-inspect-data). Run from the repository root with its CPU environment and use a fresh output directory.

```sh
python -m experiments.matrix --prepared datasets/prepared/road-pilot --output results/reproduced --train-views rdd2022 --test-views rdd2022 uav-pdd2023 --settings configs/pilot.yaml --epochs 3 --imgsz 160 --batch 8 --device cpu --seeds 26 --benchmark-frames 8
python -m experiments.matrix --prepared datasets/prepared/road-pilot --output results/reproduced --train-views uav-pdd2023 pooled --test-views rdd2022 uav-pdd2023 --variants baseline proposed --settings configs/pilot.yaml --epochs 3 --imgsz 160 --batch 8 --device cpu --seeds 26 --benchmark-frames 8
python -m experiments.matrix --prepared datasets/prepared/road-pilot --output results/reproduced-extended --train-views uav-pdd2023 --test-views uav-pdd2023 --variants baseline proposed --settings configs/pilot.yaml --epochs 15 --imgsz 160 --batch 8 --device cpu --seeds 26 --benchmark-frames 8
python -m data.prepare --source rdd2022=datasets/raw/Czech --source uav-pdd2023=datasets/raw/uav-pilot --output datasets/prepared/road-pilot-balanced --capture-csv datasets/raw/uav-pilot-groups.csv --allow-provisional --limit 96 --skip-invalid --balance 4
python -m experiments.matrix --prepared datasets/prepared/road-pilot-balanced --output results/reproduced-balanced --train-views rdd2022-balanced --test-views rdd2022 uav-pdd2023 --variants proposed --settings configs/pilot.yaml --epochs 3 --imgsz 160 --batch 8 --device cpu --seeds 26 --benchmark-frames 8
python -m experiments.matrix --prepared datasets/prepared/road-pilot --output results/reproduced-dense --train-views uav-pdd2023 --test-views uav-pdd2023 --variants proposed --settings configs/pilot-dense.yaml --epochs 15 --imgsz 160 --batch 8 --device cpu --seeds 26 --benchmark-frames 8
```

## 5. Pending research runs

- Full multi-country RDD2022 and RDD2020 training and formal transfer benchmarks. The RDD2020 transfer stopped before a complete image/XML archive was available. RDD2018 requires a separate taxonomy.
- CUDA and mixed-precision execution, full-length three-seed training and class-balancing comparisons, and scaling to the full UAV-PDD2023 release.
- Stronger split evidence from capture metadata across all releases. Crack500, CFD and AigleRN require a separately defined segmentation evaluation.

Local checkpoints are stored under the training run directories. The repository includes measured report JSON, run CSVs and figures.
