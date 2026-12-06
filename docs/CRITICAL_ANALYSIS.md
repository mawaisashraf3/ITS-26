# Critical review of the road-damage pilot

## What the experiments establish

The original CPU pilot trained 13 checkpoints and recorded 23 evaluations with zero mAP. The independent test views contained 11 Czech RDD2022 images with seven boxes and 15 UAV-PDD2023 images with 134 boxes. The Czech test labels cover longitudinal and alligator cracks. The aerial test labels cover longitudinal, transverse and alligator cracks. Neither test view contains annotated potholes. These data establish that training, evaluation and reporting execute and provide limited evidence about detection quality across the release populations.

## What the zero scores conceal

I replayed five actual checkpoints at 160 pixels, with NMS IoU 0.70 and a confidence floor of 0.0001. The replay used single-image prediction. It then filtered that same output at five cutoffs and greedily matched boxes in descending confidence order. A match consumes one ground-truth box. Class-aware matches require the correct label. Class-agnostic counts isolate geometric overlap under the same matching rule.

| Checkpoint and target | Predictions at 0.001 | Predictions at 0.0001 | Class-aware matches at 0.0001, IoU 0.50 | Class-agnostic matches at 0.0001, IoU 0.50 | Class-agnostic matches at 0.0001, IoU 0.25 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Czech baseline | 55 | 951 | 0 | 0 | 0 |
| Czech proposed | 66 | 963 | 0 | 0 | 0 |
| UAV extended baseline | 90 | 1,406 | 0 | 0 | 0 |
| UAV extended proposed | 90 | 1,402 | 0 | 0 | 0 |
| UAV proposed, batch-wise updates | 75 | 4,500 | 4 | 6 | 18 |

At 0.001, all five still yielded zero class-aware matches. At 0.01 and above, all five emitted zero predictions. The batch-wise UAV result at 0.0001 reached **2.99% recall** with **0.089% precision** and exhausted the default 300 predictions per image on all 15 images. Lowering the cutoff exposes some weak localization and a substantial false-positive burden. Even class-agnostic matching at a relaxed IoU yields few matches, so a confidence adjustment alone cannot explain or resolve the result. These are fixed-operating-point diagnostics. AP uses a different measurement procedure. The raw counts, configuration, and checkpoint SHA-256 are published. [Replay outputs](../results/diagnostics), [original measured results](../results/README.md).

## Scale, annotation and independence

| Test view | Small at 160 px | Small at 320 px | Small at 640 px | Total boxes |
| --- | ---: | ---: | ---: | ---: |
| Czech RDD2022 | 6 | 4 | 0 | 7 |
| UAV-PDD2023 | 134 | 114 | 67 | 134 |

Here small means a projected box area below 1,024 px² after aspect-preserving resizing. The projected counts do not measure detector performance at other resolutions. Thin cracks can remain difficult even with medium box area, since coarse localization metrics score the box and background inside it. Report area-stratified recall, per-class support and viewpoint-specific failure cases in the next benchmark. [Scale audit outputs](../results/scale-audit).

UAV tile grouping protects against exposure to another crop of the same parent image. It cannot establish independence across flights and road segments. The Czech pilot lacks capture-sequence metadata. The 14 exact Czech image matches in the partial RDD2020 archive establish overlap across releases. Fourteen downloaded matches cannot establish a population overlap rate. The verification command checks prepared membership and label contents and can recompute decoded-image fingerprints. Those checks verify agreement with the audit. Capture metadata determines how representative the audit is. [Dataset decisions](../datasets/README.md).

## Architectural and measurement controls

- The original P2-first graphs also reduce Detect classification tower width. The new `p2-matched` and `proposed-matched` configs retain the original P3–P5 tower shapes and the stride-4 path. Automated tests check those shapes and gradients. The later six-epoch 320-pixel UAV ablation trained both width-matched variants and a baseline under one shared protocol. All three measured zero held-out mAP. The small split and single seed still limit inference. [Width-controlled results](../results/gallery-320/README.md).
- Short runs from scratch at 160 pixels confound model capacity with optimization and image scale. The batch-wise UAV run also changed translation and scaling, so it cannot isolate update frequency. A comparison should hold initialization policy, effective update counts, augmentation and training budget fixed before evaluating each architecture on a reserved test set.
- The archive uses small, provisional, single-seed views. Evaluate matched settings over multiple seeds and report uncertainty at the route or flight level when those cluster identifiers are available. Choose confidence and any operational acceptance criteria on validation data before opening the final test sets.
- Report latency with the decode, resize, accelerator synchronization, thresholds, output writing, and batch conditions recorded. The original CPU throughput measurements support a local smoke comparison on those inputs. They provide no GPU or field-throughput measurement.
- Human dispositions in the inspection queue record what was reviewed and by whom. They do not become training annotations or automatically authorize repair actions. Tracking estimates repeated observations within one clip. Camera motion, occlusion and scene cuts can split or merge tracks.

## Reproduce the reanalysis

From the repository root with the prepared two-source pilot and matching checkpoint available:

```sh
python -m data.verify_prepared --data datasets/prepared/road-pilot/pooled.yaml --pixels
python -m evaluation.scale_audit --data datasets/prepared/road-pilot/uav-pdd2023.yaml --output uav-scale.json
python -m evaluation.diagnostics --weights results/runs/uav-pdd2023-proposed-dense-s26/weights/best.pt --data datasets/prepared/road-pilot/uav-pdd2023.yaml --output uav-replay.json
```
