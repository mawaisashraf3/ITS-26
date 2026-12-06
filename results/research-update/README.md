# Updated Czech CPU pilot

One epoch from scratch at 160 pixels. The provisional Czech test list has 11 images and seven annotations.

The updated desktop experiments produced 24 CPU fits and 26 held-out evaluations across four groups. Every evaluation measured 0.0000 mAP@50 and mAP@50:95. These measurements verify the training and reporting paths and leave architecture selection open.

[Czech–India transfer and country controls](reports/country/README.md) · [Additional architecture controls](reports/candidates/README.md) · [Loss comparisons](reports/objectives/README.md) · [Reproduction protocol](../../docs/RESEARCH_PROTOCOL.md)

| Model | Seed | mAP@50 | mAP@50:95 | Small AP | GFLOPs |
| --- | ---: | ---: | ---: | ---: | ---: |
| [attention](reports/rdd2022-attention-s42-to-rdd2022/metrics.json) | 42 | 0.0000 | 0.0000 | N/A | 0.505 |
| [balanced baseline](reports/rdd2022-balanced-baseline-s42-to-rdd2022/metrics.json) | 42 | 0.0000 | 0.0000 | N/A | 0.505 |
| [baseline](reports/rdd2022-baseline-s42-to-rdd2022/metrics.json) | 42 | 0.0000 | 0.0000 | N/A | 0.505 |
| [baseline](reports/rdd2022-baseline-s43-to-rdd2022/metrics.json) | 43 | 0.0000 | 0.0000 | N/A | 0.505 |
| [baseline](reports/rdd2022-baseline-s44-to-rdd2022/metrics.json) | 44 | 0.0000 | 0.0000 | N/A | 0.505 |
| [fusion](reports/rdd2022-fusion-s42-to-rdd2022/metrics.json) | 42 | 0.0000 | 0.0000 | N/A | 0.505 |
| [p2-matched](reports/rdd2022-p2-matched-s42-to-rdd2022/metrics.json) | 42 | 0.0000 | 0.0000 | N/A | 1.090 |
| [proposed-matched](reports/rdd2022-proposed-matched-s42-to-rdd2022/metrics.json) | 42 | 0.0000 | 0.0000 | N/A | 1.090 |
| [proposed-matched](reports/rdd2022-proposed-matched-s43-to-rdd2022/metrics.json) | 43 | 0.0000 | 0.0000 | N/A | 1.090 |
| [proposed-matched](reports/rdd2022-proposed-matched-s44-to-rdd2022/metrics.json) | 44 | 0.0000 | 0.0000 | N/A | 1.090 |
| [scconv](reports/rdd2022-scconv-s42-to-rdd2022/metrics.json) | 42 | 0.0000 | 0.0000 | N/A | 0.482 |
| [yolov8s](reports/rdd2022-yolov8s-s42-to-rdd2022/metrics.json) | 42 | 0.0000 | 0.0000 | N/A | 1.777 |

N/A for small AP indicates no labeled small boxes for the selected original-pixel bin or no reported support.

[Three-seed mean and sample SD](seed-summary.json) · [Optimizer receipts](receipts.json)
