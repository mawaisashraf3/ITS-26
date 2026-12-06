# CPU pilot · objectives

These held-out measurements use one epoch from scratch, 160-pixel inputs, and seed 42.

| Fit | Evaluation | Variant | Objective | Images | mAP@50 | mAP@50:95 | Small AP |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| [rdd2022](class-weighted/rdd2022-baseline-s42-to-rdd2022/metrics.json) | rdd2022 | baseline | class-weighted | 11 | 0.0000 | 0.0000 | N/A |
| [rdd2022](focal/rdd2022-baseline-s42-to-rdd2022/metrics.json) | rdd2022 | baseline | focal | 11 | 0.0000 | 0.0000 | N/A |
| [rdd2022](mpdiou/rdd2022-baseline-s42-to-rdd2022/metrics.json) | rdd2022 | baseline | mpdiou | 11 | 0.0000 | 0.0000 | N/A |

N/A indicates the small-object AP has no ground-truth support.
The report JSON records class support and whether transfer excluded source groups.
