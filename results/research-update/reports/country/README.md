# CPU pilot · country

These held-out measurements use one epoch from scratch, 160-pixel inputs, and seed 42.

| Fit | Evaluation | Variant | Objective | Images | mAP@50 | mAP@50:95 | Small AP |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| [rdd2022-czech](rdd2022-czech-baseline-s42-to-rdd2022-czech/metrics.json) | rdd2022-czech | baseline | standard | 15 | 0.0000 | 0.0000 | 0.0000 |
| [rdd2022-czech](rdd2022-czech-baseline-s42-to-rdd2022-india/metrics.json) | rdd2022-india | baseline | standard | 13 | 0.0000 | 0.0000 | N/A |
| [rdd2022-india](rdd2022-india-baseline-s42-to-rdd2022-czech/metrics.json) | rdd2022-czech | baseline | standard | 15 | 0.0000 | 0.0000 | 0.0000 |
| [rdd2022-india](rdd2022-india-baseline-s42-to-rdd2022-india/metrics.json) | rdd2022-india | baseline | standard | 13 | 0.0000 | 0.0000 | N/A |

N/A indicates the small-object AP has no ground-truth support.
The report JSON records class support and whether transfer excluded source groups.
