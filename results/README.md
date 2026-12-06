# Experiment results and status

Benchmark tables are populated from completed evaluation reports. Full RDD2022, individual and pooled multi-source ablations, formal transfer and CUDA speed measurements remain pending. A complete benchmark needs the full source inventory, verified capture metadata, and GPU runtime.

`training.train` produces CSV logs, loss and metric curves, and checkpoints. `evaluation.evaluate` writes `metrics.json`, precision-recall and confusion plots, and per-class AP. `evaluation.compare` writes a run table and matched-protocol mAP comparison figures.

Generated run files, raw data, and checkpoint binaries are kept outside the published source history.
