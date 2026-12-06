# Research protocol and reproduction

## Benchmark design

Use one global split audit for every source and candidate in a comparison. Select the configuration on validation data and freeze it before the final test. For the final pairing, train the baseline and integrated candidate independently with seeds 42, 43 and 44. Report mean and sample standard deviation for each test metric. Treat the CPU cohorts as implementation checks. The current pilot contains two supported classes on an 11-image Czech test split, so it cannot establish an architecture ranking.

| Experiment | Change from the reference control |
| --- | --- |
| `baseline`, `yolov8s` | Native YOLOv8n and YOLOv8s capacities. |
| `p2-matched` | Stride-4 prediction while retaining the stock P3–P5 classification tower widths. This still increases feature samples and changes assignment competition. |
| `attention`, `gam`, `ema` | Independent SimAM, GAM and EMA interventions after SPPF. Compare parameter and runtime costs alongside AP. |
| `scconv` | SCConv-style spatial then channel reconstruction after a backbone C2f bottleneck. Its change in parameterization is part of the intervention. |
| `fusion`, `gsconv`, `slim-neck` | Learned weighted concatenation within PAN-FPN, GSConv bottom-up downsampling, or GSConv plus lightweight cross-stage neck blocks respectively. |
| Balanced baseline | Same YOLOv8n on the class-rebalanced training list. Report exposures and optimizer updates because replay changes the epoch budget. |
| `som`, `maf`, `wavelet` | Separate star multiplication, multidimensional fusion gates, and trainable Haar-band gains. |
| `proposed-matched` | Width-matched P2, SimAM and weighted PAN-FPN. Train-only resampling remains a separate experiment. |

The main setting uses SGD, learning rate 0.01, momentum 0.937, weight decay 0.0005, cosine decay, a three-epoch warmup, patience 40, and nominal batch 64 for accumulation. Mosaic closes for the last ten epochs. HSV, flipping, translation and scale are configurable. The pinned standard objective is CIoU, BCE and DFL at weights 7.5, 0.5 and 1.5. The MPDIoU variant swaps the aligned regression overlap term and keeps task-aligned assignment and DFL. The focal and class-weighted variants modify the classification term only. Class weights are estimated from training-list labels.

## Device and installation

Follow either the [Windows PowerShell or Linux Bash setup](../README.md#2-install). Each command below runs from the repository root with that environment active. The local run used Windows, an Intel Core i5-5300U, Python 3.12.14, PyTorch 2.5.1+cpu and Ultralytics 8.3.70. The host reported 7.88 GiB total RAM and 2.20 GiB free on the workspace drive during inspection. PyTorch reported no CUDA device or CUDA build and no NVIDIA driver query was available. CUDA memory, throughput, FP16, BF16 and Linux runtime measurements are pending.

```sh
python -m scripts.check_environment
python -m training.preflight --variant proposed-matched --device cuda:0 --sizes 640 960 1024 --batches 4 8 16 --precision fp16
```

Use the GPU probe as an initial memory estimate and check a real batch with the selected dataset. The probe itself performs a synthetic forward, backward and SGD update. FP16 uses the stock Ultralytics AMP loop. BF16 uses native CUDA autocast for the training forward and requires compatible hardware. Use `--precision fp32` for an explicit full-precision run.

## Prepare labeled and country-specific views

RDD2022 defines D00 (longitudinal crack), D10 (transverse crack), D20 (alligator crack) and D40 (pothole). The release has 47,420 images overall, with about 38,385 labeled training images. The challenge test labels remain withheld. Use only labeled data for the internal test split. [RDD2022 data paper](https://doi.org/10.1002/gdj3.260).

```sh
python -m scripts.fetch_rdd2022 Czech datasets/raw/czech.zip
python -m scripts.fetch_rdd2022 India datasets/raw/india.zip
tar -xf datasets/raw/czech.zip -C datasets/raw
tar -xf datasets/raw/india.zip -C datasets/raw
python -m data.prepare --source rdd2022-czech=datasets/raw/Czech --source rdd2022-india=datasets/raw/India --source uav-pdd2023=datasets/raw/UAV-PDD2023 --output datasets/prepared/road-countries --capture-csv datasets/raw/capture-groups.csv --split-fractions .8 .1 .1 --balance 4
```

Obtain and extract UAV-PDD2023 from Zenodo before the last command. The capture CSV uses source keys such as `rdd2022-czech` and `rdd2022-india`. Use globally consistent IDs for related capture sequences. The preparation step produces country YAMLs, an aggregate `rdd2022.yaml`, balanced training views and a `pooled.yaml`. Add `--source rdd2020=datasets/raw/RDD2020` after acquiring that release if its terms permit your use and reviewing the observed overlap. See available archives and native-taxonomy exclusions. [Dataset policy](../datasets/README.md).

## Run the benchmark

Obtain YOLOv8n and YOLOv8s weights from the official model collection and save them as `results/weights/upstream/yolov8n.pt` and `results/weights/upstream/yolov8s.pt`. Use explicit local paths to record the initialization hash and copied tensors. The model loader transfers compatible backbone and neck tensors and matches detection branches by stride. New layers are initialized by the model. The local CPU runs used scratch initialization after both upstream download endpoints were unreachable. [Official model information and weights](https://docs.ultralytics.com/models/yolov8/).

```sh
python -m experiments.research --group core --prepared datasets/prepared/road-countries --output results/research-work/core --device 0
python -m experiments.research --execute --group core --prepared datasets/prepared/road-countries --output results/research-work/core --device 0 --precision fp16 --weights-n results/weights/upstream/yolov8n.pt --weights-s results/weights/upstream/yolov8s.pt
python -m experiments.research --execute --group transfer --prepared datasets/prepared/road-countries --output results/research-work/transfer --device 0 --precision fp16 --weights-n results/weights/upstream/yolov8n.pt
python -m evaluation.compare --reports results/research-work --output results/research-work/combined
```

The same command accepts `candidates`, `loss`, `resolution` and `extended`. The 640/960/1024 and 150/200 epoch schedules are in [the plan](../configs/research-plan.yaml). Adjust batch in that YAML after the memory probe and keep it equal across compared models. Country transfer filters any target test groups represented in training. The pooled report measures each held-out dataset separately. For direct evaluation, use `evaluation.evaluate --small-ap` and set `--exclude-source` for cross-source testing.

The loader and optimizer write `training_runtime.jsonl` and `training_steps.jsonl`. For 30,708 entries on one device, nominal loader iterations are 1,920 at batch 16 and 960 at batch 32. Actual values come from the resolved loader and callbacks. The optimizer counter records real completed steps after accumulation and AMP behavior. The nominal effective batch uses the configured batch and accumulation factor. Partial batches and skipped updates can make actual work differ. An interrupted run can resume with `python -m training.train --resume PATH/last.pt --device 0` while its optimizer state is intact.

The evaluation reports include stock detector AP, per-class support, and a separate small-object AP computation. Small AP uses 101-point interpolation, IoU 0.50–0.95, a 100-candidate per-image/class limit, and original box area below 1,024 pixels². It reports null when there is no support. THOP estimates GFLOPs for supported inference operators at the reported input size. Timings include separate validator stage profiles and warmed-up end-to-end batch-one latency and FPS.

## Reproduce the updated CPU figures

Run both matrix commands into one fresh output directory. The audit uses a deterministic path-ordered 96-image subset, with a provisional split and seed-independent test list.

```sh
python -m data.prepare --source rdd2022=datasets/raw/Czech --output datasets/prepared/research-czech --limit 96 --allow-provisional --skip-invalid --balance 4
python -m experiments.matrix --prepared datasets/prepared/research-czech --output results/research-work --device cpu --settings configs/research-cpu.yaml --epochs 1 --imgsz 160 --batch 4 --train-views rdd2022 --test-views rdd2022 --variants baseline proposed-matched --seeds 42 43 44 --benchmark-frames 5 --small-ap
python -m experiments.matrix --prepared datasets/prepared/research-czech --output results/research-work --device cpu --settings configs/research-cpu.yaml --epochs 1 --imgsz 160 --batch 4 --train-views rdd2022 --test-views rdd2022 --variants yolov8s p2-matched attention scconv fusion --seeds 42 --benchmark-frames 5 --small-ap
python -m experiments.matrix --prepared datasets/prepared/research-czech --output results/research-work --device cpu --settings configs/research-cpu.yaml --epochs 1 --imgsz 160 --batch 4 --train-views rdd2022-balanced --test-views rdd2022 --variants baseline --seeds 42 --benchmark-frames 5 --small-ap
```

Start with a freshly rebuilt original gallery and a separate README copy to append charts from the updated CPU cohort. Use `python -m gallery.update --source results/research-work --published PUBLISHED_DIR --gallery GALLERY_DIR --readme README_COPY`. Run `python -m gallery.verify results/gallery --readme README.md --minimum-model 50` to verify the published archive. [Original gallery reproduction](FIGURE_GALLERY.md), [updated CPU receipts](../results/research-update/README.md).

## Reproduce the additional CPU controls

The following commands reuse the one-epoch 160-pixel protocol. Download and extract India alongside Czech as above. The published audit used 96 pairs per country. Its train/validation/test image counts were 67/14/15 for Czech and 69/14/13 for India. The audit found one perceptual candidate pair within India and no cross-country candidate pair at dHash radius four. The input limit and missing capture metadata make this a provisional transfer pilot. [Country receipts](../results/research-update/reports/country/README.md).

```sh
python -m data.prepare --source rdd2022-czech=datasets/raw/Czech --source rdd2022-india=datasets/raw/India --output datasets/prepared/research-countries --limit 96 --allow-provisional --skip-invalid
python -m experiments.matrix --prepared datasets/prepared/research-countries --output results/research-work/country-pilot --device cpu --settings configs/research-cpu.yaml --epochs 1 --imgsz 160 --batch 4 --train-views rdd2022-czech rdd2022-india --test-views rdd2022-czech rdd2022-india --variants baseline --seeds 42 --benchmark-frames 5 --small-ap
python -m experiments.matrix --prepared datasets/prepared/research-czech --output results/research-work/candidate-pilot --device cpu --settings configs/research-cpu.yaml --epochs 1 --imgsz 160 --batch 4 --train-views rdd2022 --test-views rdd2022 --variants gam ema gsconv slim-neck som maf wavelet --seeds 42 --benchmark-frames 5 --small-ap
```

For each of `mpdiou`, `focal` and `class-weighted`, replace `OBJECTIVE` in both positions below. The standard loss control is already in the Czech cohort under the same optimizer, seed and evaluation settings.

```sh
python -m experiments.matrix --prepared datasets/prepared/research-czech --output results/research-work/loss-pilot/OBJECTIVE --device cpu --settings configs/research-cpu.yaml --epochs 1 --imgsz 160 --batch 4 --train-views rdd2022 --test-views rdd2022 --variants baseline --seeds 42 --benchmark-frames 5 --small-ap --loss OBJECTIVE
python -m experiments.archive_pilots --work results/research-work --destination PUBLISHED_DIR
```

## Application

Launch `python main.py` or `python -m streamlit run application/app.py`. Use the Checkpoints tab to inspect fingerprints and choose a default from locally trained weights. The dashboard reads published result receipts even if their original local checkpoints are unavailable. The batch CLI and Streamlit share inspection storage and export logic. [Application workflow](INSPECTION_WORKFLOW.md).
