# ITS-26 · Multi-Dataset Road Damage Detection

A YOLOv8n research implementation for four road damage classes. The experiment matrix tests a stride-4 head, parameter-free attention, and weighted feature fusion under a shared dataset split. RDD2022 is the primary benchmark. RDD2020 and UAV-PDD2023 provide compatible external detection domains.

[Results and experiment status](results/README.md) · [Literature comparison](references/LITERATURE.md) · [Dataset sources and taxonomy](datasets/README.md) · [Implementation plan](docs/IMPLEMENTATION.md)

The repository includes measured CPU pilot reports for RDD2022 Czech and UAV-PDD2023 v4. The split inventory documents how many labels support each result.

![Box counts by dataset, class and split](results/pilot/inventory/split_inventory.png)

## 1. Architecture

| Variant | Detect strides (pixels) | After SPPF | Neck merges |
| --- | --- | --- | --- |
| `baseline` | 8, 16, 32 | Stock YOLOv8n | Concatenation |
| `p2` | 4, 8, 16, 32 | Stock YOLOv8n | Concatenation |
| `attention` | 8, 16, 32 | SimAM | Concatenation |
| `fusion` | 8, 16, 32 | Stock YOLOv8n | Weighted concatenation |
| `proposed` | 4, 8, 16, 32 | SimAM | Weighted concatenation |

```mermaid
flowchart LR
    I[Input image] --> B[YOLOv8n backbone]
    B --> S[SPPF and optional SimAM]
    B --> N[Top-down and bottom-up neck]
    S --> N
    N --> D[Detect at P3, P4, P5]
    N --> P[Upsample P3 and merge with backbone P2]
    B --> P
    P -. P2 variants .-> D
```

**P2.** An extra branch upsamples the stride-8 neck feature and combines it with the stride-4 backbone output. It supplies four times as many spatial cells as P3 for the same image dimensions. The stock Detect implementation sizes its classification towers from its first input. Adding a 32-channel P2 input first also reduces the shared tower width from 64 to 32 channels. The P2 ablation measures that complete head configuration.

**SimAM.** The spatial gate computes each activation's squared deviation relative to its channel's variance. It reweights the SPPF output with a sigmoid and has zero learned parameters.

**Fusion.** Each merge learns one scalar logit per input. The inputs are scaled by a softmax multiplied by the number of inputs and concatenated. Zero initialization yields unit scaling. This tests static branch weighting within the original feature pyramid.

**Optimization.** All variants use the stock Ultralytics YOLOv8 detection loss. The default experiment uses training from scratch and matched augmentations. A separate data-view ablation tests train-only class rebalancing. Capture groups and image overlap are resolved before any train/validation/test assignment.

## 2. Install

Use Python 3.12. Run commands from the repository root. The CUDA commands target the PyTorch 2.5.1 CUDA 12.4 wheels and require a compatible NVIDIA driver. To run on CPU, replace `cu124` in the wheel URL with `cpu`, then use `--device cpu` in training and evaluation. On Linux, install the distribution's OpenCV system libraries if needed (on Ubuntu, `sudo apt-get install libgl1 libglib2.0-0`).

### Windows PowerShell

```powershell
git clone https://github.com/mawaisashraf3/ITS-26.git
Set-Location ITS-26
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m scripts.check_environment
python -m pytest -q
```

Use `./.venv/Scripts/python.exe` in place of `python` if activation is disabled. If pytest cannot access its default temporary folder, specify a fresh directory with `python -m pytest -q --basetemp .test-tmp`.

### Linux Bash

```bash
git clone https://github.com/mawaisashraf3/ITS-26.git
cd ITS-26
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m scripts.check_environment
python -m pytest -q
```

Conda users can run `conda env create -f environment.yml` and `conda activate its26`, then use the same two pip commands.

## 3. Obtain and inspect data

Download the original releases from the [dataset register](datasets/README.md). Extract each into a separate directory and keep the original images and XML. The commands below work in PowerShell and Bash.

```sh
python -m scripts.fetch_rdd2022 Czech datasets/raw/czech.zip
tar -xf datasets/raw/czech.zip -C datasets/raw
python -m scripts.fetch_uav_pilot datasets/raw/uav-pilot --count 96 --group-csv datasets/raw/uav-pilot-groups.csv
python -m data.prepare --source rdd2022=datasets/raw/Czech --source uav-pdd2023=datasets/raw/uav-pilot --output datasets/prepared/road-pilot --capture-csv datasets/raw/uav-pilot-groups.csv --allow-provisional --limit 96 --skip-invalid
```

To audit multiple complete sources, gather capture metadata first. This example assumes the source directories exist and the CSV covers the accepted images across every source.

```sh
python -m data.prepare --source rdd2022=datasets/raw/RDD2022 --source rdd2020=datasets/raw/RDD2020 --source uav-pdd2023=datasets/raw/UAV-PDD2023 --output datasets/prepared/road --capture-csv datasets/raw/capture-groups.csv --balance 4
```

Run `python -m scripts.summarize_dataset --audit datasets/prepared/road/audit.json --output results/dataset-inventory` for per-source image and class counts. The generated `audit.json` contains source paths, matched and skipped labels, per-image hashes, candidate duplicate edges, capture groups, and split decisions. Review the report and class support before running a benchmark. Prepared directories are write-once. Use a fresh output directory for another split or annotation policy.

## 4. Train and resume

```sh
python -m training.train --variant baseline --data datasets/prepared/road/rdd2022.yaml --name rdd2022-baseline-example-s26 --device 0 --epochs 100 --imgsz 640 --batch 16 --seed 26
python -m training.train --resume results/runs/rdd2022-baseline-example-s26/weights/last.pt --device 0
```

`configs/training.yaml` controls augmentation, optimizer, loss defaults inherited from Ultralytics, and mixed precision. Pass `--settings` for another training configuration. Checkpoint resume applies to an interrupted run with saved optimizer state. Ultralytics strips optimizer state when finalizing a run. Each run stores resolved arguments, input hashes, environment and seed, training/validation curves, `results.csv` and weights in its run directory.

## 5. Evaluate, ablate and compare

```sh
python -m evaluation.evaluate --weights results/runs/rdd2022-baseline-example-s26/weights/best.pt --data datasets/prepared/road/rdd2022.yaml --output results/reports/rdd2022-baseline-example-s26 --device 0 --imgsz 640 --batch 16
python -m experiments.matrix --prepared datasets/prepared/road --output results/benchmark --train-views rdd2022 rdd2020 uav-pdd2023 pooled --test-views rdd2022 rdd2020 uav-pdd2023 --device 0
python -m experiments.matrix --prepared datasets/prepared/road --output results/balance-ablation --train-views rdd2022 rdd2022-balanced --test-views rdd2022 --variants proposed --device 0
python -m evaluation.compare --reports results/benchmark/reports --output results/benchmark/summary
```

For the matrix, start with a fresh output or choose distinct run names. The default seed set is 26, 42, 97 and is held constant across variants. Each report records precision, recall and macro F1 at Ultralytics' F1-selected operating point, mAP50, mAP50–95, AP per observed class, inference-graph parameter count after Conv–BatchNorm fusion and checkpoint bytes. Ultralytics exports precision-recall curves and confusion matrices. Classes absent from the ground truth receive a null per-class AP when appropriate.

Forward-pass timing uses Ultralytics' validation profiling. The separate end-to-end benchmark uses batch-one file decoding, preprocessing, inference and postprocessing after warmup. Compare throughput only with matching hardware, resolution, device mode and timing method. Cross-dataset comparisons use the same positive class meanings and the same original split audit. For a direct cross-source command, add `--exclude-source` with the checkpoint's training release to filter overlapping target groups.

## 6. Run the application

```sh
python -m streamlit run application/app.py
```

The dashboard reads `results/runs/*/weights/best.pt`, local `results/weights/*.pt` and `results/reports/**/metrics.json`. Set `ITS26_RESULTS` to point to a different results directory. To review the benchmark folder, use `$env:ITS26_RESULTS = "results/benchmark"` in PowerShell or `export ITS26_RESULTS=results/benchmark` in Bash before starting Streamlit. Load checkpoints produced by this project or from a trusted source, since PyTorch checkpoints can contain executable pickle objects. The app uses locally available trained checkpoints, compares up to two models on a still image, and exports annotated PNGs and H.264 MP4s. Video export processes each frame and produces a silent video. Confidence sets the minimum score and NMS IoU sets the box-suppression overlap threshold.

## 7. Verification

The Windows CPU run passed all 15 automated tests. The Streamlit dashboard rendered the measured reports, and a locally trained checkpoint was used to verify PNG export and a three-frame H.264 MP4 export. CUDA execution and Linux runtime tests remain pending.

## 8. Repository layout

| Directory | Contents |
| --- | --- |
| `configs/` | Experiment settings and five architecture graphs |
| `data/`, `datasets/` | VOC preparation, overlap audit, taxonomy and dataset register |
| `models/`, `training/` | Modules, trainer and checkpoint entry points |
| `evaluation/`, `experiments/` | Metrics, figures and experiment matrix |
| `results/`, `application/` | Report artifacts, status and Streamlit UI |
| `references/`, `docs/` | Literature table and project plan |
| `scripts/`, `tests/` | Dataset download, environment checks and automated tests |
