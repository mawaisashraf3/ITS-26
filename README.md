# ITS-26 · Multi-Dataset Road Damage Detection

A PyTorch and YOLOv8 research implementation for four road damage classes. Compare YOLOv8n and YOLOv8s with independent stride-4, attention, reconstruction, feature fusion and sampling variants. RDD2022 is the primary benchmark. RDD2020 and UAV-PDD2023 provide compatible external detection domains.

[Results and experiment status](results/README.md) · [Literature comparison](references/LITERATURE.md) · [Dataset sources and taxonomy](datasets/README.md) · [Inspection workflow](docs/INSPECTION_WORKFLOW.md) · [Critical analysis and diagnostics](docs/CRITICAL_ANALYSIS.md)

[Architecture and results gallery](#architecture-and-results-gallery) · [Research protocol and exact commands](docs/RESEARCH_PROTOCOL.md) · [Reproduce the figures](docs/FIGURE_GALLERY.md) · [Updated CPU ablations](results/research-update/README.md)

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

**P2.** An extra branch upsamples the stride-8 neck feature and combines it with the stride-4 backbone output. It supplies four times as many spatial cells as P3 for the same image dimensions. The stock Detect implementation sizes its classification towers from its first input. Adding a 32-channel P2 input first also reduces the shared tower width from 64 to 32 channels. The P2 pilot measures that complete head configuration. Optional `p2-matched` and `proposed-matched` configs retain the original P3–P5 tower shapes. The default matrix still reproduces the five pilot variants.

**SimAM.** The spatial gate computes each activation's squared deviation relative to its channel's variance. It reweights the SPPF output with a sigmoid and has zero learned parameters.

**Fusion.** Each merge learns one scalar logit per input. The inputs are scaled by a softmax multiplied by the number of inputs and concatenated. Zero initialization yields unit scaling. This tests static branch weighting within the original feature pyramid.

**Optimization.** The main matrix uses the stock CIoU, BCE and DFL objective. The YAML plan also includes controlled MPDIoU, focal and class-weighted experiments. A separate data-view ablation tests train-only class rebalancing. Capture groups and image overlap are resolved before dataset assignment. [Independent variants, initialization and protocol](docs/RESEARCH_PROTOCOL.md).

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
python -m training.train --variant baseline --data datasets/prepared/road/rdd2022.yaml --name rdd2022-baseline-example-s42 --device 0 --epochs 100 --imgsz 640 --batch 8 --seed 42
python -m training.train --resume results/runs/rdd2022-baseline-example-s42/weights/last.pt --device 0
```

`configs/training.yaml` controls SGD, loss weights, mixed precision and augmentation. Pass `--settings` for another configuration or `--weights` with a trusted local YOLOv8 initialization checkpoint. Resume applies to an interrupted run with saved optimizer state. Each run stores resolved arguments, input hashes, iteration and optimizer-step counts, training curves, `results.csv` and weights.

## 5. Evaluate, ablate and compare

```sh
python -m evaluation.evaluate --weights results/runs/rdd2022-baseline-example-s42/weights/best.pt --data datasets/prepared/road/rdd2022.yaml --output results/reports/rdd2022-baseline-example-s42 --device 0 --imgsz 640 --batch 8 --small-ap
python -m experiments.matrix --prepared datasets/prepared/road --output results/benchmark --train-views rdd2022 rdd2020 uav-pdd2023 pooled --test-views rdd2022 rdd2020 uav-pdd2023 --device 0
python -m experiments.matrix --prepared datasets/prepared/road --output results/balance-ablation --train-views rdd2022 rdd2022-balanced --test-views rdd2022 --variants proposed --device 0
python -m evaluation.compare --reports results/benchmark/reports --output results/benchmark/summary
```

For the matrix, start with a fresh output or choose distinct run names. The default seed set is 42, 43, 44. Each report records precision, recall and macro F1 at Ultralytics' F1-selected operating point, mAP50, mAP50–95, AP per observed class, approximate GFLOPs, fused parameter count and checkpoint bytes. `--small-ap` computes area-restricted AP in original pixel coordinates. Ultralytics exports precision-recall curves and confusion matrices. A class with zero ground-truth support receives null AP.

Forward-pass timing uses Ultralytics' validation profiling. The separate end-to-end benchmark uses batch-one file decoding, preprocessing, inference and postprocessing after warmup. Compare throughput only with matching hardware, resolution, device mode and timing method. Cross-dataset comparisons use the same positive class meanings and the same original split audit. For a direct cross-source command, add `--exclude-source` with the checkpoint's training release to filter overlapping target groups.

## 6. Run the application

```sh
python main.py
```

Submit route-tagged images and video, compare up to two checkpoints on uploaded images, then use the persistent review queue to record a human disposition. Each inspection can export annotated media, observations CSV, and provenance and review JSON together. The CLI shares the same storage and processing code.

```sh
python -m inspection.cli models
python -m inspection.cli run survey/ --route Route-17 --checkpoint runs/rdd2022-proposed-s26/weights/best.pt
python -m inspection.cli queue --status pending
```

Set `ITS26_RESULTS` to select the checkpoint and report directory and `ITS26_INSPECTIONS` to select the private SQLite and artifact store. The Checkpoints tab fingerprints locally available weights and sets a default. Video export supports frame sampling and produces a silent H.264 MP4. [Setup, batch exports, and review workflow](docs/INSPECTION_WORKFLOW.md).

## 7. Verification

Windows CPU checks exercise image and video inspection, malformed-input isolation, review conflicts and artifact downloads. An end-to-end batch used a real locally trained checkpoint with valid image and video inputs and a corrupt file. CUDA execution and Linux runtime tests remain pending. The pilot remains a smoke experiment, with zero held-out mAP at the published operating conditions. [Replayed failure analysis](docs/CRITICAL_ANALYSIS.md).

## 8. Repository layout

| Directory | Contents |
| --- | --- |
| `configs/` | Experiment settings and original and width-matched architecture graphs |
| `data/`, `datasets/` | VOC preparation, prepared-view verification, overlap audit, taxonomy and dataset register |
| `models/`, `training/` | Modules, trainer and checkpoint entry points |
| `evaluation/`, `experiments/` | Metrics, fixed-threshold diagnostics, scale audit, figures and experiment matrix |
| `results/` | Pilot measurements, scale audit and checkpoint replays |
| `application/`, `inspection/` | Streamlit views, batch CLI, inspection service, SQLite review history and exports |
| `references/`, `docs/` | Literature table and project plan |
| `gallery/` | Architecture plots, measured training panels, diagnostic replay, qualitative overlays and README generation |
| `scripts/`, `tests/` | Dataset download, environment checks and automated tests |

<!-- ITS26_GALLERY_START -->

## Architecture and results gallery

**71 original figures** including 51 drawn from training or evaluated checkpoints. The experiments use small, provisional subsets. Captions distinguish measured training and inference from architecture diagrams and label audits.

<details open>
<summary><strong>Architecture (13 figures)</strong></summary>

**Figure 1. Baseline architecture**

![Baseline architecture](results/gallery/01-baseline-layer-graph.png)

Layer indices, skip connections and the Detect inputs come from the actual model configuration.

**Figure 2. Proposed architecture**

![Proposed architecture](results/gallery/02-proposed-layer-graph.png)

Layer indices, skip connections and the Detect inputs come from the actual model configuration.

**Figure 3. Proposed-Matched architecture**

![Proposed-Matched architecture](results/gallery/03-proposed-matched-layer-graph.png)

Layer indices, skip connections and the Detect inputs come from the actual model configuration.

**Figure 4. SimAM feature reweighting**

![SimAM feature reweighting](results/gallery/04-simam-flow.png)

The diagram follows the post-SPPF SimAM computation. The operation adds no trainable parameters.

**Figure 5. Weighted feature concatenation**

![Weighted feature concatenation](results/gallery/05-fusion-flow.png)

The initial weights preserve ordinary concatenation. The scalar weights are shared across spatial locations.

**Figure 6. Detection tower width and grid cells**

![Detection tower width and grid cells](results/gallery/06-head-width-and-cells.png)

Width-matched configurations retain the baseline classification-tower width while adding the stride-4 grid.

**Figure 7. Learned fusion contributions**

![Learned fusion contributions](results/gallery/07-trained-fusion-weights.png)

Normalized scalar shares recovered from the trained Czech proposed weights. These weights do not measure feature importance.

**Figure 58. Yolov8S architecture**

![Yolov8S architecture](results/gallery/58-yolov8s-layer-graph.png)

Layer indices, skip connections and the Detect inputs come from the actual model configuration.

**Figure 59. GAM channel and spatial attention**

![GAM channel and spatial attention](results/gallery/59-gam-independent-operator.png)

Source-derived diagram of an independent ITS-26 candidate. Benchmark status is documented separately.

**Figure 60. EMA attention cross-spatial weighting**

![EMA attention cross-spatial weighting](results/gallery/60-ema-independent-operator.png)

Source-derived diagram of an independent ITS-26 candidate. Benchmark status is documented separately.

**Figure 61. C2f bottleneck reconstruction**

![C2f bottleneck reconstruction](results/gallery/61-scconv-independent-operator.png)

Source-derived diagram of an independent ITS-26 candidate. Benchmark status is documented separately.

**Figure 62. GSConv and Slim-Neck**

![GSConv and Slim-Neck](results/gallery/62-gsconv-independent-operator.png)

Source-derived diagram of an independent ITS-26 candidate. Benchmark status is documented separately.

**Figure 63. Optional feature experiments**

![Optional feature experiments](results/gallery/63-optional-independent-operator.png)

Source-derived diagram of an independent ITS-26 candidate. Benchmark status is documented separately.

</details>

<details>
<summary><strong>Training and validation (16 figures)</strong></summary>

**Figure 8. Training history · pooled-baseline-s26**

![Training history · pooled-baseline-s26](results/gallery/08-pooled-baseline-s26.png)

Measured epoch-level losses, validation AP, learning rate, and elapsed time for the baseline run on pooled. Peak validation mAP@50 was 0.0000.

**Figure 9. Training history · pooled-proposed-s26**

![Training history · pooled-proposed-s26](results/gallery/09-pooled-proposed-s26.png)

Measured epoch-level losses, validation AP, learning rate, and elapsed time for the proposed run on pooled. Peak validation mAP@50 was 0.0000.

**Figure 10. Training history · rdd2022-attention-s26**

![Training history · rdd2022-attention-s26](results/gallery/10-rdd2022-attention-s26.png)

Measured epoch-level losses, validation AP, learning rate, and elapsed time for the attention run on rdd2022. Peak validation mAP@50 was 0.0000.

**Figure 11. Training history · rdd2022-balanced-proposed-s26**

![Training history · rdd2022-balanced-proposed-s26](results/gallery/11-rdd2022-balanced-proposed-s26.png)

Measured epoch-level losses, validation AP, learning rate, and elapsed time for the proposed run on rdd2022-balanced. Peak validation mAP@50 was 0.0000.

**Figure 12. Training history · rdd2022-baseline-s26**

![Training history · rdd2022-baseline-s26](results/gallery/12-rdd2022-baseline-s26.png)

Measured epoch-level losses, validation AP, learning rate, and elapsed time for the baseline run on rdd2022. Peak validation mAP@50 was 0.0000.

**Figure 13. Training history · rdd2022-fusion-s26**

![Training history · rdd2022-fusion-s26](results/gallery/13-rdd2022-fusion-s26.png)

Measured epoch-level losses, validation AP, learning rate, and elapsed time for the fusion run on rdd2022. Peak validation mAP@50 was 0.0000.

**Figure 14. Training history · rdd2022-p2-s26**

![Training history · rdd2022-p2-s26](results/gallery/14-rdd2022-p2-s26.png)

Measured epoch-level losses, validation AP, learning rate, and elapsed time for the p2 run on rdd2022. Peak validation mAP@50 was 0.0000.

**Figure 15. Training history · rdd2022-proposed-s26**

![Training history · rdd2022-proposed-s26](results/gallery/15-rdd2022-proposed-s26.png)

Measured epoch-level losses, validation AP, learning rate, and elapsed time for the proposed run on rdd2022. Peak validation mAP@50 was 0.0000.

**Figure 16. Training history · uav-pdd2023-baseline-extended-s26**

![Training history · uav-pdd2023-baseline-extended-s26](results/gallery/16-uav-pdd2023-baseline-extended-s26.png)

Measured epoch-level losses, validation AP, learning rate, and elapsed time for the baseline run on uav-pdd2023. Peak validation mAP@50 was 0.0000.

**Figure 17. Training history · uav-pdd2023-baseline-s26**

![Training history · uav-pdd2023-baseline-s26](results/gallery/17-uav-pdd2023-baseline-s26.png)

Measured epoch-level losses, validation AP, learning rate, and elapsed time for the baseline run on uav-pdd2023. Peak validation mAP@50 was 0.0000.

**Figure 18. Training history · uav-pdd2023-proposed-dense-s26**

![Training history · uav-pdd2023-proposed-dense-s26](results/gallery/18-uav-pdd2023-proposed-dense-s26.png)

Measured epoch-level losses, validation AP, learning rate, and elapsed time for the proposed run on uav-pdd2023. Peak validation mAP@50 was 0.0000.

**Figure 19. Training history · uav-pdd2023-proposed-extended-s26**

![Training history · uav-pdd2023-proposed-extended-s26](results/gallery/19-uav-pdd2023-proposed-extended-s26.png)

Measured epoch-level losses, validation AP, learning rate, and elapsed time for the proposed run on uav-pdd2023. Peak validation mAP@50 was 0.0000.

**Figure 20. Training history · uav-pdd2023-proposed-s26**

![Training history · uav-pdd2023-proposed-s26](results/gallery/20-uav-pdd2023-proposed-s26.png)

Measured epoch-level losses, validation AP, learning rate, and elapsed time for the proposed run on uav-pdd2023. Peak validation mAP@50 was 0.0000.

**Figure 21. Training history · 320 px · uav-pdd2023-baseline-s26**

![Training history · 320 px · uav-pdd2023-baseline-s26](results/gallery/21-320-uav-pdd2023-baseline-s26.png)

Measured epoch-level losses, validation AP, learning rate, and elapsed time for the baseline run on uav-pdd2023. Peak validation mAP@50 was 0.0000.

**Figure 22. Training history · 320 px · uav-pdd2023-p2-matched-s26**

![Training history · 320 px · uav-pdd2023-p2-matched-s26](results/gallery/22-320-uav-pdd2023-p2-matched-s26.png)

Measured epoch-level losses, validation AP, learning rate, and elapsed time for the p2-matched run on uav-pdd2023. Peak validation mAP@50 was 0.0000.

**Figure 23. Training history · 320 px · uav-pdd2023-proposed-matched-s26**

![Training history · 320 px · uav-pdd2023-proposed-matched-s26](results/gallery/23-320-uav-pdd2023-proposed-matched-s26.png)

Measured epoch-level losses, validation AP, learning rate, and elapsed time for the proposed-matched run on uav-pdd2023. Peak validation mAP@50 was 0.0000.

</details>

<details>
<summary><strong>Ablations and comparisons (9 figures)</strong></summary>

**Figure 24. Five-way Czech architecture ablation**

![Five-way Czech architecture ablation](results/gallery/24-czech-ablation-metrics.png)

All five measured accuracy rows were zero on this provisional test set.

**Figure 25. Measured model and checkpoint footprint**

![Measured model and checkpoint footprint](results/gallery/25-ablation-model-footprint.png)

Parameter counts come from the fused inference graphs. The checkpoint bytes come from the actual local weight files.

**Figure 26. Czech pilot CPU timing breakdown**

![Czech pilot CPU timing breakdown](results/gallery/26-czech-runtime-breakdown.png)

Validation timings are stage measurements. Batch-one timing additionally includes file decoding and is based on eight timed images.

**Figure 27. Individual and pooled source-to-target matrix**

![Individual and pooled source-to-target matrix](results/gallery/27-source-target-matrix.png)

Cells show measured mAP@50:95. Source-to-source transfer uses the shared audit, while pooled rows evaluate held-out source views.

**Figure 28. Matched baseline and proposed validation losses**

![Matched baseline and proposed validation losses](results/gallery/28-extended-uav-validation.png)

The curves are compared under the same pilot schedule. A loss decrease alone does not establish an AP gain.

**Figure 29. Balancing ablation validation losses**

![Balancing ablation validation losses](results/gallery/29-balanced-ablation-loss.png)

Both runs share the same held-out data. The oversampling intervention changes training exposures, and both models measured zero test AP.

**Figure 30. 320 px width-controlled UAV ablation**

![320 px width-controlled UAV ablation](results/gallery/30-width-controlled-uav-ablation.png)

Baseline, width-matched P2, and width-matched proposed trained on the same UAV data and schedule. Scores are held-out smoke measurements.

**Figure 31. Final train-to-validation loss gaps**

![Final train-to-validation loss gaps](results/gallery/31-czech-loss-gaps.png)

Three measured objective gaps by architecture. The pilot sample is too small to interpret these gaps as generalization performance.

**Figure 32. 320 px width-controlled training trajectories**

![320 px width-controlled training trajectories](results/gallery/32-width-controlled-optimization.png)

The three variants share image size, dataset, seed and training schedule. Each marker is a logged epoch.

</details>

<details>
<summary><strong>Dataset and split audit (6 figures)</strong></summary>

**Figure 33. Images by split and dataset**

![Images by split and dataset](results/gallery/33-split-image-counts.png)

Counts of included records in each provisional split. The two test subsets contain 11 Czech and 15 UAV images.

**Figure 34. Held-out class support**

![Held-out class support](results/gallery/34-test-class-support.png)

Class support is counted from the ground truth. No pothole labels occur in either pilot test set.

**Figure 35. Projected box size by input resolution**

![Projected box size by input resolution](results/gallery/35-projected-box-scale.png)

The same held-out annotations are projected at 160, 320 and 640 pixels. Size bins use area cutoffs of 32² and 96² pixels².

**Figure 36. Projected box width and height**

![Projected box width and height](results/gallery/36-box-width-height.png)

Each point is one measured ground-truth box. The log axes show very thin boxes that an area bin alone can hide.

**Figure 37. Ground-truth density per test image**

![Ground-truth density per test image](results/gallery/37-label-density.png)

Empirical distributions of annotated boxes per image, including backgrounds. Image-level samples should not be treated as independent boxes.

**Figure 38. Training-list class exposures**

![Training-list class exposures](results/gallery/38-oversampling-exposures.png)

Repeated training images increase exposure for minority classes. These counts represent list entries, with original images retained.

</details>

<details>
<summary><strong>Confidence and localization diagnostics (10 figures)</strong></summary>

**Figure 39. Precision versus confidence**

![Precision versus confidence](results/gallery/39-dense-precision.png)

Measured score groups from post-NMS predictions down to 0.0001. The axes expose the low-score region. Unsupported classes are omitted.

**Figure 40. Recall versus confidence**

![Recall versus confidence](results/gallery/40-dense-recall.png)

Measured score groups from post-NMS predictions down to 0.0001. The axes expose the low-score region. Unsupported classes are omitted.

**Figure 41. F1 versus confidence**

![F1 versus confidence](results/gallery/41-dense-f1.png)

Measured score groups from post-NMS predictions down to 0.0001. The axes expose the low-score region. Unsupported classes are omitted.

**Figure 42. Precision–recall by observed class**

![Precision–recall by observed class](results/gallery/42-dense-pr.png)

Measured score groups from post-NMS predictions down to 0.0001. The axes expose the low-score region. Unsupported classes are omitted.

**Figure 43. Best geometric overlap per target**

![Best geometric overlap per target](results/gallery/43-best-localization-overlap.png)

Each target is paired with its highest-IoU available candidate for this diagnostic. Candidate reuse is allowed here.

**Figure 44. Class and background confusion matrix**

![Class and background confusion matrix](results/gallery/44-background-confusion.png)

Unmatched predictions enter the background row and unmatched labels enter the missed column. Cell text shows raw counts.

**Figure 45. Confidence, class and IoU constraints**

![Confidence, class and IoU constraints](results/gallery/45-score-class-iou-constraints.png)

The replay changes one matching constraint at a time. Relaxed localization and class-agnostic checks are exploratory diagnostics.

**Figure 46. Aerial post-NMS confidence distributions**

![Aerial post-NMS confidence distributions](results/gallery/46-uav-score-distributions.png)

The ECDFs include actual candidates above the 0.0001 replay floor. They summarize scores independently of matching.

**Figure 47. Confidence on Czech background images**

![Confidence on Czech background images](results/gallery/47-background-max-confidence.png)

A zero means the replay emitted no candidate above the floor for that image. Backgrounds are defined by the mapped annotations.

**Figure 48. Sensitivity to the IoU match threshold**

![Sensitivity to the IoU match threshold](results/gallery/48-iou-sensitivity.png)

Greedy one-to-one match fractions are recomputed at each overlap threshold. Looser thresholds reveal coarse localization.

</details>

<details>
<summary><strong>Held-out images and activations (9 figures)</strong></summary>

**Figure 49. rdd2022 · Annotated examples**

![rdd2022 · Annotated examples](results/gallery/49-rdd2022-annotated-comparison.png)

Fixed selection by annotation count then audit ID. The panels show the five highest-scoring candidates at most. Column headings give actual totals. [RDD2022 Czech, Arya et al.](https://doi.org/10.6084/m9.figshare.21431547.v1) · resized and annotated · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

**Figure 50. rdd2022 · Background examples**

![rdd2022 · Background examples](results/gallery/50-rdd2022-background-comparison.png)

Fixed selection by annotation count then audit ID. The panels show the five highest-scoring candidates at most. Column headings give actual totals. [RDD2022 Czech, Arya et al.](https://doi.org/10.6084/m9.figshare.21431547.v1) · resized and annotated · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

**Figure 51. uav-pdd2023 · Annotated examples**

![uav-pdd2023 · Annotated examples](results/gallery/51-uav-pdd2023-annotated-comparison.png)

Fixed selection by annotation count then audit ID. The panels show the five highest-scoring candidates at most. Column headings give actual totals. [UAV-PDD2023 v4, HaoHui Yan and JunFei Zhang](https://zenodo.org/records/8429208) · resized and annotated · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Figure 52. rdd2022 ground-truth detail**

![rdd2022 ground-truth detail](results/gallery/52-rdd2022-ground-truth-atlas.png)

These are dataset annotations on selected held-out crops. Empty tiles mark classes absent from the test view. [RDD2022 Czech, Arya et al.](https://doi.org/10.6084/m9.figshare.21431547.v1) · resized and annotated · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

**Figure 53. uav-pdd2023 ground-truth detail**

![uav-pdd2023 ground-truth detail](results/gallery/53-uav-pdd2023-ground-truth-atlas.png)

These are dataset annotations on selected held-out crops. Empty tiles mark classes absent from the test view. [UAV-PDD2023 v4, HaoHui Yan and JunFei Zhang](https://zenodo.org/records/8429208) · resized and annotated · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Figure 54. Low-confidence aerial localization matches**

![Low-confidence aerial localization matches](results/gallery/54-uav-low-confidence-matches.png)

Selected actual IoU ≥ 0.50, class-correct matches provide a visual check. This intentionally selected plate does not represent typical accuracy. [UAV-PDD2023 v4, HaoHui Yan and JunFei Zhang](https://zenodo.org/records/8429208) · resized and annotated · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Figure 55. IoU on a measured prediction**

![IoU on a measured prediction](results/gallery/55-measured-iou-example.png)

An actual class-correct pair at confidence 0.00062. The normalized intersection area is 0.023382 and union 0.038610. [UAV-PDD2023 v4, HaoHui Yan and JunFei Zhang](https://zenodo.org/records/8429208) · resized and annotated · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Figure 56. Detector Grad-CAM on an aerial tile**

![Detector Grad-CAM on an aerial tile](results/gallery/56-uav-grad-cam.png)

Standard Grad-CAM uses gradients of the highest pre-NMS score for the labeled class at layer 9. Heatmaps are normalized independently. Activations do not indicate a correct detection. [UAV-PDD2023 v4, HaoHui Yan and JunFei Zhang](https://zenodo.org/records/8429208) · resized and annotated · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Figure 57. Fresh 320 px aerial overlay comparison**

![Fresh 320 px aerial overlay comparison](results/gallery/57-width-controlled-320-overlays.png)

The same label-rich held-out tiles are shown across all three freshly trained architectures. Each panel draws up to five actual candidates. [UAV-PDD2023 v4, HaoHui Yan and JunFei Zhang](https://zenodo.org/records/8429208) · resized and annotated · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

</details>

<details>
<summary><strong>Updated research protocol (8 figures)</strong></summary>

**Figure 64. Updated protocol held-out ablation**

![Updated protocol held-out ablation](results/gallery/64-updated-ablation-test.png)

The balanced baseline uses a distinct training view. Every row has the same audited Czech test list.

**Figure 65. Three-seed means and sample deviations**

![Three-seed means and sample deviations](results/gallery/65-updated-three-seed-ap.png)

Dots show seeds 42, 43 and 44. Labels show mean ± sample standard deviation on the same held-out pilot.

**Figure 66. Measured iterations, updates and class-aware sampling**

![Measured iterations, updates and class-aware sampling](results/gallery/66-updated-optimizer-steps.png)

Mini-batches come from trainer callbacks. A PyTorch optimizer post-hook counts real optimizer steps. The balanced run includes repeated training-list entries.

**Figure 67. Measured footprint and estimated FLOPs**

![Measured footprint and estimated FLOPs](results/gallery/67-updated-compute-footprint.png)

The checkpoint bytes and parameter counts are measured. THOP covers supported operators and can omit custom tensor math.

**Figure 68. Measured train and validation objective losses**

![Measured train and validation objective losses](results/gallery/68-updated-objective-losses.png)

One-epoch box, classification and distribution focal losses under the unchanged standard YOLOv8 objective.

**Figure 69. Updated CPU timing and throughput**

![Updated CPU timing and throughput](results/gallery/69-updated-cpu-inference.png)

Batch-one timing includes image decoding, prediction and post-processing. This small run provides no accelerator benchmark.

**Figure 70. Per-class AP and test support**

![Per-class AP and test support](results/gallery/70-updated-per-class-ap.png)

Absent classes have undefined AP. The values for D00 and D20 are measured on four and three labeled boxes respectively.

**Figure 71. Held-out evaluation runtime breakdown**

![Held-out evaluation runtime breakdown](results/gallery/71-updated-profile-breakdown.png)

Ultralytics measured each stage on the 11-image test list. The separate batch-one benchmark includes file decoding.

</details>

[Source manifest and SHA-256 hashes](results/gallery/manifest.json)

<!-- ITS26_GALLERY_END -->
