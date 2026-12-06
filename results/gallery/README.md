## Architecture and results gallery

**71 original figures** including 51 drawn from training or evaluated checkpoints. The experiments use small, provisional subsets. Captions distinguish measured training and inference from architecture diagrams and label audits.

### Architecture

**Figure 1. Baseline architecture**

![Baseline architecture](01-baseline-layer-graph.png)

Layer indices, skip connections and the Detect inputs come from the actual model configuration.

**Figure 2. Proposed architecture**

![Proposed architecture](02-proposed-layer-graph.png)

Layer indices, skip connections and the Detect inputs come from the actual model configuration.

**Figure 3. Proposed-Matched architecture**

![Proposed-Matched architecture](03-proposed-matched-layer-graph.png)

Layer indices, skip connections and the Detect inputs come from the actual model configuration.

**Figure 4. SimAM feature reweighting**

![SimAM feature reweighting](04-simam-flow.png)

The diagram follows the post-SPPF SimAM computation. The operation adds no trainable parameters.

**Figure 5. Weighted feature concatenation**

![Weighted feature concatenation](05-fusion-flow.png)

The initial weights preserve ordinary concatenation. The scalar weights are shared across spatial locations.

**Figure 6. Detection tower width and grid cells**

![Detection tower width and grid cells](06-head-width-and-cells.png)

Width-matched configurations retain the baseline classification-tower width while adding the stride-4 grid.

**Figure 7. Learned fusion contributions**

![Learned fusion contributions](07-trained-fusion-weights.png)

Normalized scalar shares recovered from the trained Czech proposed weights. These weights do not measure feature importance.

**Figure 58. Yolov8S architecture**

![Yolov8S architecture](58-yolov8s-layer-graph.png)

Layer indices, skip connections and the Detect inputs come from the actual model configuration.

**Figure 59. GAM channel and spatial attention**

![GAM channel and spatial attention](59-gam-independent-operator.png)

Source-derived diagram of an independent ITS-26 candidate. Benchmark status is documented separately.

**Figure 60. EMA attention cross-spatial weighting**

![EMA attention cross-spatial weighting](60-ema-independent-operator.png)

Source-derived diagram of an independent ITS-26 candidate. Benchmark status is documented separately.

**Figure 61. C2f bottleneck reconstruction**

![C2f bottleneck reconstruction](61-scconv-independent-operator.png)

Source-derived diagram of an independent ITS-26 candidate. Benchmark status is documented separately.

**Figure 62. GSConv and Slim-Neck**

![GSConv and Slim-Neck](62-gsconv-independent-operator.png)

Source-derived diagram of an independent ITS-26 candidate. Benchmark status is documented separately.

**Figure 63. Optional feature experiments**

![Optional feature experiments](63-optional-independent-operator.png)

Source-derived diagram of an independent ITS-26 candidate. Benchmark status is documented separately.

### Training and validation

**Figure 8. Training history · pooled-baseline-s26**

![Training history · pooled-baseline-s26](08-pooled-baseline-s26.png)

Measured epoch-level losses, validation AP, learning rate, and elapsed time for the baseline run on pooled. Peak validation mAP@50 was 0.0000.

**Figure 9. Training history · pooled-proposed-s26**

![Training history · pooled-proposed-s26](09-pooled-proposed-s26.png)

Measured epoch-level losses, validation AP, learning rate, and elapsed time for the proposed run on pooled. Peak validation mAP@50 was 0.0000.

**Figure 10. Training history · rdd2022-attention-s26**

![Training history · rdd2022-attention-s26](10-rdd2022-attention-s26.png)

Measured epoch-level losses, validation AP, learning rate, and elapsed time for the attention run on rdd2022. Peak validation mAP@50 was 0.0000.

**Figure 11. Training history · rdd2022-balanced-proposed-s26**

![Training history · rdd2022-balanced-proposed-s26](11-rdd2022-balanced-proposed-s26.png)

Measured epoch-level losses, validation AP, learning rate, and elapsed time for the proposed run on rdd2022-balanced. Peak validation mAP@50 was 0.0000.

**Figure 12. Training history · rdd2022-baseline-s26**

![Training history · rdd2022-baseline-s26](12-rdd2022-baseline-s26.png)

Measured epoch-level losses, validation AP, learning rate, and elapsed time for the baseline run on rdd2022. Peak validation mAP@50 was 0.0000.

**Figure 13. Training history · rdd2022-fusion-s26**

![Training history · rdd2022-fusion-s26](13-rdd2022-fusion-s26.png)

Measured epoch-level losses, validation AP, learning rate, and elapsed time for the fusion run on rdd2022. Peak validation mAP@50 was 0.0000.

**Figure 14. Training history · rdd2022-p2-s26**

![Training history · rdd2022-p2-s26](14-rdd2022-p2-s26.png)

Measured epoch-level losses, validation AP, learning rate, and elapsed time for the p2 run on rdd2022. Peak validation mAP@50 was 0.0000.

**Figure 15. Training history · rdd2022-proposed-s26**

![Training history · rdd2022-proposed-s26](15-rdd2022-proposed-s26.png)

Measured epoch-level losses, validation AP, learning rate, and elapsed time for the proposed run on rdd2022. Peak validation mAP@50 was 0.0000.

**Figure 16. Training history · uav-pdd2023-baseline-extended-s26**

![Training history · uav-pdd2023-baseline-extended-s26](16-uav-pdd2023-baseline-extended-s26.png)

Measured epoch-level losses, validation AP, learning rate, and elapsed time for the baseline run on uav-pdd2023. Peak validation mAP@50 was 0.0000.

**Figure 17. Training history · uav-pdd2023-baseline-s26**

![Training history · uav-pdd2023-baseline-s26](17-uav-pdd2023-baseline-s26.png)

Measured epoch-level losses, validation AP, learning rate, and elapsed time for the baseline run on uav-pdd2023. Peak validation mAP@50 was 0.0000.

**Figure 18. Training history · uav-pdd2023-proposed-dense-s26**

![Training history · uav-pdd2023-proposed-dense-s26](18-uav-pdd2023-proposed-dense-s26.png)

Measured epoch-level losses, validation AP, learning rate, and elapsed time for the proposed run on uav-pdd2023. Peak validation mAP@50 was 0.0000.

**Figure 19. Training history · uav-pdd2023-proposed-extended-s26**

![Training history · uav-pdd2023-proposed-extended-s26](19-uav-pdd2023-proposed-extended-s26.png)

Measured epoch-level losses, validation AP, learning rate, and elapsed time for the proposed run on uav-pdd2023. Peak validation mAP@50 was 0.0000.

**Figure 20. Training history · uav-pdd2023-proposed-s26**

![Training history · uav-pdd2023-proposed-s26](20-uav-pdd2023-proposed-s26.png)

Measured epoch-level losses, validation AP, learning rate, and elapsed time for the proposed run on uav-pdd2023. Peak validation mAP@50 was 0.0000.

**Figure 21. Training history · 320 px · uav-pdd2023-baseline-s26**

![Training history · 320 px · uav-pdd2023-baseline-s26](21-320-uav-pdd2023-baseline-s26.png)

Measured epoch-level losses, validation AP, learning rate, and elapsed time for the baseline run on uav-pdd2023. Peak validation mAP@50 was 0.0000.

**Figure 22. Training history · 320 px · uav-pdd2023-p2-matched-s26**

![Training history · 320 px · uav-pdd2023-p2-matched-s26](22-320-uav-pdd2023-p2-matched-s26.png)

Measured epoch-level losses, validation AP, learning rate, and elapsed time for the p2-matched run on uav-pdd2023. Peak validation mAP@50 was 0.0000.

**Figure 23. Training history · 320 px · uav-pdd2023-proposed-matched-s26**

![Training history · 320 px · uav-pdd2023-proposed-matched-s26](23-320-uav-pdd2023-proposed-matched-s26.png)

Measured epoch-level losses, validation AP, learning rate, and elapsed time for the proposed-matched run on uav-pdd2023. Peak validation mAP@50 was 0.0000.

### Ablations and comparisons

**Figure 24. Five-way Czech architecture ablation**

![Five-way Czech architecture ablation](24-czech-ablation-metrics.png)

All five measured accuracy rows were zero on this provisional test set.

**Figure 25. Measured model and checkpoint footprint**

![Measured model and checkpoint footprint](25-ablation-model-footprint.png)

Parameter counts come from the fused inference graphs. The checkpoint bytes come from the actual local weight files.

**Figure 26. Czech pilot CPU timing breakdown**

![Czech pilot CPU timing breakdown](26-czech-runtime-breakdown.png)

Validation timings are stage measurements. Batch-one timing additionally includes file decoding and is based on eight timed images.

**Figure 27. Individual and pooled source-to-target matrix**

![Individual and pooled source-to-target matrix](27-source-target-matrix.png)

Cells show measured mAP@50:95. Source-to-source transfer uses the shared audit, while pooled rows evaluate held-out source views.

**Figure 28. Matched baseline and proposed validation losses**

![Matched baseline and proposed validation losses](28-extended-uav-validation.png)

The curves are compared under the same pilot schedule. A loss decrease alone does not establish an AP gain.

**Figure 29. Balancing ablation validation losses**

![Balancing ablation validation losses](29-balanced-ablation-loss.png)

Both runs share the same held-out data. The oversampling intervention changes training exposures, and both models measured zero test AP.

**Figure 30. 320 px width-controlled UAV ablation**

![320 px width-controlled UAV ablation](30-width-controlled-uav-ablation.png)

Baseline, width-matched P2, and width-matched proposed trained on the same UAV data and schedule. Scores are held-out smoke measurements.

**Figure 31. Final train-to-validation loss gaps**

![Final train-to-validation loss gaps](31-czech-loss-gaps.png)

Three measured objective gaps by architecture. The pilot sample is too small to interpret these gaps as generalization performance.

**Figure 32. 320 px width-controlled training trajectories**

![320 px width-controlled training trajectories](32-width-controlled-optimization.png)

The three variants share image size, dataset, seed and training schedule. Each marker is a logged epoch.

### Dataset and split audit

**Figure 33. Images by split and dataset**

![Images by split and dataset](33-split-image-counts.png)

Counts of included records in each provisional split. The two test subsets contain 11 Czech and 15 UAV images.

**Figure 34. Held-out class support**

![Held-out class support](34-test-class-support.png)

Class support is counted from the ground truth. No pothole labels occur in either pilot test set.

**Figure 35. Projected box size by input resolution**

![Projected box size by input resolution](35-projected-box-scale.png)

The same held-out annotations are projected at 160, 320 and 640 pixels. Size bins use area cutoffs of 32² and 96² pixels².

**Figure 36. Projected box width and height**

![Projected box width and height](36-box-width-height.png)

Each point is one measured ground-truth box. The log axes show very thin boxes that an area bin alone can hide.

**Figure 37. Ground-truth density per test image**

![Ground-truth density per test image](37-label-density.png)

Empirical distributions of annotated boxes per image, including backgrounds. Image-level samples should not be treated as independent boxes.

**Figure 38. Training-list class exposures**

![Training-list class exposures](38-oversampling-exposures.png)

Repeated training images increase exposure for minority classes. These counts represent list entries, with original images retained.

### Confidence and localization diagnostics

**Figure 39. Precision versus confidence**

![Precision versus confidence](39-dense-precision.png)

Measured score groups from post-NMS predictions down to 0.0001. The axes expose the low-score region. Unsupported classes are omitted.

**Figure 40. Recall versus confidence**

![Recall versus confidence](40-dense-recall.png)

Measured score groups from post-NMS predictions down to 0.0001. The axes expose the low-score region. Unsupported classes are omitted.

**Figure 41. F1 versus confidence**

![F1 versus confidence](41-dense-f1.png)

Measured score groups from post-NMS predictions down to 0.0001. The axes expose the low-score region. Unsupported classes are omitted.

**Figure 42. Precision–recall by observed class**

![Precision–recall by observed class](42-dense-pr.png)

Measured score groups from post-NMS predictions down to 0.0001. The axes expose the low-score region. Unsupported classes are omitted.

**Figure 43. Best geometric overlap per target**

![Best geometric overlap per target](43-best-localization-overlap.png)

Each target is paired with its highest-IoU available candidate for this diagnostic. Candidate reuse is allowed here.

**Figure 44. Class and background confusion matrix**

![Class and background confusion matrix](44-background-confusion.png)

Unmatched predictions enter the background row and unmatched labels enter the missed column. Cell text shows raw counts.

**Figure 45. Confidence, class and IoU constraints**

![Confidence, class and IoU constraints](45-score-class-iou-constraints.png)

The replay changes one matching constraint at a time. Relaxed localization and class-agnostic checks are exploratory diagnostics.

**Figure 46. Aerial post-NMS confidence distributions**

![Aerial post-NMS confidence distributions](46-uav-score-distributions.png)

The ECDFs include actual candidates above the 0.0001 replay floor. They summarize scores independently of matching.

**Figure 47. Confidence on Czech background images**

![Confidence on Czech background images](47-background-max-confidence.png)

A zero means the replay emitted no candidate above the floor for that image. Backgrounds are defined by the mapped annotations.

**Figure 48. Sensitivity to the IoU match threshold**

![Sensitivity to the IoU match threshold](48-iou-sensitivity.png)

Greedy one-to-one match fractions are recomputed at each overlap threshold. Looser thresholds reveal coarse localization.

### Held-out images and activations

**Figure 49. rdd2022 · Annotated examples**

![rdd2022 · Annotated examples](49-rdd2022-annotated-comparison.png)

Fixed selection by annotation count then audit ID. The panels show the five highest-scoring candidates at most. Column headings give actual totals. [RDD2022 Czech, Arya et al.](https://doi.org/10.6084/m9.figshare.21431547.v1) · resized and annotated · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

**Figure 50. rdd2022 · Background examples**

![rdd2022 · Background examples](50-rdd2022-background-comparison.png)

Fixed selection by annotation count then audit ID. The panels show the five highest-scoring candidates at most. Column headings give actual totals. [RDD2022 Czech, Arya et al.](https://doi.org/10.6084/m9.figshare.21431547.v1) · resized and annotated · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

**Figure 51. uav-pdd2023 · Annotated examples**

![uav-pdd2023 · Annotated examples](51-uav-pdd2023-annotated-comparison.png)

Fixed selection by annotation count then audit ID. The panels show the five highest-scoring candidates at most. Column headings give actual totals. [UAV-PDD2023 v4, HaoHui Yan and JunFei Zhang](https://zenodo.org/records/8429208) · resized and annotated · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Figure 52. rdd2022 ground-truth detail**

![rdd2022 ground-truth detail](52-rdd2022-ground-truth-atlas.png)

These are dataset annotations on selected held-out crops. Empty tiles mark classes absent from the test view. [RDD2022 Czech, Arya et al.](https://doi.org/10.6084/m9.figshare.21431547.v1) · resized and annotated · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

**Figure 53. uav-pdd2023 ground-truth detail**

![uav-pdd2023 ground-truth detail](53-uav-pdd2023-ground-truth-atlas.png)

These are dataset annotations on selected held-out crops. Empty tiles mark classes absent from the test view. [UAV-PDD2023 v4, HaoHui Yan and JunFei Zhang](https://zenodo.org/records/8429208) · resized and annotated · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Figure 54. Low-confidence aerial localization matches**

![Low-confidence aerial localization matches](54-uav-low-confidence-matches.png)

Selected actual IoU ≥ 0.50, class-correct matches provide a visual check. This intentionally selected plate does not represent typical accuracy. [UAV-PDD2023 v4, HaoHui Yan and JunFei Zhang](https://zenodo.org/records/8429208) · resized and annotated · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Figure 55. IoU on a measured prediction**

![IoU on a measured prediction](55-measured-iou-example.png)

An actual class-correct pair at confidence 0.00062. The normalized intersection area is 0.023382 and union 0.038610. [UAV-PDD2023 v4, HaoHui Yan and JunFei Zhang](https://zenodo.org/records/8429208) · resized and annotated · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Figure 56. Detector Grad-CAM on an aerial tile**

![Detector Grad-CAM on an aerial tile](56-uav-grad-cam.png)

Standard Grad-CAM uses gradients of the highest pre-NMS score for the labeled class at layer 9. Heatmaps are normalized independently. Activations do not indicate a correct detection. [UAV-PDD2023 v4, HaoHui Yan and JunFei Zhang](https://zenodo.org/records/8429208) · resized and annotated · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Figure 57. Fresh 320 px aerial overlay comparison**

![Fresh 320 px aerial overlay comparison](57-width-controlled-320-overlays.png)

The same label-rich held-out tiles are shown across all three freshly trained architectures. Each panel draws up to five actual candidates. [UAV-PDD2023 v4, HaoHui Yan and JunFei Zhang](https://zenodo.org/records/8429208) · resized and annotated · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

### Updated research protocol

**Figure 64. Updated protocol held-out ablation**

![Updated protocol held-out ablation](64-updated-ablation-test.png)

The balanced baseline uses a distinct training view. Every row has the same audited Czech test list.

**Figure 65. Three-seed means and sample deviations**

![Three-seed means and sample deviations](65-updated-three-seed-ap.png)

Dots show seeds 42, 43 and 44. Labels show mean ± sample standard deviation on the same held-out pilot.

**Figure 66. Measured iterations, updates and class-aware sampling**

![Measured iterations, updates and class-aware sampling](66-updated-optimizer-steps.png)

Mini-batches come from trainer callbacks. A PyTorch optimizer post-hook counts real optimizer steps. The balanced run includes repeated training-list entries.

**Figure 67. Measured footprint and estimated FLOPs**

![Measured footprint and estimated FLOPs](67-updated-compute-footprint.png)

The checkpoint bytes and parameter counts are measured. THOP covers supported operators and can omit custom tensor math.

**Figure 68. Measured train and validation objective losses**

![Measured train and validation objective losses](68-updated-objective-losses.png)

One-epoch box, classification and distribution focal losses under the unchanged standard YOLOv8 objective.

**Figure 69. Updated CPU timing and throughput**

![Updated CPU timing and throughput](69-updated-cpu-inference.png)

Batch-one timing includes image decoding, prediction and post-processing. This small run provides no accelerator benchmark.

**Figure 70. Per-class AP and test support**

![Per-class AP and test support](70-updated-per-class-ap.png)

Absent classes have undefined AP. The values for D00 and D20 are measured on four and three labeled boxes respectively.

**Figure 71. Held-out evaluation runtime breakdown**

![Held-out evaluation runtime breakdown](71-updated-profile-breakdown.png)

Ultralytics measured each stage on the 11-image test list. The separate batch-one benchmark includes file decoding.

[Source manifest and SHA-256 hashes](manifest.json)
