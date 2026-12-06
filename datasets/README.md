# Dataset sources and annotation policy

| Release | Original annotations and common mapping | Availability and terms | Role |
| --- | --- | --- | --- |
| RDD2022 | Pascal VOC boxes. D00, D10, D20 and D40 map directly. | Public official archive. The data paper specifies CC BY-SA 4.0 for released imagery. [Data paper](https://doi.org/10.1002/gdj3.260), [Figshare](https://doi.org/10.6084/m9.figshare.21431547.v1), [organizer downloads](https://github.com/sekilab/RoadDamageDetector). | Primary. Use labeled training images for internal splits. Challenge test GT is withheld. |
| RDD2020 | Pascal VOC boxes. Same four target codes. | Public Mendeley release, CC BY-NC 3.0. [Deposit and terms](https://data.mendeley.com/datasets/5ty2wb6gvg/1). | Candidate for pooled research and cross-dataset testing after global overlap audit. |
| RDD2018 | Pascal VOC boxes with eight original categories. Table 1 groups rutting, bumps, potholes and pavement separation under D40. D00/D01 and D10/D11 also distinguish crack subtypes. | Original paper and organizer archive. The lab presentation identifies its original 2018 release as CC BY-SA 4.0. Verify the terms of any mirror. [Paper](https://arxiv.org/abs/1801.09454), [organizer download](https://github.com/sekilab/RoadDamageDetector#road-damage-dataset-2018), [lab presentation](https://speakerdeck.com/tosseto/190717icc2019-mcr). | Separate native-taxonomy benchmark. The four-class importer excludes this release. A common-taxonomy derivative would require validated relabeling of D40 and an overlap audit. |
| UAV-PDD2023 v4 | VOC boxes. The sampled XML uses full labels Longitudinal crack, Transverse crack, Alligator crack and Pothole. The importer accepts those labels and their LC, TC, AC and PH aliases. OC and RP are outside the four-class target vocabulary. | Public 2.1 GB archive, CC BY 4.0. [Zenodo](https://zenodo.org/records/8429208). | External aerial domain and optional pooled view. Report aerial performance independently. |
| CRACK500 | Pixel-level crack annotations without the RDD classes. | Authors' public download link. Dataset redistribution terms were not verified. [Author repository](https://github.com/fyangneil/pavement-crack-detection). | Separate segmentation benchmark or qualitative inference gallery. |
| CFD | Pixel-level crack ground truth, including MATLAB annotations. | Public author repository. Dataset redistribution terms were not independently verified. [CrackForest](https://github.com/cuilimeng/CrackForest-dataset). | Separate segmentation benchmark or qualitative inference gallery. |
| AigleRN | Pixel-level asphalt crack ground truth. | Literature documents public benchmark use. Current access and redistribution rights at the original host were not verified. [Dataset page](https://www.irit.fr/~Sylvie.Chambon/Crack_Detection_Database.html), [benchmark description](https://www.mdpi.com/1424-8220/21/9/2902). | Separate segmentation benchmark or qualitative inference gallery. |

## Immutable conversion

Extract each release into its own directory below `datasets/raw/`. The importer recursively pairs image stems with XML stems *within each release*. Ambiguous stems abort the import. Images without XML are counted and skipped. A valid XML containing zero targets yields an empty label. Outside-taxonomy labels are counted by code and treated as background for the four-class task. Bounding boxes are checked against the decoded image and interpreted in the stored edge-coordinate convention `0 <= min < max <= dimension`. Label files contain normalized center X/Y, width and height. Source images and XML are preserved untouched.

## Split and overlap audit

Prepare all candidate sources together. Use a CSV with the header `source,image,group`. The image is a source-relative POSIX path and each capture-group ID uses a consistent namespace across all releases. Treat frames from the same route, capture sequence or physical survey group as one unit. Include documented groups for every accepted image to use strict mode.

The importer detects exact decoded RGB matches and dHash matches within the specified Hamming radius. It unions duplicate candidates with capture groups, then deterministically assigns each connected component to one of train, val or test. Exact duplicates with conflicting mapped labels are excluded from all views. Identical exact duplicates are kept once per view. The default 70/15/15 fractions are group assignment probabilities. Resulting sample counts may differ and are available in `audit.json`.

A dHash edge is a conservative grouping rule and may include unrelated images with similar thumbnail gradients. dHash may miss crops, transformed variants and different viewpoints. Review overlap edges, allocation and class coverage, particularly when one group dominates. `--allow-provisional` permits missing capture metadata and labels all resulting runs provisional. `--limit` selects the first valid pairs by path order and is intended for pipeline checks. `--skip-invalid` records conversion errors in the audit and excludes the affected images.

Source-specific views reuse the global split assignment. For transfer, train on one view and evaluate the other release's test view with that release excluded from fit. For pooled training, report each source's held-out results as pooled held-out performance. Source-to-source matrix evaluations additionally exclude target test groups represented anywhere in the training source. Different prepared audits are reported as unverified. Keep mask datasets separate and use a segmentation model or qualitative review when analyzing them.

## Class imbalance

`--balance 4` also emits `*-balanced.yaml` views. Each training image's multiplicity is based on the largest capped, square-root inverse class frequency among its labels. Validation and test lists stay identical. Multi-class samples can increase several classes simultaneously. Compare a balanced view with its unbalanced version using the same model and seed.

### Observed RDD2020/RDD2022 overlap

The Mendeley RDD2020 training archive returned a partial download. Of the 14 complete Czech JPEGs recoverable from that prefix, all 14 had matching filenames and exact decoded RGB hashes in the verified RDD2022 Czech training archive. This is a prefix check, with no estimate of the full-release duplicate rate. The prefix contained no complete paired XML set for training.
