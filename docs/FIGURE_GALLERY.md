# Training and evaluation figure gallery

The repository [main page](../README.md#architecture-and-results-gallery) embeds the captioned gallery. The [full gallery](../results/gallery/README.md) presents the same images in order. The [manifest](../results/gallery/manifest.json) records each figure's caption, source inputs, imagery attribution, SHA-256, and whether it comes from training or from evaluation of a trained checkpoint.

## Evidence in the figures

| Section | Measured input or code source |
| --- | --- |
| Architecture | Layer dependencies and channel sizes from model YAML and instantiated network graphs. The learned fusion figure reads the scalar weights of a trained checkpoint. |
| Training and validation | One panel set per completed fit. Losses, validation AP, learning rate and elapsed time come from epoch CSV logs. |
| Ablations and comparisons | Original 160-pixel pilot reports and the fresh 320-pixel matched-width baseline, P2 and proposed ablation. Use the checkpoint and dataset provenance when comparing CPU measurements. |
| Dataset and split audit | Audited memberships, ground-truth size and class support, backgrounds, and training-list exposures. |
| Confidence and localization | Actual checkpoint replays down to confidence 0.0001, with IoU and confidence threshold sweeps, fixed-match PR, and a background-aware confusion matrix. This diagnostic replay uses the default 300 output candidates per image. |
| Held-out images and activations | Actual labels and predictions on selected test images, cropped matches, an IoU example, and standard Grad-CAM. Each source image and checkpoint is identified in the manifest. |
| Updated research protocol | Czech CPU ablations, three independent seeds per baseline and integrated candidate, optimizer step counts, per-class AP with class support, and timing breakdowns. [Receipts and reproduction](RESEARCH_PROTOCOL.md#reproduce-the-updated-cpu-figures). |

The fresh ablation uses one seed, six CPU epochs from scratch, and the same provisional UAV-PDD2023 split. Its matched P2 and proposed variants retain baseline P3–P5 classification-tower widths. All three fresh models measured zero held-out mAP on 15 aerial tiles. [Measured ablation table](../results/gallery-320/README.md). The 160- and 320-pixel runs used different training schedules and are documented as separate protocols. Qualitative panels are selected for explanation. The article figures supplied for visual direction are separate from these exports.

Replayed precision and recall use class-aware, one-to-one greedy matching over scored predictions. Tied scores share one operating point. Class-agnostic plots explicitly label that alternative. The replay figures do not replace the Ultralytics test AP measurements. A low-confidence matched example is qualitative evidence, and the confidence score and full candidate burden remain visible in the diagnostics.

Dataset imagery thumbnails are resized, cropped or annotated and carry their source credits and applicable license in each caption. RDD2022 imagery uses CC BY-SA 4.0 and UAV-PDD2023 v4 uses CC BY 4.0. [RDD2022 organizer and license](https://github.com/sekilab/RoadDamageDetector#license), [UAV-PDD2023 v4 record](https://zenodo.org/records/8429208).

## Rebuild

Prepare the two datasets and the balanced view using the [main README](../README.md#3-obtain-and-inspect-data) and the [pilot reproduction commands](../results/README.md#4-reproduce-the-pilot). The gallery also needs the original checkpoints listed in `gallery.build.REPLAY_RUNS`. Use fresh output directories for each generation.

```sh
python -m experiments.matrix --prepared datasets/prepared/road-pilot --output results/gallery-work --train-views uav-pdd2023 --test-views uav-pdd2023 --variants baseline p2-matched proposed-matched --settings configs/gallery-320.yaml --epochs 6 --imgsz 320 --batch 8 --device cpu --seeds 26 --benchmark-frames 6
python -m gallery.build --prepared datasets/prepared/road-pilot --balanced datasets/prepared/road-pilot-balanced --fresh results/gallery-work --output results/gallery-reproduced --require-model-results 40
python -m gallery.verify results/gallery-reproduced
```

During publication, `--embed-readme README.md` writes the collapsible gallery section between managed markers. `--archive-fresh results/gallery-320` copies the new measured CSV and JSON evidence into a fresh publication directory. Both image checksums and README embed coverage are checked with `python -m gallery.verify results/gallery --readme README.md`. Re-rendered PNG bytes may vary with the graphics stack.
