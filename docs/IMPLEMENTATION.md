# Implementation plan

1. Compare the ten specified papers and verify the source releases, annotation schemes and overlap risks.
2. Build an immutable Pascal VOC import pipeline. Audit exact and perceptual duplicates across the complete source inventory before making any split. Apply known capture groups globally.
3. Build single-source, pooled and held-out evaluation views with one class order. Preserve the source annotations and record every exclusion.
4. Implement five YOLOv8n variants with matched training settings. Test graph construction, gradients, preprocessing and checkpoint loading before production training.
5. Train and evaluate feasible runs, publish measured results with their protocol, and expose trained checkpoints and reports in Streamlit.
6. Verify test outputs and publish the source, reproduction steps and experiment status to ITS-26.
