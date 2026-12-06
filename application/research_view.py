"""Display only measured reports under comparable evaluation protocols."""
import streamlit as st


def show_research(reports, report_root):
    if reports.empty:
        st.info("No evaluation reports are available. Completed evaluations appear here.")
    else:
        protocol_fields = ["split_protocol", "split", "audit_sha256", "imgsz", "batch", "device"]
        protocol_fields += [key for key in ("epochs", "training_imgsz", "training_batch",
                                             "training_settings_sha256", "loss_variant", "precision_mode", "initialization_sha256") if key in reports.columns]
        protocols = {index: (key, subset) for index, (key, subset) in
                     enumerate(reports.groupby(protocol_fields, dropna=False))}
        protocol = st.selectbox("Evaluation protocol", protocols,
                                format_func=lambda index: " · ".join(
                                    str(item)[:12] for item in protocols[index][0]))
        matched = protocols[protocol][1]
        comparison = matched.groupby(
            ["training_dataset", "evaluation_dataset", "variant"], as_index=False
        )["map50_95"].mean()
        comparison["Train → test"] = (comparison["training_dataset"] + " → "
                                       + comparison["evaluation_dataset"])
        st.bar_chart(comparison.pivot(index="Train → test", columns="variant", values="map50_95"),
                     x_label="Training → evaluation dataset", y_label="Mean mAP@50:95")
        target = st.selectbox("Evaluation dataset", sorted(matched["evaluation_dataset"].unique()))
        table = matched[matched["evaluation_dataset"] == target]
        columns = ["training_dataset", "evaluation_dataset", "variant", "seed", "split", "split_protocol",
                   "audit_sha256", "imgsz", "batch", "device", "precision", "recall", "f1_macro",
                   "map50", "map50_95", "ap_small", "gflops", "end_to_end_fps"]
        st.dataframe(table.reindex(columns=columns), hide_index=True)
        st.download_button("Download results CSV", table.reindex(columns=columns).to_csv(index=False),
                           "road-damage-results.csv", "text/csv")
        report_name = st.selectbox("Run report", table["report"])
        report_path = report_root / report_name
        st.download_button("Download run JSON", report_path.read_bytes(), "metrics.json", "application/json")
        matrix = "confusion_matrix_normalized.png"
        if not (report_path.parent / matrix).is_file():
            matrix = "confusion_matrix.png"
        for filename in ("per_class.png", "PR_curve.png", "BoxPR_curve.png", matrix):
            figure = report_path.parent / filename
            if figure.is_file():
                st.image(str(figure), caption=figure.stem.replace("_", " "))
