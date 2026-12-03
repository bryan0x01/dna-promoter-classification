"""Check saved results against independent calculations from row predictions."""
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def read_table(filename):
    path = ROOT / "results" / filename
    return pd.read_csv(path if path.exists() else path.with_suffix(path.suffix + ".gz"))


def verify():
    result = json.loads((ROOT / "results" / "results.json").read_text())
    provenance = json.loads((ROOT / "data" / "provenance.json").read_text())
    manifest = read_table("split_manifest.csv")
    prediction = read_table("test_predictions.csv")
    assert len(manifest) == 36131
    assert len(prediction) == 9034
    assert manifest.sequence_id.nunique() == 36131
    assert manifest.groupby("partition").size().to_dict() == {"train": 21677, "validation": 5420, "test": 9034}
    test_manifest = manifest[manifest.partition == "test"].set_index("source_row")
    assert prediction.sequence_id.nunique() == len(prediction)
    assert test_manifest.loc[prediction.source_row, "label"].to_list() == prediction.label.to_list()
    truth = prediction.label.to_numpy()
    for name, expected in result["test"].items():
        predicted = prediction[name + " prediction"].to_numpy()
        probability = prediction[name + " probability"].to_numpy()
        assert np.isfinite(probability).all() and ((probability >= 0) & (probability <= 1)).all()
        assert np.array_equal(predicted, probability >= .5)
        tn = int(((truth == 0) & (predicted == 0)).sum())
        fp = int(((truth == 0) & (predicted == 1)).sum())
        fn = int(((truth == 1) & (predicted == 0)).sum())
        tp = int(((truth == 1) & (predicted == 1)).sum())
        assert expected["confusion"] == [[tn, fp], [fn, tp]]
        accuracy = (tp + tn) / len(truth)
        positive_f1 = 2 * tp / (2 * tp + fp + fn)
        negative_f1 = 2 * tn / (2 * tn + fp + fn)
        macro_f1 = (positive_f1 + negative_f1) / 2
        balanced = (tp / (tp + fn) + tn / (tn + fp)) / 2
        precision, recall = tp / (tp + fp), tp / (tp + fn)
        n_positive, n_negative = (truth == 1).sum(), (truth == 0).sum()
        ranks = pd.Series(probability).rank(method="average").to_numpy()
        auc = (ranks[truth == 1].sum() - n_positive * (n_positive + 1) / 2) / (n_positive * n_negative)
        order = np.argsort(-probability, kind="stable")
        sorted_y, sorted_p = truth[order], probability[order]
        ends = np.r_[np.flatnonzero(np.diff(sorted_p) != 0), len(sorted_p) - 1]
        cumulative_tp = np.cumsum(sorted_y)[ends]
        ap = np.sum(np.diff(np.r_[0, cumulative_tp]) / n_positive * cumulative_tp / (ends + 1))
        np.testing.assert_allclose([accuracy, macro_f1, positive_f1, balanced, precision, recall, auc, ap],
            [expected[k] for k in ["accuracy", "macro_f1", "f1", "balanced_accuracy", "precision", "recall", "roc_auc", "average_precision"]], atol=1e-12)
    for filename, expected in provenance["local_csv_files"].items():
        path = ROOT / "data" / filename
        if path.exists():
            payload = path.read_bytes()
        else:
            with zipfile.ZipFile(ROOT / "data" / "promoter_data.zip") as archive:
                payload = archive.read(filename)
        assert hashlib.sha256(payload).hexdigest() == expected["sha256"]
    selected = result["selected"]
    choice = json.loads((ROOT / "results" / "selection.json").read_text())
    assert selected == choice["selected"] == "4-mer LR"
    tuning = pd.read_csv(ROOT / "results" / "validation_tuning.csv")
    assert len(tuning) == 17
    assert tuning.loc[tuning.macro_f1.idxmax(), "model"] == selected
    assert all((ROOT / "figures" / f).is_file() for f in [
        "01_data_profile.png", "02_feature_encoding.png", "03_model_comparison.png",
        "04_threshold_curves.png", "05_confusion_matrices.png", "06_learning_curve.png",
        "07_feature_associations.png", "08_gc_error_analysis.png"])
    (ROOT / "results" / "verification.json").write_text(json.dumps({
        "status": "passed", "models_reconciled": len(result["test"]),
        "test_rows": len(prediction), "manifest_rows": len(manifest),
        "checks": ["prediction thresholds", "confusion counts", "accuracy", "both class F1 scores",
                   "macro-F1", "balanced accuracy", "precision", "recall", "rank-based ROC-AUC", "average precision", "split membership", "validation selection",
                   "local data checksums", "figure presence"]}, indent=2) + "\n")
    print("PASS: all six models reconcile against 9,034 saved test predictions; split and checksum checks passed.")


if __name__ == "__main__":
    verify()
