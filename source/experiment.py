"""Train and evaluate course models for human non-TATA promoter recognition.

Run from any directory: python source/experiment.py
No test scores are used for selecting models or hyperparameters.
"""
import hashlib
import itertools
import json
from pathlib import Path
import platform
import time
import zipfile

import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
SEED = 3156
C_GRID = (0.01, 0.1, 1.0, 10.0)
ALPHA_GRID = (0.1, 1.0, 10.0)
COMPLEMENT = str.maketrans("ACGTN", "TGCAN")


def canonical(sequence):
    """Group exact sequences and their reverse complements for quality checks."""
    return min(sequence, sequence.translate(COMPLEMENT)[::-1])


def prepare_data():
    frames = []
    for split in ("train", "test"):
        csv_path = ROOT / "data" / f"promoters_{split}.csv"
        if csv_path.exists():
            frame = pd.read_csv(csv_path)
        else:
            with zipfile.ZipFile(ROOT / "data" / "promoter_data.zip") as archive:
                with archive.open(csv_path.name) as stream:
                    frame = pd.read_csv(stream)
        if list(frame.columns) != ["seq", "label"] or frame.isna().any().any():
            raise ValueError("Unexpected schema or missing sequence/label.")
        if not frame.label.isin([0, 1]).all():
            raise ValueError("Expected labels 0 (non-promoter) and 1 (promoter).")
        if not frame.seq.str.fullmatch("[ACGTN]{251}").all():
            raise ValueError("Expected 251-base DNA strings using A, C, G, T, N.")
        frame["source_split"] = split
        frame["source_row"] = np.arange(len(frame))
        frame["sequence_id"] = [hashlib.sha256(s.encode()).hexdigest() for s in frame.seq]
        frame["group"] = frame.seq.map(canonical)
        frames.append(frame)
    raw = pd.concat(frames, ignore_index=True)
    audit = {"original_counts": raw.groupby(["source_split", "label"]).size().to_dict(),
             "length": 251, "missing_cells": 0,
             "ambiguous_sequences": raw.groupby("source_split").seq.apply(
                 lambda s: int(s.str.contains("N").sum())).to_dict(),
             "ambiguous_bases": int(raw.seq.str.count("N").sum())}
    audit["original_counts"] = {f"{s}_{y}": int(n) for (s, y), n in audit["original_counts"].items()}
    conflicts = raw.groupby("group").label.nunique()
    bad_groups = set(conflicts[conflicts > 1].index)
    audit["conflicting_groups_removed"] = len(bad_groups)
    clean = raw[~raw.group.isin(bad_groups)].copy()
    audit["conflicting_rows_removed"] = len(raw) - len(clean)
    train = clean[clean.source_split == "train"].copy()
    test = clean[clean.source_split == "test"].copy()
    audit["within_train_duplicates_removed"] = int(train.group.duplicated().sum())
    audit["within_test_duplicates_removed"] = int(test.group.duplicated().sum())
    train = train.drop_duplicates("group")
    test = test.drop_duplicates("group")
    overlap = train.group.isin(set(test.group))
    audit["train_test_overlapping_groups_removed_from_train"] = int(overlap.sum())
    train = train[~overlap].copy()
    train_rows, valid_rows = train_test_split(
        np.arange(len(train)), test_size=0.20, stratify=train.label, random_state=SEED)
    fitting = train.iloc[train_rows].copy()
    validation = train.iloc[valid_rows].copy()
    partitions = {"train": fitting, "validation": validation, "test": test}
    for a, b in itertools.combinations(partitions.values(), 2):
        assert not set(a.group).intersection(b.group)
    audit["final_counts"] = {name: {"n": len(d), "negative": int((d.label == 0).sum()),
                                   "positive": int((d.label == 1).sum())}
                             for name, d in partitions.items()}
    manifest = pd.concat([d.assign(partition=name) for name, d in partitions.items()])
    manifest[["sequence_id", "source_split", "source_row", "partition", "label"]].to_csv(
        ROOT / "results" / "split_manifest.csv", index=False)
    return partitions, audit


def kmer_features(sequences, k=3, bins=1):
    """Count all A/C/G/T k-mers, optionally in bins of their start positions.

    Any window containing N is skipped. The vocabulary is fixed, never learned
    from data. Binned counts still sum to the whole-sequence counts.
    """
    vocabulary = ["".join(t) for t in itertools.product("ACGT", repeat=k)]
    lookup = {word: i for i, word in enumerate(vocabulary)}
    matrix = np.zeros((len(sequences), bins * len(vocabulary)), dtype=np.float64)
    for row, sequence in enumerate(sequences):
        n_starts = len(sequence) - k + 1
        for region in range(bins):
            start = region * n_starts // bins
            end = (region + 1) * n_starts // bins
            for pos in range(start, end):
                index = lookup.get(sequence[pos:pos + k])
                if index is not None:
                    matrix[row, region * len(vocabulary) + index] += 1
    names = [f"bin{b+1}_{word}" if bins > 1 else word
             for b in range(bins) for word in vocabulary]
    return matrix, names


def gc_fraction(sequences):
    return np.array([(s.count("G") + s.count("C")) / (len(s) - s.count("N"))
                     for s in sequences], dtype=float).reshape(-1, 1)


def make_lr(c):
    return make_pipeline(StandardScaler(), LogisticRegression(
        C=c, solver="lbfgs", max_iter=2000, random_state=SEED))


def scores(y, probability):
    predicted = (probability >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
        "macro_f1": float(f1_score(y, predicted, average="macro", zero_division=0)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, probability)),
        "average_precision": float(average_precision_score(y, probability)),
        "confusion": confusion_matrix(y, predicted, labels=[0, 1]).tolist(),
    }


def macro_f1_numpy(truth, prediction):
    cm = np.bincount(2 * truth + prediction, minlength=4).reshape(2, 2)
    return float(np.mean(2 * np.diag(cm) / np.maximum(cm.sum(0) + cm.sum(1), 1)))


def paired_bootstrap(y, better, reference, repeats=2000):
    """Paired sequence-level bootstrap; intervals do not model genomic relatedness."""
    rng = np.random.default_rng(SEED)
    estimates = np.empty((repeats, 2))
    for i in range(repeats):
        rows = rng.integers(0, len(y), len(y))
        estimates[i, 0] = macro_f1_numpy(y[rows], better[rows])
        estimates[i, 1] = estimates[i, 0] - macro_f1_numpy(y[rows], reference[rows])
    bounds = np.quantile(estimates, [0.025, 0.975], axis=0)
    return {"repeats": repeats, "selected_macro_f1_95_ci": bounds[:, 0].tolist(),
            "delta_macro_f1_95_ci": bounds[:, 1].tolist(),
            "delta_macro_f1": macro_f1_numpy(y, better) - macro_f1_numpy(y, reference)}


def run():
    start = time.perf_counter()
    output = ROOT / "results"
    output.mkdir(exist_ok=True)
    partitions, audit = prepare_data()
    print("Data audit:", json.dumps(audit, indent=2), flush=True)
    matrices, feature_names = {}, {}
    for representation, k, bins in [("3mer", 3, 1), ("4mer", 4, 1), ("position3mer", 3, 4)]:
        matrices[representation] = {}
        for split, frame in partitions.items():
            matrices[representation][split], names = kmer_features(frame.seq.tolist(), k, bins)
        feature_names[representation] = names
    matrices["GC"] = {s: gc_fraction(d.seq) for s, d in partitions.items()}
    feature_names["GC"] = ["GC fraction"]
    # This identity ensures that positional features add location, not extra counts.
    for split in partitions:
        binned = matrices["position3mer"][split].reshape(-1, 4, 64).sum(1)
        np.testing.assert_array_equal(binned, matrices["3mer"][split])
    y_train = partitions["train"].label.to_numpy()
    y_valid = partitions["validation"].label.to_numpy()
    specs = [
        ("Majority", "GC", "majority", [None]),
        ("GC-only LR", "GC", "lr", [1.0]),
        ("3-mer NB", "3mer", "nb", ALPHA_GRID),
        ("3-mer LR", "3mer", "lr", C_GRID),
        ("4-mer LR", "4mer", "lr", C_GRID),
        ("Position 3-mer LR", "position3mer", "lr", C_GRID),
    ]
    models, chosen, tuning_rows, validation_scores, training_scores = {}, {}, [], {}, {}
    fit_times = {}
    for name, representation, kind, grid in specs:
        x_train = matrices[representation]["train"]
        x_valid = matrices[representation]["validation"]
        trials = []
        fit_start = time.perf_counter()
        for value in grid:
            if kind == "nb":
                model = MultinomialNB(alpha=value)
            elif kind == "lr":
                model = make_lr(value)
            else:
                model = DummyClassifier(strategy="most_frequent")
            model.fit(x_train, y_train)
            result = scores(y_valid, model.predict_proba(x_valid)[:, 1])
            trials.append((result["macro_f1"], value, model, result))
            tuning_rows.append({"model": name, "setting": value, **{
                key: result[key] for key in ["macro_f1", "accuracy", "roc_auc"]}})
        # Grid order resolves ties by the smaller regularization C / smoothing alpha.
        best = max(trials, key=lambda item: item[0])
        _, value, models[name], validation_scores[name] = best
        chosen[name] = {"representation": representation, "kind": kind,
                        "setting": value, "features": x_train.shape[1]}
        fit_times[name] = time.perf_counter() - fit_start
        training_scores[name] = scores(y_train, models[name].predict_proba(x_train)[:, 1])
        print(name, chosen[name], "validation macro-F1", round(best[0], 5), flush=True)
    candidates = [s[0] for s in specs if s[2] != "majority" and s[0] != "GC-only LR"]
    selected = max(candidates, key=lambda name: validation_scores[name]["macro_f1"])
    pd.DataFrame(tuning_rows).to_csv(output / "validation_tuning.csv", index=False)
    # Save all choices before computing any test metric.
    (output / "selection.json").write_text(json.dumps({"seed": SEED,
        "criterion": "validation macro-F1 at threshold 0.5", "selected": selected,
        "settings": chosen}, indent=2) + "\n")

    # Learning curve uses training/validation only, with the selected fixed setting.
    curve = []
    selected_repr = chosen[selected]["representation"]
    if chosen[selected]["kind"] == "lr":
        for fraction in [0.25, 0.50, 0.75, 1.0]:
            if fraction == 1:
                rows = np.arange(len(y_train))
            else:
                rows, _ = train_test_split(np.arange(len(y_train)), train_size=fraction,
                    stratify=y_train, random_state=SEED)
            model = make_lr(chosen[selected]["setting"])
            model.fit(matrices[selected_repr]["train"][rows], y_train[rows])
            curve.append({"n_train": len(rows), "fraction": fraction,
                "train_macro_f1": scores(y_train[rows], model.predict_proba(
                    matrices[selected_repr]["train"][rows])[:, 1])["macro_f1"],
                "validation_macro_f1": scores(y_valid, model.predict_proba(
                    matrices[selected_repr]["validation"])[:, 1])["macro_f1"]})
    pd.DataFrame(curve).to_csv(output / "learning_curve.csv", index=False)

    test = partitions["test"]
    y_test = test.label.to_numpy()
    prediction = test[["sequence_id", "source_row", "label"]].copy()
    prediction["gc_fraction"] = matrices["GC"]["test"].ravel()
    test_scores = {}
    for name, model in models.items():
        probability = model.predict_proba(matrices[chosen[name]["representation"]]["test"])[:, 1]
        prediction[name + " probability"] = probability
        prediction[name + " prediction"] = (probability >= 0.5).astype(int)
        test_scores[name] = scores(y_test, probability)
    prediction.to_csv(output / "test_predictions.csv", index=False)
    uncertainty = paired_bootstrap(y_test, prediction[selected + " prediction"].to_numpy(),
                                  prediction["3-mer LR prediction"].to_numpy())

    # Export selected model coefficients in standardized feature units.
    if chosen[selected]["kind"] == "lr":
        coefficients = models[selected][-1].coef_.ravel()
        pd.DataFrame({"feature": feature_names[selected_repr], "coefficient": coefficients}).to_csv(
            output / "selected_coefficients.csv", index=False)
    gc_edges = np.quantile(matrices["GC"]["train"].ravel(), [0, .2, .4, .6, .8, 1])
    gc_edges[0], gc_edges[-1] = -np.inf, np.inf
    prediction["gc_group"] = pd.cut(prediction.gc_fraction, gc_edges, include_lowest=True)
    gc_results = []
    for group, rows in prediction.groupby("gc_group", observed=True):
        gc_results.append({"gc_group": str(group), "n": len(rows),
            "promoter_fraction": float(rows.label.mean()),
            "accuracy": float((rows.label == rows[selected + " prediction"]).mean()),
            "false_negatives": int(((rows.label == 1) & (rows[selected + " prediction"] == 0)).sum()),
            "false_positives": int(((rows.label == 0) & (rows[selected + " prediction"] == 1)).sum())})
    pd.DataFrame(gc_results).to_csv(output / "gc_error_analysis.csv", index=False)
    # EDA is based on the training partition; test GC is retained only for error analysis.
    train_eda = partitions["train"][["label"]].copy()
    train_eda["gc_fraction"] = matrices["GC"]["train"].ravel()
    train_eda.to_csv(output / "training_gc.csv", index=False)
    pd.DataFrame({"feature": feature_names["3mer"],
        "non_promoter_mean_count": matrices["3mer"]["train"][y_train == 0].mean(0),
        "promoter_mean_count": matrices["3mer"]["train"][y_train == 1].mean(0)}).to_csv(
            output / "training_3mer_means.csv", index=False)
    feature_table = pd.concat([
        pd.concat([frame[["label"]].reset_index(drop=True),
                   pd.DataFrame(matrices["3mer"][split].astype(int), columns=feature_names["3mer"])], axis=1)
        .assign(partition=split) for split, frame in partitions.items()], ignore_index=True)
    feature_table.to_csv(ROOT / "data" / "three_mer_features.csv", index=False)
    result = {"seed": SEED, "threshold": 0.5, "audit": audit,
        "selected": selected, "settings": chosen, "training": training_scores,
        "validation": validation_scores, "test": test_scores, "uncertainty": uncertainty,
        "tuning_fit_seconds": fit_times, "elapsed_seconds": time.perf_counter() - start,
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "pandas": pd.__version__, "scikit_learn": sklearn.__version__},
        "gc_summary": {str(y): {"mean": float(train_eda[train_eda.label == y].gc_fraction.mean()),
                                 "median": float(train_eda[train_eda.label == y].gc_fraction.median())}
                       for y in [0, 1]}}
    (output / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    pd.DataFrame([{ "model": name, **{k: v for k, v in values.items() if k != "confusion"}}
                  for name, values in test_scores.items()]).to_csv(output / "test_metrics.csv", index=False)
    print("Selected on validation:", selected, flush=True)
    print(pd.read_csv(output / "test_metrics.csv").to_string(index=False), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
