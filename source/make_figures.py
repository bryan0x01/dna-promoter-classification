"""Create the report figures from the saved experimental outputs."""
import json
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "promoter-matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
BLUE, ORANGE, TEAL, PURPLE, GRAY = "#245B87", "#B66324", "#237B71", "#79558B", "#737D86"
COLORS = {"Majority": "#A7AFB7", "GC-only LR": GRAY, "3-mer NB": ORANGE,
          "3-mer LR": BLUE, "4-mer LR": TEAL, "Position 3-mer LR": PURPLE}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
    "axes.labelcolor": "#25313B", "text.color": "#25313B", "axes.edgecolor": "#B0B7BC",
    "grid.color": "#E5E8EB", "axes.axisbelow": True, "savefig.facecolor": "white"})


def save(fig, filename):
    fig.savefig(FIGURES / filename, dpi=210, bbox_inches="tight", pad_inches=0.13)
    plt.close(fig)


def main():
    FIGURES.mkdir(exist_ok=True)
    data = json.loads((RESULTS / "results.json").read_text())
    gc = pd.read_csv(RESULTS / "training_gc.csv")
    pred = pd.read_csv(RESULTS / "test_predictions.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.25), layout="constrained")
    counts = data["audit"]["final_counts"]
    names = ["Train", "Validation", "Test"]
    negative = [counts[n.lower()]["negative"] for n in names]
    positive = [counts[n.lower()]["positive"] for n in names]
    axes[0].bar(names, negative, color=ORANGE, label="Non-promoter")
    axes[0].bar(names, positive, bottom=negative, color=BLUE, label="Promoter")
    for i, (a, b) in enumerate(zip(negative, positive)):
        axes[0].text(i, a + b + 400, f"{a+b:,}", ha="center", fontsize=9)
    axes[0].set(ylim=(0, 26000), ylabel="Number of sequences", title="A. Fixed data partitions")
    axes[0].legend(frameon=False, fontsize=8, loc="upper right")
    for label, color, name in [(0, ORANGE, "Non-promoter"), (1, BLUE, "Promoter")]:
        axes[1].hist(gc.loc[gc.label == label, "gc_fraction"], bins=np.linspace(0, 1, 31),
                     density=True, histtype="step", linewidth=2, color=color, label=name)
    axes[1].set(xlabel="Fraction of bases that are G or C", ylabel="Density",
                title="B. Training DNA composition", xlim=(0, 1))
    axes[1].legend(frameon=False, fontsize=8)
    save(fig, "01_data_profile.png")

    fig, ax = plt.subplots(figsize=(8.0, 2.65), layout="constrained")
    ax.set(xlim=(0, 10), ylim=(0, 3)); ax.axis("off")
    ax.text(.1, 2.55, "DNA example: ACGTACG", fontsize=14, family="monospace", weight="bold")
    ax.text(.1, 1.95, "Overlapping 3-mers: ACG  CGT  GTA  TAC  ACG", fontsize=11, family="monospace")
    boxes = [(0.1, "Whole sequence", "ACG = 2, CGT = 1, ...\n64 possible 3-mers"),
             (3.65, "Longer patterns", "ACGT = 1, CGTA = 1, ...\n256 possible 4-mers"),
             (7.1, "Add position", "Count 3-mers in four bins\n4 x 64 = 256 features")]
    for x, title, body in boxes:
        ax.text(x, .8, title + "\n\n" + body, fontsize=10, va="center",
                bbox=dict(boxstyle="round,pad=0.6", facecolor="#EFF4F7", edgecolor="#C9D6E0"))
    save(fig, "02_feature_encoding.png")

    fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
    model_names = list(data["test"])
    y = np.arange(len(model_names))
    valid = [data["validation"][n]["macro_f1"] for n in model_names]
    test = [data["test"][n]["macro_f1"] for n in model_names]
    ax.barh(y - .18, valid, height=.33, color="#C2CDD5", label="Validation")
    ax.barh(y + .18, test, height=.33, color=[COLORS[n] for n in model_names], label="Test")
    for i, value in enumerate(test):
        ax.text(value + .012, i + .18, f"{value:.3f}", va="center", fontsize=9)
    ax.set(yticks=y, yticklabels=model_names, xlim=(0, 1), xlabel="Macro-F1 (higher is better)",
           title="Model comparison at the fixed 0.5 decision threshold")
    ax.invert_yaxis(); ax.grid(axis="x"); ax.legend(frameon=False, loc="upper right")
    save(fig, "03_model_comparison.png")

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.45), layout="constrained")
    for name, style in [("GC-only LR", ":"), ("3-mer NB", "-."), ("3-mer LR", "--"), ("4-mer LR", "-")]:
        probabilities = pred[name + " probability"].to_numpy()
        fpr, tpr, _ = roc_curve(pred.label, probabilities)
        precision, recall, _ = precision_recall_curve(pred.label, probabilities)
        axes[0].plot(fpr, tpr, style, color=COLORS[name], linewidth=1.7,
                     label=f"{name}: {data['test'][name]['roc_auc']:.3f}")
        axes[1].plot(recall, precision, style, color=COLORS[name], linewidth=1.7,
                     label=f"{name}: {data['test'][name]['average_precision']:.3f}")
    axes[0].plot([0, 1], [0, 1], color="#BAC1C7", linewidth=1)
    axes[1].axhline(pred.label.mean(), color="#BAC1C7", linewidth=1)
    axes[0].set(xlabel="False positive rate", ylabel="Promoter recall", title="A. ROC curves (legend: AUC)")
    axes[1].set(xlabel="Promoter recall", ylabel="Promoter precision", title="B. Precision-recall (legend: AP)")
    for ax in axes:
        ax.set(xlim=(0, 1), ylim=(0, 1.02)); ax.grid(); ax.legend(frameon=False, fontsize=8, loc="lower left")
    save(fig, "04_threshold_curves.png")

    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.25), layout="constrained")
    for ax, name in zip(axes, ["3-mer NB", "4-mer LR"]):
        cm = np.array(data["test"][name]["confusion"])
        rates = cm / cm.sum(1, keepdims=True)
        ax.imshow(rates, vmin=0, vmax=1, cmap="Blues")
        for row in range(2):
            for col in range(2):
                ax.text(col, row, f"{cm[row,col]:,}\n({rates[row,col]:.1%})", ha="center", va="center",
                        fontsize=12, color="white" if rates[row,col] > .55 else "#25313B")
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Non-promoter", "Promoter"],
               yticklabels=["Non-promoter", "Promoter"], xlabel="Predicted class", ylabel="Actual class", title=name)
        ax.spines[["left", "bottom"]].set_visible(False)
    save(fig, "05_confusion_matrices.png")

    curve = pd.read_csv(RESULTS / "learning_curve.csv")
    fig, ax = plt.subplots(figsize=(7.8, 3.0), layout="constrained")
    ax.plot(curve.n_train, curve.train_macro_f1, "o--", color=GRAY, label="Training")
    ax.plot(curve.n_train, curve.validation_macro_f1, "s-", color=TEAL, label="Validation")
    for row in curve.itertuples():
        ax.annotate(f"{row.validation_macro_f1:.3f}", (row.n_train, row.validation_macro_f1),
                    xytext=(0, -17), textcoords="offset points", ha="center", fontsize=9)
    ax.set(ylim=(.79, .86), xlabel="Number of fitting sequences", ylabel="Macro-F1",
           title="Learning curve: 4-mer logistic regression, C = 0.01")
    ax.grid(); ax.legend(frameon=False)
    save(fig, "06_learning_curve.png")

    coefficients = pd.read_csv(RESULTS / "selected_coefficients.csv").sort_values("coefficient")
    shown = pd.concat([coefficients.head(5), coefficients.tail(5)])
    fig, ax = plt.subplots(figsize=(7.8, 3.5), layout="constrained")
    ax.barh(shown.feature, shown.coefficient, color=[ORANGE if c < 0 else BLUE for c in shown.coefficient])
    ax.axvline(0, color=GRAY, linewidth=.8)
    ax.set(xlabel="Logistic coefficient per training standard deviation",
           title="Strongest positive and negative 4-mer associations")
    ax.grid(axis="x")
    save(fig, "07_feature_associations.png")

    groups = pd.read_csv(RESULTS / "gc_error_analysis.csv")
    positive = np.rint(groups.n * groups.promoter_fraction).astype(int)
    negative = groups.n - positive
    recall = 1 - groups.false_negatives / positive
    specificity = 1 - groups.false_positives / negative
    groups["positive_n"], groups["negative_n"] = positive, negative
    groups["recall"], groups["specificity"] = recall, specificity
    groups.to_csv(RESULTS / "gc_error_analysis.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.8, 3.15), layout="constrained")
    labels = ["Lowest GC\n<42.6%", "42.6-52.2%", "52.2-60.6%", "60.6-69.3%", "Highest GC\n>69.3%"]
    ax.plot(np.arange(5), recall, "o-", color=BLUE, label="Promoter recall")
    ax.plot(np.arange(5), specificity, "s--", color=ORANGE, label="Non-promoter specificity")
    ax.set(xticks=np.arange(5), xticklabels=labels, ylim=(0, 1.09), ylabel="Class-specific correct rate",
           title="Composition-related errors in the selected model")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    for i, n in enumerate(groups.n):
        ax.text(i, 1.025, f"n = {n:,}", ha="center", fontsize=8)
    ax.grid(axis="y"); ax.legend(frameon=False, fontsize=9, loc="lower center")
    save(fig, "08_gc_error_analysis.png")
    print("Saved eight figures to", FIGURES)


if __name__ == "__main__":
    main()
