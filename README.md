# Identifying Human DNA Promoters Using Sequence Features and Machine Learning

**Bryan Gomez Esparza · ITCS 3156, Section 002 · Fall 2026**

This project classifies 251-base human DNA sequences as non-TATA promoters or non-promoters. It applies the course's logistic regression and Naive Bayes methods to a public bioinformatics benchmark, then tests whether longer patterns or approximate pattern positions improve classification.

Start with the [executed Jupyter notebook](DNA_Promoter_Analysis.ipynb), which shows the analysis step by step with its tables and figures. The CSV data are included locally in [data/promoter_data.zip](data/promoter_data.zip).

[Read the paper as PDF](output/pdf/DNA_Promoter_Report.pdf) or [edit it in Word](report/DNA_Promoter_Report.docx). The paper is maintained separately from the analysis code.

## Main findings

The model selected on validation data is **L2-regularized logistic regression using 256 whole-sequence 4-mer counts**. On the authors' held-out test partition, it achieves:

| Measure | Result |
|---|---:|
| Accuracy | 82.59% |
| Macro-F1 | 0.826 |
| Promoter precision | 0.870 |
| Promoter recall | 0.800 |
| ROC-AUC | 0.898 |
| Average precision | 0.930 |

On the same 64 three-mer features, logistic regression outperforms multinomial Naive Bayes: macro-F1 is 0.809 versus 0.764. Four-mer logistic regression improves macro-F1 by 1.67 percentage points over three-mer logistic regression (paired sequence-bootstrap 95% interval: 1.02–2.27 points).

![Validation and test macro-F1](figures/03_model_comparison.png)

Overall scores hide important errors. Promoter recall is only 20.6% in the lowest-GC group; non-promoter specificity is only 28.9% in the highest-GC group. The results establish benchmark performance, not genome-wide promoter discovery or generalization to unrelated genomic regions.

## Data and evaluation

- Dataset: [human non-TATA promoters, hosted by the benchmark authors](https://huggingface.co/datasets/katarinagresova/Genomic_Benchmarks_human_nontata_promoters).
- Collection: [Genomic Benchmarks, Grešová et al. (2023)](https://doi.org/10.1186/s12863-023-01123-8).
- Original sequence study: [Umarov and Solovyev (2017)](https://doi.org/10.1371/journal.pone.0171410).
- Total: **36,131 sequences**, 251 bases each; labels 0 = non-promoter and 1 = promoter.
- Fitting: 21,677; validation: 5,420; test: 9,034. The authors' test partition is preserved.
- No exact/reverse-complement duplicate groups, conflicting labels within those groups, or cross-partition overlap were found. Similarity-related leakage beyond exact matches was not measured.
- One test sequence has one unknown `N` base. Only k-mer windows containing that base are skipped; the sequence is retained.
- Scaling is fitted on fitting data only. Model settings are selected by validation macro-F1 at a fixed 0.5 threshold. The validation set is not folded back into fitting.
- Models: majority baseline; GC-only logistic baseline; 3-mer Naive Bayes; 3-mer logistic regression; 4-mer logistic regression; four-bin position-aware 3-mer logistic regression.

The included CSV files preserve the original sequence strings, labels, and row order. Their provenance and SHA-256 checksums are recorded in `data/provenance.json`. The data archive also contains `three_mer_features.csv`: 36,131 rows with 64 numerical pattern-count predictors, a target label, and a partition label. This table can be opened in Excel or Google Sheets; the target and partition must not be used as predictors.

## Reproduce the project

Use **Python 3.12**. The recorded run used Python 3.12.14. Run the following commands from this repository's root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab DNA_Promoter_Analysis.ipynb
```

On Windows, activate with `.venv\Scripts\activate` instead. Choose **Run All** in the notebook. Internet access is needed to install packages, but data loading and the analysis use the local archive and do not fetch anything from a website. The notebook extracts the two named input CSVs automatically when needed. To inspect them in Excel or Sheets, unzip `data/promoter_data.zip` first.

The notebook is self-contained and does not import the optional batch scripts. Those scripts are retained for checking or rerunning the same analysis from a terminal:

```bash
python source/experiment.py
python source/make_figures.py
python source/verify_results.py
```

Edit the written paper in `report/DNA_Promoter_Report.docx`, then use Word or LibreOffice's **Export as PDF** command. No Python report builder is part of this project. Rerunning the analysis overwrites the numerical results and figures, but does not rewrite the paper.

## Files

| Path | Purpose |
|---|---|
| `DNA_Promoter_Analysis.ipynb` | Main analysis, with code, explanations, executed tables, and eight figures |
| `data/promoter_data.zip` | Local input CSVs and the spreadsheet-ready 64-feature table |
| `report/DNA_Promoter_Report.docx` | Editable paper |
| `source/experiment.py` | Optional batch version of the same experiments |
| `source/make_figures.py` | Generate all eight report figures |
| `source/verify_results.py` | Independently recompute confusion counts and metrics from predictions |
| `data/provenance.json` | Dataset revision, original URLs, and file checksums |
| `results/results.json` | Complete configuration, audit, metrics, and bootstrap intervals |
| `results/test_metrics.csv` | Compact model comparison |
| `results/validation_tuning.csv` | Every validation candidate and its score |
| `results/selection.json` | Model choices saved before test scoring |
| `results/split_manifest.csv.gz` | Sequence hashes and fitting/validation/test membership |
| `results/test_predictions.csv.gz` | Per-sequence probabilities and predictions for every model |
| `figures/` | Eight figures used in the report |
| `output/pdf/DNA_Promoter_Report.pdf` | Final course report |

Large prediction and split tables are stored compressed in GitHub and are also generated as ordinary CSV files by the analysis. `pandas.read_csv` reads the `.csv.gz` files directly. The paper's numerical results are available without rerunning training. The source DNA sequences are included as CSVs in the data archive; course slides and homework files are not redistributed.

## Interpretation and limitations

The predefined split supports a reproducible within-benchmark comparison. Exact duplicate checks do not establish chromosome independence or exclude homologous/overlapping genomic regions. The bootstrap intervals treat sequences as independent and can be optimistic when related sequences are present. The dataset's negative examples and roughly balanced classes differ from whole-genome deployment. A stronger follow-up would use genomic coordinates or similarity-aware splits and composition-matched negatives before testing more complex models.

Algorithm explanations follow the supplied ITCS 3156 materials. The report includes MLA-style in-text citations, Works Cited, and acknowledgements of course and web resources. Further background includes [DataSAIL (2025)](https://doi.org/10.1038/s41467-025-58606-8), its [2026 addendum](https://doi.org/10.1038/s41467-025-67495-w), and the [scikit-learn user guide](https://scikit-learn.org/stable/user_guide.html). DataSAIL was reviewed as methodological context and was not run in this project.
