DNA promoter data

The file promoter_data.zip includes:

promoters_train.csv: 27,097 original training records, with seq and label columns.
promoters_test.csv: 9,034 original test records, with seq and label columns.
three_mer_features.csv: 36,131 records with 64 numerical 3-mer count predictors,
the target label, and the fitting/validation/test partition.

Label 0 means non-promoter; label 1 means promoter. Each raw sequence has 251
DNA bases. One test sequence contains one unknown N. Feature extraction skips
only windows containing that base. Metadata/label columns are not predictors.

Open the CSV files in Excel, Numbers, or Google Sheets. The notebook reads the
two raw input files locally. If they are not yet extracted, it extracts the
two named files from this archive automatically. It does not download data.

The 64-feature table is supplied for inspection; the notebook recomputes these
features from the raw sequences. Its row order is fitting, validation, then
test, matching the exported split manifest.

Original source: Grešová, Katarína, et al. Genomic Benchmarks: A Collection of
Datasets for Genomic Sequence Classification. BMC Genomic Data, 2023.
https://doi.org/10.1186/s12863-023-01123-8

Author-hosted copy:
https://huggingface.co/datasets/katarinagresova/Genomic_Benchmarks_human_nontata_promoters

Original promoter sequence study: Umarov and Solovyev, PLOS ONE, 2017.
https://doi.org/10.1371/journal.pone.0171410

The CSV files are lossless conversions of the author-hosted Parquet files.
The original file checksums and local CSV checksums are in provenance.json.
