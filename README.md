# Heart Disease — Classification & Clustering

Machine Learning course project on the **Hungarian heart-disease** dataset, covering both
supervised (classification) and unsupervised (clustering) techniques with scikit-learn.

## Contents

| File | Description |
|------|-------------|
| `classification.ipynb` | Random Forest classification with a `max_depth` study |
| `clustering.ipynb` | K-Means patient risk segmentation + PCA visualisation |
| `reprocessed.hungarian.data` | Dataset (kept in repo; space-separated, no header) |
| `ML Project Report.docx` | Written report |

## Data preprocessing (shared)

`-9` sentinel values are converted to `NaN`; `ca`, `thal`, and `slope` are dropped
(missing in almost all rows); remaining gaps are imputed (mode for categorical, mean for
continuous). The target `num` (0–4) is binarised to **0 = no disease / 1 = disease** for
classification.

## Task 1 — Classification

Random Forest (`criterion="entropy"`) evaluated at `max_depth ∈ {2, 5, 9}` and scored with
accuracy, precision, recall, F1, and ROC-AUC, plus confusion matrices. Imputation is fit on
the training split only (no leakage). Depth 2 generalises best (test accuracy ≈ 0.78,
ROC-AUC ≈ 0.87); deeper trees overfit (widening train/test gap).

## Task 2 — Clustering

Features are standardised and K-Means is run for k = 2..10, with the number of clusters
chosen via the elbow method and silhouette score. Both **k = 2** and **k = 3** are profiled;
clusters are labelled **Low / Moderate / High risk** based on each cluster's mean disease
severity, and visualised in 2-D with PCA.

## Running

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
jupyter notebook
```
The notebooks read `reprocessed.hungarian.data` from the repo root.
