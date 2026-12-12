# Hierarchical Clustering — Customer Segmentation

Customer segmentation of the UCI **Online Retail** transactions with Ward-linkage
Agglomerative (hierarchical) clustering on per-customer purchase totals, visualised
with PCA and a dendrogram. This is a learning/portfolio analysis, not a production
segmentation system.

> **History note:** the first version of the notebook/script in this repo was an
> exact transcription of the original PDF report. That transcription is preserved
> in git history. The current code fixes the methodology issues listed below;
> the PDF remains in the repo as the original report.

## Overview

Each customer is summarised by three behavioural totals — total quantity bought,
total amount spent, and number of distinct invoices. After cleaning and a log
transform, the features are standardised, reduced to two principal components for
visualisation, and clustered with Ward linkage. The number of clusters is chosen
by silhouette score, and every cluster is profiled with its actual average
quantity/spend/invoices before any segment name is attached to it.

## Dataset

[Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail), UCI Machine
Learning Repository dataset 352: 541,909 invoice lines from a UK online retailer
(December 2010 – December 2011). The raw data is **not committed** to this repo.

To get it:

```bash
pip install -r requirements.txt
python scripts/download_data.py   # downloads UCI 352, writes data/OnlineRetail.csv
```

or download the Excel file from UCI manually, convert it to CSV, and save it as
`data/OnlineRetail.csv` (the code reads it with `encoding='latin1'`). See
[`data/README.md`](data/README.md).

## How to run

```bash
git clone https://github.com/Umair-Nawaz0/hierarchical-clustering-customer-segmentation.git
cd hierarchical-clustering-customer-segmentation
pip install -r requirements.txt
python scripts/download_data.py
jupyter notebook hierarchical-clustering-customer-segmentation.ipynb
# or run the script version:
python hierarchical-clustering-customer-segmentation.py
```

## Methodology (and what was fixed)

The original PDF analysis aggregated all rows as-is, scaled the raw totals, fixed
k = 3 from the dendrogram, and named the clusters by assumed spending level. The
current version keeps that overall structure but fixes:

1. **Cancellations/returns filtered before aggregation.** Invoices whose
   `InvoiceNo` starts with `C`, rows with `Quantity <= 0` or `UnitPrice <= 0`, and
   rows with missing `CustomerID` are removed (counts printed). Previously a
   cancelled order subtracted from a customer's real purchases — e.g. a customer
   could end up with 2 invoices but zero total quantity and spend.
2. **`log1p` transform before scaling.** Quantity, spend and invoice counts are
   heavily right-skewed; on raw values a few extreme buyers dominate Euclidean
   distances. Skewness before/after the transform is printed.
3. **Silhouette score chooses k.** Ward clustering is evaluated for k = 2..6
   (silhouette on the 2-PC space, sampled to 2,000 customers, seed fixed) and the
   best k is used, instead of reading k = 3 off the dendrogram with no quality
   metric. The dendrogram is truncated to the last 30 merges so it is readable.
4. **Profiles validated with actual averages.** The notebook prints, per cluster,
   customer count/share and mean/median quantity, spend and invoices, sorted by
   mean spend. Plot labels stay generic (`Cluster i (n=...)`); descriptive names
   are only justified if those averages support them.

## Results — honest status

**Original run (from the PDF, before the fixes):**

| Cluster (original label) | Name used originally | Customers |
| :---: | :--- | ---: |
| 0 | Highest Spending | 12 |
| 1 | Good Spending | 353 |
| 2 | Normal Spending | 4,007 |
| | **Total** | **4,372** |

PCA explained variance was 0.797 (PC1) + 0.177 (PC2) ≈ 97.4%. Note what this
actually shows: **92% of customers fell into a single cluster** and the "top"
cluster had 12 customers — a symptom of clustering raw, skewed totals that
include cancellations, not evidence of three balanced loyalty tiers. No
silhouette or other cluster-quality score was reported.

**After the fixes: metrics pending rerun.** The fixed code has not yet been
re-executed against the full dataset, so no new cluster sizes, silhouette
scores or PCA variance are claimed here. Run the notebook (see above) and the
printed silhouette table, chosen k, PCA variance and profile table are the
results to report; this section should then be updated with those real numbers
in a before/after comparison.

## Limitations

- Only three aggregate features are used (quantity, spend, invoice count); recency,
  product mix, returns behaviour and geography are ignored, so segments are coarse.
- PCA to 2 components is for visualisation, but clustering is also done in that
  2-PC space, discarding whatever variance the third component carried.
- Silhouette score tends to favour small k and compact, spherical clusters; it is
  evidence for choosing k, not proof that the segments are commercially meaningful.
- Hierarchical clustering on thousands of customers does not scale to very large
  customer bases without sampling or approximation.
- Segment names/actions (e.g. wholesale vs. occasional buyers) require the
  profile averages plus business context; the algorithm alone does not provide them.

## Files

- `hierarchical-clustering-customer-segmentation.ipynb` / `.py` — the fixed analysis
  (kept in sync; the `.py` is the same cells as a script).
- `hierarchical_clustering_customer_segmentation.pdf` — original report (pre-fix).
- `scripts/download_data.py` — downloads UCI dataset 352 to `data/OnlineRetail.csv`.
- `data/README.md` — dataset details. Raw data is git-ignored, never committed.

## License

MIT — see [LICENSE](LICENSE). © 2026 Sardar Umair Nawaz Khan.

## Author

**Sardar Umair Nawaz Khan** — GitHub: [@Umair-Nawaz0](https://github.com/Umair-Nawaz0)
