# E-Commerce Customer Segmentation Using Hierarchical Clustering & Dendrogram Analysis

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0%2B-orange.svg)](https://scikit-learn.org/)
[![SciPy](https://img.shields.io/badge/SciPy-Hierarchical%20Clustering-0054A6.svg)](https://scipy.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458.svg)](https://pandas.pydata.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-Data%20Viz-11557c.svg)](https://matplotlib.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

### The Problem It Solves
Raw e-commerce transaction logs contain hundreds of thousands of individual purchases that reveal little about overarching customer value. Forcing shoppers into arbitrary, fixed cluster counts often distorts natural hierarchical relationships. Retailers need an objective, bottom-up method to discover natural loyalty tiers directly from purchasing behavior.

### How It Solves It
Aggregates over 540,000 transaction records into customer-level behavioral profiles, compresses feature variance into 2 principal components using PCA (**explaining 97.39% of variance**), and applies **Ward's Minimum Variance Linkage** with Agglomerative Hierarchical Clustering to construct tree dendrograms and segment 4,372 customer accounts into 3 distinct cohorts.

---

### Quick Summary: What It Has Done & What It Does
*(Fast overview for users who want the essential takeaways without reading the full report)*

- **What It Has Done**:
  - Cleaned and aggregated 541,909 raw invoice line items into 4,372 clean customer profiles (measuring total quantity, total monetary spend, and transaction frequency).
  - Executed Principal Component Analysis (PCA), preserving **97.39% of all underlying variance** in 2 components.
  - Built SciPy Ward linkage dendrograms to visualize pairwise Euclidean distance merges and mathematically justify 3 natural customer tiers.
- **What It Does**:
  - Automatically classifies shoppers into three commercial segments:
    - **Cohort 1: High-Volume Wholesale / B2B Clients** (Bulk volume, maximum monetary spend).
    - **Cohort 2: Consistent Loyal Retailers** (High purchase frequency, steady repeat value).
    - **Cohort 3: Occasional Shoppers** (Lower frequency, seasonal promotional targets).
  - Gives e-commerce growth teams exact customer segments for targeted retention, loyalty rewards, and automated email campaigns.

---

## Segment Profiles & Behavioral Aggregation

| Cluster Tier | Customer Cohort | Key Behavioral Indicators | Targeted Action |
| :---: | :--- | :--- | :--- |
| **Tier 1** | **Wholesale Whales / VIPs** | Extreme bulk quantities + highest total spend | Dedicated account managers & wholesale pricing |
| **Tier 2** | **Loyal Repeat Shoppers** | High invoice frequency + consistent basket sizes | Early access to new arrivals & loyalty tier perks |
| **Tier 3** | **Occasional Buyers** | Single or infrequent transactions | Win-back discount codes & seasonal reminders |

### Results from the analysis

| Cluster label | Name used in the analysis | Customers |
| :---: | :--- | ---: |
| 0 | Highest Spending | 12 |
| 1 | Good Spending | 353 |
| 2 | Normal Spending | 4,007 |
| | **Total** | **4,372** |

PCA explained variance: 79.65% (PC1) + 17.74% (PC2) = 97.39%. Cluster sizes and variance come from the printed outputs in the PDF report; the tier names in the table above are an interpretation of these three clusters.

```mermaid
flowchart LR
    Logs["541,909 Transaction Logs"] --> Agg["Customer Aggregations<br/>(4,372 Buyer Profiles)"]
    Agg --> PCA["PCA Decomposition<br/>(97.39% Variance Preserved)"]
    PCA --> Dendro["Ward Linkage Dendrogram<br/>(SciPy Tree Clustering)"]
    Dendro --> Tiers["3 Customer Cohorts<br/>(Wholesale, Loyal, Occasional)"]
```

---

## Quick Start

```bash
# Clone the repository
git clone https://github.com/Umair-Nawaz0/hierarchical-clustering-customer-segmentation.git
cd hierarchical-clustering-customer-segmentation

# Install dependencies
pip install -r requirements.txt
```

### Dataset

The analysis uses the [Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail) dataset from the UCI Machine Learning Repository (541,909 invoice lines from a UK online retailer, December 2010 to December 2011). The analysis reads a CSV export of it (`OnlineRetail.csv`, read with `encoding='latin1'`); the dataset is not included in this repository.

### Files

The repository contains the exported analysis, [`hierarchical_clustering_customer_segmentation.pdf`](hierarchical_clustering_customer_segmentation.pdf), with the full code, the dendrogram and the cluster plot. The source notebook itself is not included.

### Known limitations

- **Cancelled orders are kept.** Invoices whose `InvoiceNo` starts with `C` carry negative quantities and are not filtered out before aggregation, so they offset real purchases (for example, customer 12346 has 2 invoices but a total quantity and spend of 0). Dropping cancellations, or handling returns explicitly, would give cleaner profiles.
- **Very unbalanced clusters.** 4,007 of 4,372 customers (92%) fall into one cluster and the top cluster has only 12 customers. Spend, quantity and invoice counts are heavily right-skewed; a log transform before scaling would stop a few extreme buyers from dominating the Euclidean distances.
- The number of clusters (3) is read from the dendrogram; no silhouette score or other cluster-quality metric is reported.

---

## Author

**Umair Nawaz**  
- GitHub: [@Umair-Nawaz0](https://github.com/Umair-Nawaz0)
