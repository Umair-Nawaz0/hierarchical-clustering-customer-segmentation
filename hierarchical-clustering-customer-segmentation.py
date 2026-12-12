# %%
# # Hierarchical Clustering — Customer Segmentation (methodology-fixed version)
#
# Structure follows the original PDF analysis (load → customer aggregation → scaling → PCA →
# Ward dendrogram → Agglomerative Clustering → cluster profiles/plot), with these fixes:
#
# 1. **Cancellations/returns removed before aggregation** — invoices starting with `C`,
#    `Quantity <= 0`, `UnitPrice <= 0`, and rows with no `CustomerID` are filtered out, so
#    cancelled orders no longer cancel out real purchases in a customer's totals.
# 2. **`log1p` transform** on the heavily right-skewed customer totals (quantity, spend,
#    invoice count) before scaling, so a few extreme buyers do not dominate Euclidean
#    distances (the original run put 4,007 of 4,372 customers — 92% — in one cluster).
# 3. **Silhouette scores for k = 2..6** choose the number of clusters, instead of reading
#    k = 3 off the dendrogram by eye.
# 4. **Cluster names are validated against actual averages** — profiles are printed with
#    mean/median quantity, spend and invoices per cluster, sorted by mean spend; plot
#    labels stay generic (`Cluster i, n=...`) until those averages justify a name.
#
# The original exact-PDF transcription is preserved in git history.

# %%
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import linkage, dendrogram
import matplotlib.pyplot as plt

# %%
df = pd.read_csv(
    "data/OnlineRetail.csv",
    encoding='latin1'
)
df

# %%
df.info()

# %%
df.isnull().sum()

# %%
# ## Cleaning: remove cancellations, returns and unidentified customers
#
# In the original analysis these rows were kept, so a cancelled invoice (negative
# quantity) subtracted from a customer's real purchases. Each filter below is
# counted and printed so the row loss is auditable.

# %%
rows_before = len(df)

# Cancelled invoices: InvoiceNo starting with "C" (negative quantities).
is_cancellation = df["InvoiceNo"].astype(str).str.startswith("C")
# Returns / data errors: non-positive quantity or price.
is_nonpositive = (df["Quantity"] <= 0) | (df["UnitPrice"] <= 0)
# Rows that cannot be attributed to a customer.
is_missing_customer = df["CustomerID"].isna()

print(f"Rows before cleaning:        {rows_before:,}")
print(f"Cancellation invoices (C*):  {is_cancellation.sum():,}")
print(f"Quantity/UnitPrice <= 0:     {is_nonpositive.sum():,}")
print(f"Missing CustomerID:          {is_missing_customer.sum():,}")

df = df[~(is_cancellation | is_nonpositive | is_missing_customer)].copy()
print(f"Rows after cleaning:         {len(df):,} "
      f"({rows_before - len(df):,} removed)")

df.drop(columns=["StockCode", "Description", "InvoiceDate", "Country"], inplace=True)
df

# %%
df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]
df

# %%
customer_data = df.groupby("CustomerID").agg({
    "Quantity": "sum",
    "TotalPrice": "sum",
    "InvoiceNo": "nunique"
})
customer_data.columns = [
    "TotalQuantity",
    "TotalSpent",
    "# of Invoices"
]
customer_data

# %%
# ## Log-transform the skewed totals, then scale
#
# Total quantity, total spend and invoice count are heavily right-skewed: a few
# wholesale-scale buyers are orders of magnitude above the median customer. On raw
# values, Euclidean distance is dominated by those extremes — which is how the
# original run ended up with 92% of customers in a single cluster. `log1p`
# compresses the tail while keeping zero at zero (all totals here are positive
# after cleaning); scaling then puts the three features on comparable units.

# %%
print("Skewness before log1p:")
print(customer_data.skew())

log_data = np.log1p(customer_data)

print("\nSkewness after log1p:")
print(log_data.skew())

scaler = StandardScaler()
scaled_data = scaler.fit_transform(log_data)
scaled_df = pd.DataFrame(scaled_data, columns=customer_data.columns,
                         index=customer_data.index)
scaled_df

# %%
pca = PCA(n_components=2)
final_data = pca.fit_transform(scaled_df)
final_df = pd.DataFrame(final_data, columns=["PCA 1", "PCA 2"],
                        index=customer_data.index)
final_df

# %%
print("PCA explained variance ratio:", pca.explained_variance_ratio_)
print("Total variance explained by 2 PCs:",
      pca.explained_variance_ratio_.sum())

# %%
# Truncated dendrogram: the full tree over thousands of customers is unreadable,
# so only the last 30 merges are shown (structure, not every leaf).
plt.figure(figsize=(12, 8))
linked = linkage(final_data, method='ward')
dendrogram(linked, truncate_mode='lastp', p=30)
plt.title("Dendrogram (Ward linkage, last 30 merges)")
plt.xlabel("Customers / merged clusters")
plt.ylabel("Distance")
plt.show()

# %%
# ## Choose k with silhouette scores (not by eye)
#
# The original analysis fixed k = 3 from the dendrogram and reported no
# cluster-quality metric. Here Ward clustering is run for k = 2..6 and scored
# with the silhouette coefficient on the 2-PC space (sampled to 2,000 customers
# for speed, fixed seed). The best-scoring k is used for the final segmentation.
# Note: silhouette tends to favour small k, so treat the chosen k as evidence to
# weigh against the dendrogram and the profiles below, not as ground truth.

# %%
silhouette_scores = {}
for k in range(2, 7):
    labels_k = AgglomerativeClustering(
        n_clusters=k, metric='euclidean', linkage='ward'
    ).fit_predict(final_data)
    silhouette_scores[k] = silhouette_score(
        final_data, labels_k, sample_size=2000, random_state=42
    )
    print(f"k = {k}: silhouette = {silhouette_scores[k]:.4f}")

best_k = max(silhouette_scores, key=silhouette_scores.get)
print(f"\nBest k by silhouette: {best_k} "
      f"(silhouette = {silhouette_scores[best_k]:.4f})")

# %%
hc = AgglomerativeClustering(
    n_clusters=best_k,
    metric='euclidean',
    linkage='ward'
)
labels = hc.fit_predict(final_data)
labels

# %%
customer_data['Cluster'] = labels
customer_data

# %%
customer_data['Cluster'].value_counts().sort_index()

# %%
# ## Validate cluster profiles with actual averages
#
# Cluster labels are arbitrary integers — they mean nothing until compared with
# the customers' real totals. This profile table (counts, share, and mean/median
# quantity, spend and invoices, sorted by mean spend) is what any segment name
# must be justified from. If one cluster still holds the overwhelming majority
# of customers, say so rather than dressing it up as balanced tiers.

# %%
profile = (
    customer_data.groupby('Cluster')
    .agg(
        Customers=('TotalSpent', 'size'),
        MeanQuantity=('TotalQuantity', 'mean'),
        MedianQuantity=('TotalQuantity', 'median'),
        MeanSpent=('TotalSpent', 'mean'),
        MedianSpent=('TotalSpent', 'median'),
        MeanInvoices=('# of Invoices', 'mean'),
        MedianInvoices=('# of Invoices', 'median'),
    )
    .sort_values('MeanSpent', ascending=False)
)
profile['Share_%'] = 100 * profile['Customers'] / profile['Customers'].sum()
profile

# %%
# Per-cluster members, in mean-spend order (highest first), for inspection.
for cluster in profile.index:
    members = customer_data[customer_data['Cluster'] == cluster]
    print(f"\nCluster {cluster}: {len(members):,} customers, "
          f"mean spend {members['TotalSpent'].mean():,.2f}, "
          f"median spend {members['TotalSpent'].median():,.2f}, "
          f"mean invoices {members['# of Invoices'].mean():.2f}")
    print(members.head())

# %%
plt.figure(figsize=(12, 7))

# Generic labels with sizes: names like "Highest Spending" are only used if the
# profile table above actually supports them for the k that was chosen.
for cluster in sorted(customer_data['Cluster'].unique()):
    mask = labels == cluster
    plt.scatter(
        final_data[mask, 0],
        final_data[mask, 1],
        label=f"Cluster {cluster} (n={mask.sum():,})",
        alpha=0.6,
    )

plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.title(f"Customer Segmentation (k={best_k}, Ward linkage on log-scaled features)")
plt.legend()
plt.show()
