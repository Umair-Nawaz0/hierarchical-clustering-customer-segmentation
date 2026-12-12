# Transcribed from hierarchical_clustering_customer_segmentation.pdf (cells [158]-[177]; cells [175], [176] are not shown in the PDF).
# Only adaptation: read_csv path changed from "/home/umair/Downloads/OnlineRetail.csv"
# to "data/OnlineRetail.csv". No other code was added or changed.

# %% [158]
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import linkage,dendrogram
import matplotlib.pyplot as plt

# %% [159]
df = pd.read_csv(
    "data/OnlineRetail.csv",
    encoding='latin1'
)
df

# %% [160]
df.info()

# %% [161]
df.isnull().sum()

# %% [162]
df.drop(columns=["StockCode","Description","InvoiceDate","Country"],inplace=True)

df.dropna(subset=["CustomerID"], inplace=True)
df

# %% [163]
df["TotalPrice"] = df["Quantity"]*df["UnitPrice"]
df

# %% [164]
customer_data = df.groupby("CustomerID").agg({
    "Quantity" : "sum" ,
    "TotalPrice": "sum",
    "InvoiceNo": "nunique"
})
customer_data.columns = [
    "TotalQuantity",
    "TotalSpent",
     "# of Invoices"
]
customer_data

# %% [165]
scaler = StandardScaler()
scaled_data = scaler.fit_transform(customer_data)
scaled_df = pd.DataFrame(scaled_data)
scaled_df

# %% [166]
pca = PCA(n_components=2)
final_data = pca.fit_transform(scaled_df)
final_df = pd.DataFrame(final_data)
final_df

# %% [167]
print(pca.explained_variance_ratio_)

# %% [168]
plt.figure(figsize=(12,8))
linked = linkage(final_data,method='ward')
dendrogram(linked)
plt.title("DendroGram")
plt.xlabel("Customers")
plt.ylabel("Distance")
plt.show()

# %% [169]
hc = AgglomerativeClustering(
    n_clusters = 3,
    metric = 'euclidean',
    linkage = 'ward'
)
labels = hc.fit_predict(final_data)
labels

# %% [170]
customer_data['Cluster'] = labels
customer_data

# %% [171]
customer_data['Cluster'].value_counts()

# %% [172]
print("Customers with Good Spending: \n\n")
customer_data[customer_data['Cluster'] == 1]

# %% [173]
print("Customers with Normal Spending: \n\n")
customer_data[customer_data['Cluster'] == 2]

# %% [174]
print("Customers with Highest Spending: \n\n")
customer_data[customer_data['Cluster'] == 0]

# %% [177]
plt.figure(figsize=(12,7))

plt.scatter(
    final_data[labels==0,0],
    final_data[labels==0,1],
    label='Highest Spending'
)

plt.scatter(
    final_data[labels==1,0],
    final_data[labels==1,1],
    label='Good Spending'
)

plt.scatter(
    final_data[labels==2,0],
    final_data[labels==2,1],
    label='Normal Spending'
)

plt.xlabel("PCA 1")
plt.ylabel("PCA 2")

plt.title("Customer Segmentation")

plt.legend()

plt.show()
