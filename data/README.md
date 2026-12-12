# Dataset

**Online Retail** — UCI Machine Learning Repository, dataset 352.
Source: https://archive.ics.uci.edu/dataset/352/online+retail

- Expected file: `data/OnlineRetail.csv` (541,909 invoice lines; read with
  `encoding='latin1'`). The notebook/script filters out cancellations
  (`InvoiceNo` starting with `C`), non-positive quantity/price rows and missing
  `CustomerID`s before aggregating to customer level.
- UCI distributes this dataset as an Excel file (`Online Retail.xlsx`); the code
  expects a CSV export named `OnlineRetail.csv`.
- Run `python scripts/download_data.py` to download the UCI file and convert it
  to `data/OnlineRetail.csv` (latin1), or convert it manually and place the CSV here.
- The raw data is large and is **not committed** to this repository (git-ignored).
