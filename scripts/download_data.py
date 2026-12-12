"""Download UCI Online Retail (dataset 352) and convert it to data/OnlineRetail.csv.

Source: https://archive.ics.uci.edu/dataset/352/online+retail
UCI distributes an Excel file; the notebook expects OnlineRetail.csv (latin1).
Requires: pip install ucimlrepo pandas openpyxl
"""
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
TARGET = DATA_DIR / "OnlineRetail.csv"


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if TARGET.exists():
        print(f"Already present: {TARGET}")
        return
    try:
        from ucimlrepo import fetch_ucirepo
    except ImportError:
        raise SystemExit(
            "Install dependencies first: pip install ucimlrepo pandas openpyxl\n"
            "Or download manually from "
            "https://archive.ics.uci.edu/dataset/352/online+retail, convert the "
            "Excel file to CSV, and save it as data/OnlineRetail.csv (latin1)."
        )
    dataset = fetch_ucirepo(id=352)
    df = dataset.data.original
    df.to_csv(TARGET, index=False, encoding="latin1")
    print(f"Saved {TARGET} ({len(df):,} rows)")


if __name__ == "__main__":
    main()
