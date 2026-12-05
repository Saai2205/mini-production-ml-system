"""Download creditcard.csv (ULB / Kaggle Credit Card Fraud Detection) into data/."""
import shutil
import urllib.request
from pathlib import Path

URL = ("https://drive.usercontent.google.com/download"
       "?id=1VpG5rT9KM0W1TwEiLLTU8xb5a7WU8b5x&export=download&confirm=t")
TARGET = Path(__file__).resolve().parent / "creditcard.csv"


def main() -> None:
    if TARGET.exists():
        print(f"Already present: {TARGET}")
        return
    partial = TARGET.with_suffix(".part")
    with urllib.request.urlopen(URL, timeout=300) as response, open(partial, "wb") as out:
        shutil.copyfileobj(response, out)
    with open(partial, "rb") as fh:
        if b"Class" not in fh.readline():
            partial.unlink()
            raise SystemExit("Download is not the expected CSV. Get creditcard.csv from Kaggle "
                             "(mlg-ulb/creditcardfraud) and place it in data/.")
    partial.rename(TARGET)
    print(f"Saved: {TARGET}")


if __name__ == "__main__":
    main()
