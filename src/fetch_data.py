"""Download the Kaggle credit card fraud dataset into data/ (idempotent)."""
import shutil
from pathlib import Path

import kagglehub
import pandas as pd

DATASET = "mlg-ulb/creditcardfraud"
DEST = Path("data/creditcard.csv")
# Known shape of the published file; a mismatch means the source changed
# upstream, which would silently invalidate every reported metric.
EXPECTED_SHAPE = (284807, 31)


def fetch(dest: Path = DEST) -> Path:
    if dest.exists():
        return dest
    cache_dir = Path(kagglehub.dataset_download(DATASET))
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Copy out of the kagglehub cache so the pipeline reads one fixed path
    # regardless of machine or cache location.
    shutil.copy(cache_dir / "creditcard.csv", dest)
    return dest


if __name__ == "__main__":
    path = fetch()
    shape = pd.read_csv(path).shape
    assert shape == EXPECTED_SHAPE, f"Unexpected dataset shape {shape}"
    print(f"OK: {path} {shape}")
