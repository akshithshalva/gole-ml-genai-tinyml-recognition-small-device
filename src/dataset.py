"""Dataset validation and deterministic loading for the published CSV schema."""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd

REQUIRED_META = {"file", "script", "split", "condition", "row_id", "label", "n_glyphs"}
REQUIRED_LABELS = {"row_id", "page", "split", "decimal", "gole_value", "gole_glyphs"}

def load_tables(root: str | Path):
    root = Path(root)
    meta_path, labels_path = root / "metadata.csv", root / "labels.csv"
    if not meta_path.exists() or not labels_path.exists():
        raise FileNotFoundError(
            f"Expected {meta_path} and {labels_path}. Extract the Kaggle dataset "
            "under data/gole-numerals-dataset/ first."
        )
    meta = pd.read_csv(meta_path, dtype={"row_id": str, "label": str})
    labels = pd.read_csv(labels_path, dtype={"row_id": str, "decimal": str,
                                             "gole_value": str, "gole_glyphs": str})
    missing_m = REQUIRED_META - set(meta.columns)
    missing_l = REQUIRED_LABELS - set(labels.columns)
    if missing_m or missing_l:
        raise ValueError(f"CSV schema mismatch: metadata missing={sorted(missing_m)}, "
                         f"labels missing={sorted(missing_l)}")
    if meta["row_id"].isna().any() or labels["row_id"].isna().any():
        raise ValueError("row_id contains missing values")
    return root, meta, labels

def inspect(root):
    root, meta, labels = load_tables(root)
    print(f"metadata rows: {len(meta)}")
    print(f"label rows: {len(labels)}")
    print("\nimages by split/script/condition:")
    print(meta.groupby(["split", "script", "condition"]).size().to_string())
    print("\nunique row IDs by split:")
    print(labels.groupby("split")["row_id"].nunique().to_string())
    overlap = {}
    for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        sa = set(labels.loc[labels.split == a, "row_id"])
        sb = set(labels.loc[labels.split == b, "row_id"])
        overlap[f"{a}/{b}"] = len(sa & sb)
    print("\nrow_id overlap (must all be zero):", overlap)
    missing = [f for f in meta["file"] if not (root / str(f)).is_file()]
    print("missing image files:", len(missing))
    if missing[:10]:
        print("first missing:", missing[:10])
    return meta, labels

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/gole-numerals-dataset")
    ap.add_argument("--inspect", action="store_true")
    args = ap.parse_args()
    inspect(args.root)

if __name__ == "__main__":
    main()
