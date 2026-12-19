"""Train Gole CTC recognizer using original and synthetic training images."""
from __future__ import annotations
import argparse
import json
import random
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from src.dataset import load_tables
from src.preprocessing import preprocess_path
from src.model import build_model, CTCLossModel
def parse_tokens(s):
    return str(s).replace("|", " ").split()
def make_vocab(labels):
    # Complete official two-digit Gole token range.
    tokens = [f"{i:02d}" for i in range(100)]
    vocab = {token: i for i, token in enumerate(tokens)}
    observed = {
        token
        for value in labels
        for token in parse_tokens(value)
    }
    unknown = observed - set(vocab)
    if unknown:
        raise ValueError(f"Unexpected Gole tokens: {sorted(unknown)}")
    return vocab
def encode(s, vocab):
    tokens = parse_tokens(s)
    unknown = set(tokens) - set(vocab)
    if unknown:
        raise ValueError(f"Unknown tokens in label: {sorted(unknown)}")
    return [vocab[token] for token in tokens]
def make_arrays(root, frame, vocab, max_len):
    xs, ys, lens = [], [], []
    for r in frame.itertuples():
        image_path = getattr(r, "image_path", None)
        if image_path is not None and pd.notna(image_path):
            path = Path(image_path)
        else:
            path = Path(root) / r.file
        if not path.exists():
            raise FileNotFoundError(path)
        x = preprocess_path(path)
        seq = encode(r.target, vocab)
        if len(seq) > max_len:
            raise ValueError(
                f"Sequence too long: {getattr(r, 'row_id', 'unknown')}"
            )
        xs.append(x)
        ys.append(seq)
        lens.append(len(seq))
    y = tf.keras.preprocessing.sequence.pad_sequences(
        ys,
        maxlen=max_len,
        padding="post",
        value=0,
        dtype="int32"
    )
    return (
        np.asarray(xs, dtype=np.float32),
        np.asarray(y, dtype=np.int32),
        np.asarray(lens, dtype=np.int32)
    )
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="data/gole-numerals-dataset")
    parser.add_argument("--out", default="artifacts")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)
    root, meta, labels = load_tables(args.root)
    # Original Gole dataset.
    gm = meta[meta.script == "gole"].copy()
    joined = gm.merge(
        labels[["row_id", "gole_glyphs"]],
        on="row_id",
        how="inner"
    )
    joined = joined.rename(columns={"gole_glyphs": "target"})
    joined["image_path"] = None
    original_train = joined[joined.split == "train"].copy()
    val = joined[
        (joined.split == "validation")
        & (joined.condition == "as_captured")
    ].copy()
    # Load synthetic training images only.
    synthetic_root = Path("data/synthetic_gole/train").resolve()
    manifest = synthetic_root / "synthetic_labels.csv"
    if not manifest.exists():
        raise FileNotFoundError(
            "Synthetic manifest missing: " + str(manifest)
        )
    synthetic = pd.read_csv(manifest, dtype=str)
    synthetic["row_id"] = [
        f"synthetic_{i:04d}" for i in range(len(synthetic))
    ]
    synthetic["target"] = synthetic["gole_glyphs"]
    synthetic["image_path"] = synthetic["file"].apply(
        lambda name: str(synthetic_root / name)
    )
    # Only original training rows and synthetic rows are combined.
    train = pd.concat(
        [original_train, synthetic],
        ignore_index=True,
        sort=False
    )
    vocab = make_vocab(train.target)
    max_len = max(
        len(parse_tokens(value)) for value in train.target
    )
    xtr, ytr, ltr = make_arrays(root, train, vocab, max_len)
    xva, yva, lva = make_arrays(root, val, vocab, max_len)
    train_ds = (
        tf.data.Dataset
        .from_tensor_slices((xtr, ytr, ltr))
        .shuffle(len(xtr), seed=args.seed)
        .batch(args.batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )
    val_ds = (
        tf.data.Dataset
        .from_tensor_slices((xva, yva, lva))
        .batch(args.batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )
    # 100 glyph classes + 1 CTC blank class.
    recognizer = build_model(n_classes=len(vocab) + 1)
    wrapper = CTCLossModel(recognizer)
    wrapper.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3)
    )
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=12,
            restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-6
        )
    ]
    wrapper.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
        verbose=1
    )
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    recognizer.save(output / "model.keras")
    vocabulary_data = {
        "token_to_id": vocab,
        "blank_id": len(vocab),
        "num_glyph_classes": len(vocab),
        "num_output_classes": len(vocab) + 1,
        "glyph_tokens": list(vocab.keys())
    }
    (output / "vocab.json").write_text(
        json.dumps(vocabulary_data, indent=2),
        encoding="utf-8"
    )
    print("\nTRAINING DATA SUMMARY")
    print("Original training images:", len(original_train))
    print("Synthetic training images:", len(synthetic))
    print("Total training images:", len(train))
    print("Clean validation images:", len(val))
    print("Gole glyph classes:", len(vocab))
    print("CTC blank class ID:", len(vocab))
    print("Total output classes:", len(vocab) + 1)
    print("Maximum label length:", max_len)
    print("Saved model:", output / "model.keras")
    print("Saved vocabulary:", output / "vocab.json")
if __name__ == "__main__":
    main()
