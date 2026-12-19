import pandas as pd
path = "data/gole-numerals-dataset/labels.csv"
df = pd.read_csv(path, dtype=str)
def get_tokens(series):
    return set(
        token
        for value in series.dropna()
        for token in str(value).replace("|", " ").split()
    )
train_tokens = get_tokens(df.loc[df["split"] == "train", "gole_glyphs"])
val_tokens = get_tokens(df.loc[df["split"] == "validation", "gole_glyphs"])
test_tokens = get_tokens(df.loc[df["split"] == "test", "gole_glyphs"])
all_tokens = get_tokens(df["gole_glyphs"])
print("TRAIN vocabulary size:", len(train_tokens))
print("FULL dataset vocabulary size:", len(all_tokens))
print("Missing from training:", sorted(all_tokens - train_tokens))
print("Unknown in validation:", sorted(val_tokens - train_tokens))
print("Unknown in test:", sorted(test_tokens - train_tokens))
print("\nVocabulary check completed.")
