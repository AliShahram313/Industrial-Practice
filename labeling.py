import pandas as pd
import re

# =========================
# Load dataset
# =========================
train_df = pd.read_csv("train_final.csv")
test_df = pd.read_csv("test_final.csv")

# =========================
# Tokenizer
# =========================
def tokenize(text):
    return text.split()

# =========================
# Remove punctuation
# =========================
def remove_punctuation(text):
    return re.sub(r"[.۔!?؟,:;()]", "", text)

# =========================
# Create labels from ORIGINAL text
# Last token of each sentence = 1
# =========================
def create_labels(original_text):

    sentences = re.split(r"[.۔!?؟]+", str(original_text))

    tokens = []
    labels = []

    for sent in sentences:

        sent = sent.strip()

        if not sent:
            continue

        words = sent.split()

        if len(words) == 0:
            continue

        for i, word in enumerate(words):

            tokens.append(word)

            if i == len(words) - 1:
                labels.append(1)
            else:
                labels.append(0)

    return (
        " ".join(tokens),
        " ".join(map(str, labels))
    )

# =========================
# Process dataframe
# =========================
def process_df(df):

    token_texts = []
    label_texts = []

    for original_text in df["original_text"]:

        tokens, labels = create_labels(original_text)

        token_texts.append(tokens)
        label_texts.append(labels)

    df["tokens"] = token_texts
    df["labels"] = label_texts

    return df

# =========================
# Apply
# =========================
train_df = process_df(train_df)
test_df = process_df(test_df)

# =========================
# Save
# =========================
train_df.to_csv(
    "train_final.csv",
    index=False,
    encoding="utf-8-sig"
)

test_df.to_csv(
    "test_final.csv",
    index=False,
    encoding="utf-8-sig"
)

print("DONE - LABELS REGENERATED")

print("\nTrain size:", len(train_df))
print("Test size:", len(test_df))

print("\nSample:")
print(train_df[["method", "num_sentences"]].head())