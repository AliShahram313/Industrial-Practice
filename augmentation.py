import pandas as pd
import re
import random

random.seed(42)

# =========================
# 1. Load dataset
# =========================
df = pd.read_excel("lutfiy_uzs_uzn.xlsx")

print("Dataset loaded successfully!")
print("Number of rows:", len(df))
print(df.columns.tolist())

# =========================
# 2. Extract sentences
# =========================
src = df["src_sent"].dropna().astype(str).str.strip().tolist()
tgt = df["tgt_sent"].dropna().astype(str).str.strip().tolist()

sentences = src + tgt

print("Valid sentences:", len(sentences))

# =========================
# 3. Train/Test Split
# =========================
split_idx = int(len(sentences) * 0.8)

train_sentences = sentences[:split_idx]
test_sentences = sentences[split_idx:]

print("Train sentences:", len(train_sentences))
print("Test sentences:", len(test_sentences))

# =========================
# 4. Remove punctuation
# =========================
def remove_punctuation(text):
    return re.sub(r"[.۔!?؟,:;()]", "", text)

# =========================
# 5. Sequential Concatenation
# =========================
def sequential_concatenation(sentences, min_size=2, max_size=4):
    samples = []
    i = 0

    while i < len(sentences) - min_size:

        group_size = random.randint(min_size, max_size)

        if i + group_size > len(sentences):
            group_size = min_size

        group = sentences[i:i + group_size]

        original_text = " ".join(group)
        clean_text = remove_punctuation(original_text)

        samples.append({
            "original_text": original_text,
            "text": clean_text,
            "method": "sequential",
            "num_sentences": group_size
        })

        i += group_size

    return samples

# =========================
# 6. Random Shuffling
# =========================
def random_shuffling(sentences, num_samples=5000,
                     min_size=2, max_size=5):

    samples = []

    for _ in range(num_samples):

        group_size = random.randint(min_size, max_size)

        selected = random.sample(sentences, group_size)

        original_text = " ".join(selected)
        clean_text = remove_punctuation(original_text)

        samples.append({
            "original_text": original_text,
            "text": clean_text,
            "method": "random_shuffling",
            "num_sentences": group_size
        })

    return samples

# =========================
# 7. Partial Merge
# =========================
def partial_merge(sentences, num_samples=5000):

    samples = []

    for _ in range(num_samples):

        s1, s2 = random.sample(sentences, 2)

        words1 = s1.split()
        words2 = s2.split()

        if len(words1) < 2 or len(words2) < 2:
            continue

        cut1 = random.randint(1, len(words1)-1)
        cut2 = random.randint(1, len(words2)-1)

        # مطابق توضیح استاد:
        # حذف ابتدای جمله اول
        # حذف انتهای جمله دوم

        part1 = words1[cut1:]
        part2 = words2[:cut2]

        merged = part1 + part2

        original_text = " ".join(merged)
        clean_text = remove_punctuation(original_text)

        samples.append({
            "original_text": original_text,
            "text": clean_text,
            "method": "partial_merge",
            "num_sentences": 2
        })

    return samples

# =========================
# 8. Apply augmentation
# =========================

train_seq = sequential_concatenation(train_sentences)

train_rand = random_shuffling(
    train_sentences,
    num_samples=5000
)

train_partial = partial_merge(
    train_sentences,
    num_samples=5000
)

test_seq = sequential_concatenation(test_sentences)

# =========================
# 9. Create final datasets
# =========================

train_all = train_seq + train_rand + train_partial

test_all = test_seq

train_df = pd.DataFrame(train_all)
test_df = pd.DataFrame(test_all)

# =========================
# 10. Save outputs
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

train_df.to_csv(
    "train_sequential.csv",
    index=False,
    encoding="utf-8-sig"
)

test_df.to_csv(
    "test_sequential.csv",
    index=False,
    encoding="utf-8-sig"
)

# =========================
# 11. Statistics
# =========================

print("\nFINAL DATASET CREATED SUCCESSFULLY")
print("Train size:", len(train_df))
print("Test size:", len(test_df))
print("\nMethod distribution:")
print(train_df["method"].value_counts())