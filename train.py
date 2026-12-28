import random as rd
from pathlib import Path

TRAIN_SHARE = 0.9

rd.seed(1337)  # same shuffles on every run


# ---------- Load the data ----------

data = Path("data.csv").read_text(encoding="utf-8")
parts = data.splitlines()
rows = parts[1:]  # the first line is the column names


# ---------- Tokenization ----------
# Each character becomes a number: its position in the sorted vocabulary.

vocab = sorted(set(data))

stoi = {}  # character -> number
for i in range(len(vocab)):
    stoi[vocab[i]] = i


def encode(text: str) -> list[int]:
    numbers = []
    for char in text:
        numbers.append(stoi[char])
    return numbers


def decode(numbers: list[int]) -> str:
    chars = []
    for number in numbers:
        chars.append(vocab[number])
    return "".join(chars)


# ---------- Train/val split ----------
# Split by whole requests, with the same share of attacks in both parts.

attacks = []
normal = []
for row in rows:
    if row.startswith("anom"):
        attacks.append(row)
    elif row.startswith("norm"):
        normal.append(row)

# The file is sorted, so shuffle before cutting.
attacks = rd.sample(attacks, len(attacks))
normal = rd.sample(normal, len(normal))

n = int(len(attacks) * TRAIN_SHARE)
attacks_train = attacks[:n]
attacks_val = attacks[n:]

m = int(len(normal) * TRAIN_SHARE)
normal_train = normal[:m]
normal_val = normal[m:]

# Join both kinds, then shuffle so the attacks don't all come first.
train_rows = attacks_train + normal_train
val_rows = attacks_val + normal_val
train_rows = rd.sample(train_rows, len(train_rows))
val_rows = rd.sample(val_rows, len(val_rows))

# One long text for each part.
train_data = "\n".join(train_rows)
val_data = "\n".join(val_rows)

print("train:", len(attacks_train), "attacks,", len(normal_train), "normal")
print("val:", len(attacks_val), "attacks,", len(normal_val), "normal")
print("vocab:", len(vocab), "characters")
print("GET ->", encode("GET"), "->", decode(encode("GET")))
