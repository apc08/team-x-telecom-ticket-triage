"""Общее разбиение train/val/test 70/15/15: группы почти-дубликатов, стратификация по intent."""
import argparse

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

SEED = 42


def normalize(text):
    """Убирает приветствие с именем и пунктуацию, чтобы шаблонные повторы попали в одну группу."""
    text = text.str.lower().str.replace(r"^(hi|hello|hey)[^,]*,\s*", "", regex=True)
    return text.str.replace(r"[^a-z ]", "", regex=True).str.split().str.join(" ")


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--labels", required=True, help="CSV с колонками conversation_id, text, intent")
parser.add_argument("--out", required=True, help="путь к splits.csv, рядом пишется splits_nan_removed.csv")
args = parser.parse_args()

df = pd.read_csv(args.labels, keep_default_na=False)
groups = normalize(df["text"])

# 20 фолдов по 5%: три идут в test, три в val, остальные в train
folds = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=SEED)
split = pd.Series("train", index=df.index)
for k, (_, idx) in enumerate(folds.split(df, df["intent"], groups)):
    if k < 3:
        split.iloc[idx] = "test"
    elif k < 6:
        split.iloc[idx] = "val"

splits = pd.DataFrame({"conversation_id": df["conversation_id"], "split": split})
splits.to_csv(args.out, index=False)
# то же разбиение без строк с пустыми метками; пересчитывать его на урезанном файле нельзя, части поменяются
complete = (df[["intent", "sub_intent", "sentiment", "urgency"]] != "").all(axis=1)
splits[complete].to_csv(args.out.replace("splits.csv", "splits_nan_removed.csv"), index=False)
print(split.value_counts().to_string())
leaked = groups.groupby(split).apply(set)
print("Общих групп train/test:", len(leaked["train"] & leaked["test"]), "train/val:", len(leaked["train"] & leaked["val"]))
print(pd.crosstab(df["intent"], split, normalize="columns").round(3).to_string())
