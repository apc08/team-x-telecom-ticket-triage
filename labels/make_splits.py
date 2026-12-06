"""Общее разбиение train/val/test 70/15/15: группы почти-дубликатов, стратификация по intent."""
import argparse

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

SEED = 42


def normalize(text: pd.Series) -> pd.Series:
  """Убирает приветствие с именем и пунктуацию, чтобы шаблонные повторы попали в одну группу."""
  text = text.astype(str).str.lower().str.replace(r"^(hi|hello|hey)[^,]*,\s*", "", regex=True)
  return text.str.replace(r"[^a-z ]", "", regex=True).str.split().str.join(" ").astype(str)

df = data.copy().reset_index(drop=True)
df["intent"] = df["intent"].astype(str)
df["sub_intent"] = df["sub_intent"].astype(str)
strat_target = df["intent"] + "__" + df["sub_intent"]
groups = normalize(df["text"])

folds = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=SEED)
split = pd.Series("train", index=df.index)
for k, (_, idx) in enumerate(folds.split(df, strat_target, groups)):
  if k < 3:
    split.iloc[idx] = "test"
  elif k < 6:
    split.iloc[idx] = "val"

if "conversation_id" in df.columns and SPLITS_OUT_PATH:
  pd.DataFrame({"conversation_id": df["conversation_id"], "split": split}).to_csv(SPLITS_OUT_PATH, index=False)

df["split"] = split
train = df[df["split"] == "train"].drop(columns=["split"]).reset_index(drop=True)
val = df[df["split"] == "val"].drop(columns=["split"]).reset_index(drop=True)
test = df[df["split"] == "test"].drop(columns=["split"]).reset_index(drop=True)

print(split.value_counts().to_string())
print(f"train: {len(train)}, val: {len(val)}, test: {len(test)}")
leaked = groups.groupby(split).apply(set)
print("Общих групп train/test:", len(leaked["train"] & leaked["test"]), "train/val:", len(leaked["train"] & leaked["val"]))
print(pd.crosstab(df["intent"], split, normalize="columns").round(3).to_string())
print("Уникальных sub_intent в train/val/test:", train["sub_intent"].nunique(), val["sub_intent"].nunique(), test["sub_intent"].nunique())
