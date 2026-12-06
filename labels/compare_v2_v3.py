"""Сравнение разметки v3 с v2: невалидные ответы, совпадение, распределения, примеры расхождений."""
import argparse
import json
from pathlib import Path

import pandas as pd

FIELDS = ["intent", "sub_intent", "sentiment", "urgency"]
V2_TO_V3 = json.loads((Path(__file__).parent / "taxonomy_v3.json").read_text(encoding="utf-8"))["v2_to_v3"]

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--v2", required=True, help="CSV разметки v2")
parser.add_argument("--v3", required=True, help="labels.csv после label_v3.py")
parser.add_argument("--examples", type=int, default=15)
args = parser.parse_args()

v3 = pd.read_csv(args.v3, keep_default_na=False)
v2 = pd.read_csv(args.v2)[["conversation_id"] + FIELDS]
# старые названия слитых sub-intent переводим в новые, иначе слияние считалось бы расхождением
v2["sub_intent"] = v2["sub_intent"].replace(V2_TO_V3)
df = v3.merge(v2, on="conversation_id", suffixes=("_v3", "_v2"))
n = len(df)

print(f"Сообщений: {n}")
invalid = df[[f + "_v3" for f in FIELDS]].eq("")
print(f"Хотя бы одно поле не по таксономии: {invalid.any(axis=1).sum()} ({invalid.any(axis=1).mean():.1%})")
for f in FIELDS:
    print(f"  {f}: {invalid[f + '_v3'].sum()}")

print("\nСовпадение с v2 (пустые значения считаются расхождением):")
for f in FIELDS:
    print(f"  {f}: {(df[f + '_v3'] == df[f + '_v2']).mean():.3f}")
both = (df["intent_v3"] == df["intent_v2"]) & (df["sub_intent_v3"] == df["sub_intent_v2"])
print(f"  intent + sub_intent: {both.mean():.3f}")

for f in FIELDS:
    dist = pd.DataFrame({"v3": df[f + "_v3"].value_counts(), "v2": df[f + "_v2"].value_counts()})
    print(f"\nРаспределение {f}:")
    print(dist.fillna(0).astype(int).sort_values("v3", ascending=False).to_string())

for f in ["sentiment", "urgency"]:
    print(f"\n{f}: строки v2, столбцы v3")
    print(pd.crosstab(df[f + "_v2"], df[f + "_v3"]).to_string())

print("\nПары intent v2 -> v3 при расхождении:")
diff_intent = df[df["intent_v3"] != df["intent_v2"]]
print((diff_intent["intent_v2"] + " -> " + diff_intent["intent_v3"]).value_counts().head(15).to_string())

diff = df[(df[[f + "_v3" for f in FIELDS]].values != df[[f + "_v2" for f in FIELDS]].values).any(axis=1)]
print(f"\nПримеры расхождений ({min(args.examples, len(diff))} из {len(diff)}):")
for row in diff.sample(min(args.examples, len(diff)), random_state=42).itertuples():
    print(f"\n{row.text[:300]}")
    for f in FIELDS:
        mark = "" if getattr(row, f + "_v3") == getattr(row, f + "_v2") else "  <-"
        print(f"  {f}: v2={getattr(row, f + '_v2')} | v3={getattr(row, f + '_v3')}{mark}")
