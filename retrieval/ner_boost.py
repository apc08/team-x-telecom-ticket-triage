"""Поиск с учетом сущностей NER: три способа добавить сущности к схеме Qwen3-Embedding + реранкер. Вес выбирается по val."""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "retrieval")]

from compare import metrics  # noqa: E402
from ner.ner_v2.ner_inference import NERPredictor  # noqa: E402
from retriever import Retriever, zscore  # noqa: E402

NER_DIR = ROOT / "ner" / "ner_v2" / "ner_v2_artifacts_shared_split"
WEIGHTS = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7]


def entity_query(text, entities):
    """Сообщение со списком сущностей в конце, так их видят эмбеддер и реранкер."""
    if not entities:
        return text
    return text + "\nDetails: " + "; ".join(f"{e['label'].lower().replace('_', ' ')}: {e['text']}" for e in entities)


def lexical_matches(entities, top, art_texts):
    """Сколько сущностей сообщения встречается в тексте каждой статьи-кандидата."""
    patterns = [re.compile(rf"\b{re.escape(e['text'].lower())}\b") for e in entities if len(e["text"]) >= 3]
    return np.array([sum(bool(p.search(art_texts[i])) for p in patterns) for i in top], dtype=float)


def label_prior(train_entities, train_sub, sub_intents, labels):
    """Бернуллиевский наивный Байес: log P(sub-intent | какие типы сущностей есть в сообщении), оценка по train."""
    present = np.array([[lab in {e["label"] for e in ents} for lab in labels] for ents in train_entities], dtype=float)
    y = np.array([sub_intents.index(s) for s in train_sub])
    counts = np.array([(y == k).sum() for k in range(len(sub_intents))], dtype=float)
    p = np.array([(present[y == k].sum(axis=0) + 1) / (counts[k] + 2) for k in range(len(sub_intents))])
    log_prior = np.log((counts + 1) / (counts.sum() + len(sub_intents)))

    def score(entities):
        x = np.array([lab in {e["label"] for e in entities} for lab in labels], dtype=float)
        return log_prior + (x * np.log(p) + (1 - x) * np.log(1 - p)).sum(axis=1)
    return score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", default=str(ROOT / "labels/v3_finetuned/labels_fixed.csv"))
    parser.add_argument("--splits", default=str(ROOT / "labels/v3_finetuned/splits_fixed.csv"))
    parser.add_argument("--limit", type=int, default=0, help="сообщений на сплит, для проверки скрипта")
    parser.add_argument("--out", default=str(ROOT / "retrieval/results"))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    data = pd.read_csv(args.labels, keep_default_na=False).merge(pd.read_csv(args.splits), on="conversation_id")
    splits = {s: data[data["split"] == s] for s in ["train", "val", "test"]}
    if args.limit:
        splits = {s: d.head(args.limit) for s, d in splits.items()}

    ner = NERPredictor(NER_DIR)
    entities = {s: ner.predict_batch(d["text"].tolist()) for s, d in splits.items()}
    del ner
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    retriever = Retriever()
    art_sub = [a["sub_intent"] for a in retriever.articles]
    art_texts = [t.lower() for t in retriever.texts]
    sub_intents = sorted(set(data["sub_intent"]))
    by_sub = {s: {i for i, a in enumerate(art_sub) if a == s} for s in sub_intents}
    labels = sorted({e["label"] for ents in entities["train"] for e in ents})
    prior = label_prior(entities["train"], splits["train"]["sub_intent"].tolist(), sub_intents, labels)

    rows = []
    for name in ["val", "test"]:
        d, ents = splits[name], entities[name]
        relevant = [by_sub[s] for s in d["sub_intent"]]
        has = np.array([bool(e) for e in ents])
        top, score, _, _ = retriever.rank(d["text"].tolist())
        top_q, score_q, _, _ = retriever.rank([entity_query(t, e) for t, e in zip(d["text"], ents)])
        lexical = zscore(np.array([lexical_matches(e, row, art_texts) for e, row in zip(ents, top)]))
        nb = zscore(np.array([prior(e)[[sub_intents.index(art_sub[i]) for i in row]] for e, row in zip(ents, top)]))

        def add(method, ranking):
            rows.append({"набор": name, "метод": method, **metrics(ranking, relevant), "доля с сущностями": has.mean(),
                         "MRR с сущностями": metrics(ranking[has], [r for r, h in zip(relevant, has) if h])["MRR"]})

        add("без NER", top)
        add("сущности в запросе", top_q)
        for w in WEIGHTS:
            for method, boost in [("совпадение сущностей со статьей", lexical), ("типы сущностей -> sub-intent", nb)]:
                order = np.argsort(-(score + w * boost), axis=1, kind="stable")
                add(f"{method}, вес {w}", np.take_along_axis(top, order, axis=1))
        print(f"{name}: готово", flush=True)

    table = pd.DataFrame(rows).round(3)
    table.to_csv(out / "ner_boost.csv", index=False)
    print(table.pivot(index="метод", columns="набор", values="MRR").sort_values("val", ascending=False).to_string())


if __name__ == "__main__":
    main()
