"""Сравнение схем retrieval: эмбеддер, смесь с BM25, реранкер поверх. Параметры выбираются по val."""
import argparse
import json
import re

import numpy as np
import pandas as pd
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from retriever import EMBEDDER, QUERY_PREFIX, RERANKER, TOP, article_text, clean_query, zscore

# модель -> (префикс запроса, префикс документа)
EMBEDDERS = {
    EMBEDDER: (QUERY_PREFIX, ""),
    "BAAI/bge-base-en-v1.5": ("Represent this sentence for searching relevant passages: ", ""),
    "intfloat/e5-base-v2": ("query: ", "passage: "),
    "Alibaba-NLP/gte-base-en-v1.5": ("", ""),
}
KS = [1, 3, 5]
RRF_KS = [10, 60]
RRF_WEIGHTS = [0.1, 0.2, 0.3, 0.5, 1.0]
ALPHAS = [0.5, 0.7, 0.9]
RERANK_WEIGHTS = [0.1, 0.2, 0.3, 0.5, 0.7, 1.0]


def short_text(a):
    return f"{a['title']}. {a['applies_when']}"


def tokens(text):
    # без стоп-слов BM25 ранжирует по "i'm", "calling", "having", а не по теме
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in ENGLISH_STOP_WORDS]


def rank_rows(s):
    return np.argsort(-s, axis=1, kind="stable")


def rrf(r_dense, r_bm25, w, k):
    """Взвешенный Reciprocal Rank Fusion: вес dense 1, вес BM25 w."""
    rows, pos = np.arange(len(r_dense))[:, None], 1 / (k + np.arange(1, r_dense.shape[1] + 1))
    scores = np.zeros(r_dense.shape)
    scores[rows, r_dense] += pos
    scores[rows, r_bm25] += w * pos
    return scores


def minmax(s):
    lo, hi = s.min(axis=1, keepdims=True), s.max(axis=1, keepdims=True)
    return (s - lo) / np.where(hi > lo, hi - lo, 1)


def metrics(rankings, relevant):
    """Recall@k (есть ли релевантная статья в топ-k) и MRR по первой релевантной."""
    hits = np.array([[a in rel for a in r[:max(KS)]] for r, rel in zip(rankings, relevant)])
    result = {f"R@{k}": hits[:, :k].any(axis=1).mean() for k in KS}
    ranks = [next((i + 1 for i, a in enumerate(r) if a in rel), None) for r, rel in zip(rankings, relevant)]
    result["MRR"] = np.mean([1 / x if x else 0 for x in ranks])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--articles", default="retrieval/kb/articles.jsonl")
    parser.add_argument("--queries", default="retrieval/kb/queries.jsonl", help="синтетические запросы")
    parser.add_argument("--labels", default="labels/v3_finetuned/labels_fixed.csv")
    parser.add_argument("--splits", default="labels/v3_finetuned/splits_fixed.csv")
    parser.add_argument("--embedder", default=EMBEDDER, choices=list(EMBEDDERS))
    parser.add_argument("--out", required=True, help="CSV с метриками всех вариантов")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    kwargs = {"model_kwargs": {"torch_dtype": torch.float16}} if device == "cuda" else {}

    with open(args.articles, encoding="utf-8") as f:
        articles = [json.loads(line) for line in f]
    ids = [a["id"] for a in articles]
    art_sub = np.array([a["sub_intent"] for a in articles])
    by_sub = {s: set(np.where(art_sub == s)[0]) for s in set(art_sub)}
    labels = pd.read_csv(args.labels, keep_default_na=False).merge(pd.read_csv(args.splits), on="conversation_id")
    synth = pd.read_json(args.queries, lines=True)
    # реальное сообщение: релевантна любая статья его sub-intent; синтетика: статья, по которой запрос написан
    sets = {f"real_{s}": (labels.loc[labels["split"] == s, "text"].map(clean_query).tolist(),
                          [by_sub[x] for x in labels.loc[labels["split"] == s, "sub_intent"]]) for s in ["val", "test"]}
    sets["synthetic"] = (synth["query"].map(clean_query).tolist(), [{ids.index(a)} for a in synth["article_id"]])

    docs = {"full": [article_text(a) for a in articles], "short": [short_text(a) for a in articles]}
    bm25 = BM25Okapi([tokens(d) for d in docs["full"]])
    q_prefix, d_prefix = EMBEDDERS[args.embedder]
    model = SentenceTransformer(args.embedder, device=device, trust_remote_code=True, **kwargs)
    emb = {v: model.encode([d_prefix + d for d in texts], normalize_embeddings=True) for v, texts in docs.items()}

    variants, dense_full = {}, {}
    for name, (queries, _) in sets.items():
        q_emb = model.encode([q_prefix + q for q in queries], normalize_embeddings=True, batch_size=64)
        dense = {v: q_emb @ e.T for v, e in emb.items()}
        b = np.array([bm25.get_scores(tokens(q)) for q in queries])
        dense_full[name] = dense["full"]
        v = {f"dense_{d}": rank_rows(s) for d, s in dense.items()}
        for d, s in dense.items():
            for k in RRF_KS:
                for w in RRF_WEIGHTS:
                    v[f"rrf_{d}+bm25_k{k}_w{w}"] = rank_rows(rrf(rank_rows(s), rank_rows(b), w, k))
            for a in ALPHAS:
                v[f"lin_{d}+bm25_a{a}"] = rank_rows(a * minmax(s) + (1 - a) * minmax(b))
        variants[name] = v
    del model
    if device == "cuda":
        torch.cuda.empty_cache()

    rows = [{"набор": name, "метод": m, **metrics(r, sets[name][1])} for name in sets for m, r in variants[name].items()]
    reranker = CrossEncoder(RERANKER, device=device, **kwargs)
    for name, (queries, relevant) in sets.items():
        top = variants[name]["dense_full"][:, :TOP]
        pairs = [(q, docs["full"][i]) for q, row in zip(queries, top) for i in row]
        rr = reranker.predict(pairs, batch_size=64).reshape(top.shape)
        ds = np.take_along_axis(dense_full[name], top, axis=1)
        for w in RERANK_WEIGHTS:
            order = np.argsort(-(w * zscore(rr) + (1 - w) * zscore(ds)), axis=1, kind="stable")
            rows.append({"набор": name, "метод": f"dense_full+rerank_w{w}",
                         **metrics(np.take_along_axis(top, order, axis=1), relevant)})
        print(f"{name}: реранкер готов", flush=True)

    table = pd.DataFrame(rows).round(3)
    table.to_csv(args.out, index=False)
    wide = table.pivot(index="метод", columns="набор", values="MRR").sort_values("real_val", ascending=False)
    print("\nMRR, сортировка по val")
    print(wide.head(20).to_string())


if __name__ == "__main__":
    main()
