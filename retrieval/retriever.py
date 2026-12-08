"""Поиск статей базы знаний по сообщению клиента: Qwen3-Embedding, затем реранкер в смеси со скором эмбеддера."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer

HERE = Path(__file__).parent
EMBEDDER = "Qwen/Qwen3-Embedding-0.6B"
QUERY_PREFIX = ("Instruct: Given a customer message to a mobile operator support line, "
                "retrieve the knowledge base article that helps the agent\nQuery: ")
RERANKER = "BAAI/bge-reranker-v2-m3"
TOP = 20
# доля реранкера подобрана по val; один реранкер без скора эмбеддера на реальных сообщениях хуже
RERANK_WEIGHT = 0.3


def clean_query(text):
    """Убирает приветствие с именем оператора: имя не несет темы и мешает поиску."""
    return re.sub(r"^(hi|hello|hey)[^,.!]*[,.!]\s*", "", text, flags=re.I)


def article_text(a):
    return f"{a['title']}. {a['applies_when']} " + " ".join(a["steps"])


def zscore(x):
    return (x - x.mean(axis=-1, keepdims=True)) / (x.std(axis=-1, keepdims=True) + 1e-9)


class Retriever:
    def __init__(self, articles_path=HERE / "kb" / "articles.jsonl", device=None):
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        kwargs = {"model_kwargs": {"torch_dtype": torch.float16}} if device == "cuda" else {}
        with open(articles_path, encoding="utf-8") as f:
            self.articles = [json.loads(line) for line in f]
        self.texts = [article_text(a) for a in self.articles]
        self.embedder = SentenceTransformer(EMBEDDER, device=device, **kwargs)
        self.reranker = CrossEncoder(RERANKER, device=device, **kwargs)
        self.doc_emb = self.article_embeddings(Path(articles_path).with_name("embeddings.npz"))

    def article_embeddings(self, path):
        """Эмбеддинги статей из файла рядом с базой; пересчет, если статьи изменились."""
        ids = [a["id"] + a["title"] for a in self.articles]
        if path.exists():
            saved = np.load(path)
            if saved["ids"].tolist() == ids:
                return saved["emb"]
        emb = self.embedder.encode(self.texts, normalize_embeddings=True)
        np.savez(path, ids=np.array(ids), emb=emb)
        return emb

    def rank(self, messages):
        """Для каждого сообщения топ-20 статей по убыванию: индексы, итоговый скор, вероятность реранкера, косинус."""
        queries = [clean_query(m) for m in messages]
        q_emb = self.embedder.encode([QUERY_PREFIX + q for q in queries], normalize_embeddings=True, batch_size=64)
        dense = q_emb @ self.doc_emb.T
        top = np.argsort(-dense, axis=1, kind="stable")[:, :TOP]
        pairs = [(q, self.texts[i]) for q, row in zip(queries, top) for i in row]
        rerank = self.reranker.predict(pairs, batch_size=64).reshape(top.shape)
        cosine = np.take_along_axis(dense, top, axis=1)
        score = RERANK_WEIGHT * zscore(rerank) + (1 - RERANK_WEIGHT) * zscore(cosine)
        order = np.argsort(-score, axis=1, kind="stable")
        return tuple(np.take_along_axis(x, order, axis=1) for x in (top, score, rerank, cosine))

    def search(self, message, k=3):
        """k лучших статей для одного сообщения.

        score нормирован внутри топ-20 и годится только для порядка; для порога отказа брать rerank_prob.
        """
        idx, score, rerank, cosine = (x[0, :k] for x in self.rank([message]))
        return [{**self.articles[i], "score": float(s), "rerank_prob": float(r), "cosine": float(c)}
                for i, s, r, c in zip(idx, score, rerank, cosine)]


if __name__ == "__main__":
    for a in Retriever().search(" ".join(sys.argv[1:]) or "My mobile data stopped working after I came back from abroad"):
        print(f"{a['score']:.2f} {a['rerank_prob']:.2f} {a['id']} [{a['sub_intent']}] {a['title']}")
