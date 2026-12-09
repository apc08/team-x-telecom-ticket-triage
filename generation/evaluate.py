"""Оценка черновиков: порог отказа по val, groundedness и отказы на test."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import generation.generate as gen  # noqa: E402
from retrieval.retriever import Retriever  # noqa: E402

HERE = Path(__file__).parent
SEED = 42
# доля реальных сообщений val, которую допускаем отклонить по низкой оценке поиска
VAL_REFUSAL = 0.05


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=150, help="реальных сообщений test для черновиков")
    parser.add_argument("--out", default=str(HERE / "results"))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    labels = pd.read_csv(ROOT / "labels/v3_finetuned/labels_fixed.csv", keep_default_na=False).merge(
        pd.read_csv(ROOT / "labels/v3_finetuned/splits_fixed.csv"), on="conversation_id")
    preds = pd.read_csv(ROOT / "classifier/test_predictions.csv")[["conversation_id", "pred_sub_intent"]]
    retriever, generator = Retriever(), gen.Generator()

    # порог по val: отклоняем не больше VAL_REFUSAL реальных сообщений с понятной темой
    val = labels[(labels["split"] == "val") & (labels["sub_intent"] != "no_clear_request")]
    _, _, rerank, _ = retriever.rank(val["text"].tolist())
    gen.MIN_RERANK_PROB = float(np.quantile(rerank[:, 0], VAL_REFUSAL))
    print(f"Порог rerank_prob: {gen.MIN_RERANK_PROB:.3f}", flush=True)

    test = labels[labels["split"] == "test"].merge(preds, on="conversation_id")
    in_domain = test[test["sub_intent"] != "no_clear_request"].sample(args.n, random_state=SEED)
    no_clear = test[test["sub_intent"] == "no_clear_request"]
    offtopic = [line.strip() for line in (HERE / "offtopic.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
    # сообщения не по теме не проходят классификатор: проверяем только отказ по оценке поиска
    cases = ([("in_domain", r.text, r.pred_sub_intent, r.sub_intent) for r in in_domain.itertuples()]
             + [("no_clear_request", r.text, r.pred_sub_intent, r.sub_intent) for r in no_clear.itertuples()]
             + [("offtopic", t, None, None) for t in offtopic])

    rows = []
    for i, (group, text, pred_sub, gold_sub) in enumerate(cases):
        articles = retriever.search(text, k=3)
        result = generator.draft(text, articles, pred_sub)
        steps = gen.article_steps(articles)
        rows.append({"group": group, "text": text, "pred_sub_intent": pred_sub, "gold_sub_intent": gold_sub,
                     "articles": [a["id"] for a in articles], "article_sub_intents": [a["sub_intent"] for a in articles],
                     "top_rerank_prob": articles[0]["rerank_prob"], "steps": steps, **result})
        if (i + 1) % 25 == 0:
            print(f"{i + 1} из {len(cases)}", flush=True)
    with (out / "drafts.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    df = pd.DataFrame(rows)
    answered = df[(df["group"] == "in_domain") & ~df["refused"]]
    step_sents = [s for ss in answered["sentences"] for s in ss if s["kind"] == "step"]
    # доля подтвержденных шагов, взятых из статьи правильного sub-intent
    art_sub = {a: s for r in rows for a, s in zip(r["articles"], r["article_sub_intents"])}
    topic = [art_sub[s["source"].split(".")[0]] == r["gold_sub_intent"] for _, r in answered.iterrows()
             for s in r["sentences"] if s["kind"] == "step" and s["supported"]]
    metrics = {
        "rerank_threshold": round(gen.MIN_RERANK_PROB, 3),
        "in_domain": len(df[df["group"] == "in_domain"]),
        "in_domain_refused": round(df[df["group"] == "in_domain"]["refused"].mean(), 3),
        "answered_fully_grounded": round(answered["grounded"].mean(), 3),
        "step_sentences": len(step_sents),
        "step_sentences_supported": round(np.mean([s["supported"] for s in step_sents]), 3),
        "steps_per_draft": round(len(step_sents) / max(len(answered), 1), 2),
        "supported_steps_from_gold_sub_intent": round(float(np.mean(topic)), 3),
        "no_clear_request": len(no_clear),
        "no_clear_request_refused": round(df[df["group"] == "no_clear_request"]["refused"].mean(), 3),
        "offtopic": len(offtopic),
        "offtopic_refused": round(df[df["group"] == "offtopic"]["refused"].mean(), 3),
        # отказ как бинарный классификатор: положительный класс - no_clear_request и сообщения не по теме
        "refusal_precision": round(float(df.loc[df["refused"], "group"].ne("in_domain").mean()), 3),
        "refusal_recall": round(float(df.loc[df["group"] != "in_domain", "refused"].mean()), 3),
        "refusal_reasons": {f"{g}/{r}": int(n) for (g, r), n in
                            df[df["refused"]].groupby(["group", "refusal_reason"]).size().items()},
    }

    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
