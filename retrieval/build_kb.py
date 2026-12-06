"""Генерация синтетической базы знаний: статьи на каждый sub-intent по репликам операторов из train."""
import argparse
import json
import logging
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import openai
import pandas as pd
from dotenv import load_dotenv

HERE = Path(__file__).parent
SEED = 42
RETRIES = 5
# крупным разнородным sub-intent нужно больше статей, иначе часть запросов останется без покрытия
N_ARTICLES = [(600, 6), (300, 4), (0, 3)]
BILLING_RULE = ("Questions about charges, refunds and paying the bill belong to the billing intent, "
                "so mention them only as an escalation, not as steps.")
N_DIALOGS = 8
MAX_REPLIES_CHARS = 6000

TAXONOMY = json.loads((HERE.parent / "labels" / "taxonomy_v3.json").read_text(encoding="utf-8"))
PROMPT = (HERE / "prompt_kb.txt").read_text(encoding="utf-8")

load_dotenv(HERE.parent / ".env")
MODEL = os.environ["LLM_MODEL"]
client = openai.OpenAI(base_url=os.environ["LLM_BASE_URL"], api_key=os.environ["LLM_API_KEY"],
                       max_retries=0, timeout=600)
extra = {"reasoning_effort": os.environ["LLM_REASONING_EFFORT"]} if os.environ.get("LLM_REASONING_EFFORT") else {}


def agent_replies(dialogs, ids):
    """Реплики операторов из нескольких диалогов, без первого приветствия и коротких фраз."""
    blocks = []
    for cid in ids:
        turns = dialogs.get_group(cid)
        turns = turns[(turns["speaker"] == "agent") & (turns["text"].str.split().str.len() >= 8)]
        blocks.append("\n".join("- " + t[:300] for t in turns["text"].iloc[1:8]))
    text = "\n\n".join(b for b in blocks if b)
    return text[:MAX_REPLIES_CHARS]


def build_prompt(intent, sub_intent, replies, n_articles):
    item = TAXONOMY["intents"][intent]
    siblings = "\n".join(f"- {s}: {d}" for s, d in item["sub_intents"].items() if s != sub_intent) or "- none"
    billing_rule = "" if intent == "billing" else BILLING_RULE
    values = {"{intent}": intent, "{intent_description}": item["description"], "{siblings}": siblings,
              "{billing_rule}": billing_rule,
              "{sub_intent}": sub_intent, "{sub_intent_description}": item["sub_intents"][sub_intent],
              "{agent_replies}": replies, "{n_articles}": str(n_articles)}
    prompt = PROMPT
    for key, value in values.items():
        prompt = prompt.replace(key, value)
    return prompt


def ask(prompt):
    """Один запрос к модели с повторами при сетевых ошибках, 429 и 5xx."""
    for attempt in range(RETRIES):
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                temperature=0,
                max_tokens=8192,
                response_format={"type": "json_object"},
                messages=[{"role": "user", "content": prompt}],
                **extra,
            )
            return {"response": resp.choices[0].message.content, "finish_reason": resp.choices[0].finish_reason}
        except (openai.APIConnectionError, openai.RateLimitError, openai.InternalServerError) as e:
            if attempt == RETRIES - 1:
                return {"response": None, "error": repr(e)}
            time.sleep(2 * 2 ** attempt)


def parse(raw):
    """Статьи из ответа модели; статьи с пустыми или лишними полями отбрасываются."""
    try:
        articles = json.loads(raw)["articles"]
    except (TypeError, KeyError, json.JSONDecodeError):
        return [], ["not json with articles"]
    # иногда модель заворачивает часть статей во вложенный список
    articles = [x for a in articles for x in (a if isinstance(a, list) else [a])]
    good, problems = [], []
    for a in articles:
        ok = (isinstance(a, dict)
              and all(isinstance(a.get(k), str) and a[k].strip() for k in ["title", "applies_when", "escalate_when"])
              and isinstance(a.get("steps"), list) and 3 <= len(a["steps"]) <= 8
              and isinstance(a.get("do_not"), list) and 1 <= len(a["do_not"]) <= 3
              and all(isinstance(s, str) and s.strip() for s in a["steps"] + a["do_not"]))
        if ok:
            good.append({k: a[k] for k in ["title", "applies_when", "steps", "do_not", "escalate_when"]})
        else:
            problems.append(f"bad article: {str(a)[:200]}")
    return good, problems


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", required=True, help="labels.csv разметки v3")
    parser.add_argument("--splits", required=True, help="splits.csv")
    parser.add_argument("--corpus", required=True, nargs="+", help="CSV корпуса с репликами")
    parser.add_argument("--out", required=True, help="папка для raw.jsonl, articles.jsonl и kb.log")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    raw_path = out / "raw.jsonl"
    logging.basicConfig(filename=out / "kb.log", encoding="utf-8", level=logging.WARNING,
                        format="%(asctime)s %(message)s")

    labels = pd.read_csv(args.labels, keep_default_na=False).merge(pd.read_csv(args.splits), on="conversation_id")
    # реплики операторов берем только из train, чтобы статьи не пересказывали диалоги val и test
    train = labels[(labels["split"] == "train") & (labels["sub_intent"] != "")]
    corpus = pd.concat(pd.read_csv(path, usecols=["conversation_id", "speaker", "date_time", "text"])
                       for path in args.corpus)
    corpus = corpus[corpus["conversation_id"].isin(set(train["conversation_id"]))].dropna(subset=["text"])
    dialogs = corpus.sort_values(["conversation_id", "date_time"]).groupby("conversation_id")

    done = set()
    if raw_path.exists():
        with raw_path.open(encoding="utf-8") as f:
            done = {rec["sub_intent"] for rec in map(json.loads, f) if rec["response"] is not None}

    rng = random.Random(SEED)
    tasks = {}
    for intent, item in TAXONOMY["intents"].items():
        for sub_intent in item["sub_intents"]:
            if sub_intent in done:
                continue
            ids = sorted(set(train.loc[train["sub_intent"] == sub_intent, "conversation_id"]) & set(dialogs.groups))
            ids = rng.sample(ids, min(N_DIALOGS, len(ids)))
            size = (labels["sub_intent"] == sub_intent).sum()
            n_articles = next(n for threshold, n in N_ARTICLES if size > threshold)
            tasks[(intent, sub_intent)] = build_prompt(intent, sub_intent, agent_replies(dialogs, ids), n_articles)
    print(f"Sub-intent без ответа: {len(tasks)}")

    with raw_path.open("a", encoding="utf-8") as f, ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(ask, prompt): key for key, prompt in tasks.items()}
        for fut in as_completed(futures):
            intent, sub_intent = futures[fut]
            rec = {"intent": intent, "sub_intent": sub_intent, "model": MODEL, **fut.result()}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{sub_intent}: {rec['finish_reason'] if rec['response'] else rec['error']}")

    with raw_path.open(encoding="utf-8") as f:
        raw = {rec["sub_intent"]: rec for rec in map(json.loads, f)}
    articles, seen = [], set()
    for intent, item in TAXONOMY["intents"].items():
        for sub_intent in item["sub_intents"]:
            good, problems = parse(raw[sub_intent]["response"])
            for p in problems:
                logging.warning("%s: %s", sub_intent, p)
            for a in good:
                if a["title"].lower() in seen:
                    logging.warning("%s: duplicate title %r", sub_intent, a["title"])
                    continue
                seen.add(a["title"].lower())
                articles.append({"id": f"KB-{len(articles) + 1:03d}", "intent": intent, "sub_intent": sub_intent, **a})
    with (out / "articles.jsonl").open("w", encoding="utf-8") as f:
        for a in articles:
            f.write(json.dumps(a, ensure_ascii=False) + "\n")
    counts = pd.Series([a["sub_intent"] for a in articles]).value_counts()
    print(f"Статей: {len(articles)}, sub-intent без статей: "
          f"{[s for i in TAXONOMY['intents'].values() for s in i['sub_intents'] if s not in counts]}")


if __name__ == "__main__":
    main()
