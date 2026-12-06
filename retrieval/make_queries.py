"""Синтетические запросы клиентов к статьям базы знаний для оценки retrieval."""
import argparse
import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import openai
from dotenv import load_dotenv

HERE = Path(__file__).parent
RETRIES = 5

load_dotenv(HERE.parent / ".env")
MODEL = os.environ["LLM_MODEL"]
client = openai.OpenAI(base_url=os.environ["LLM_BASE_URL"], api_key=os.environ["LLM_API_KEY"],
                       max_retries=0, timeout=300)
extra = {"reasoning_effort": os.environ["LLM_REASONING_EFFORT"]} if os.environ.get("LLM_REASONING_EFFORT") else {}


def ask(prompt):
    """Один запрос к модели с повторами при сетевых ошибках, 429 и 5xx."""
    for attempt in range(RETRIES):
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                temperature=0,
                max_tokens=2048,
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
    """Список запросов из ответа модели или пустой список."""
    try:
        queries = json.loads(raw)["queries"]
    except (TypeError, KeyError, json.JSONDecodeError):
        return []
    return [q.strip() for q in queries if isinstance(q, str) and q.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--articles", required=True, help="articles.jsonl")
    parser.add_argument("--out", required=True, help="папка для raw_queries.jsonl и queries.jsonl")
    parser.add_argument("--prompt", default="prompt_queries.txt", help="шаблон промпта рядом со скриптом")
    parser.add_argument("--n", type=int, default=3, help="запросов на статью")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    prompt_template = (HERE / args.prompt).read_text(encoding="utf-8")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    raw_path = out / "raw_queries.jsonl"
    logging.basicConfig(filename=out / "queries.log", encoding="utf-8", level=logging.WARNING,
                        format="%(asctime)s %(message)s")
    with open(args.articles, encoding="utf-8") as f:
        articles = [json.loads(line) for line in f]

    done = set()
    if raw_path.exists():
        with raw_path.open(encoding="utf-8") as f:
            # пустой ответ модель иногда возвращает со stop, такие статьи перезапрашиваем
            done = {rec["id"] for rec in map(json.loads, f) if rec["response"]}
    todo = [a for a in articles if a["id"] not in done]
    print(f"Статей без запросов: {len(todo)}")

    with raw_path.open("a", encoding="utf-8") as f, ThreadPoolExecutor(args.workers) as pool:
        futures = {}
        for a in todo:
            prompt = (prompt_template.replace("{title}", a["title"]).replace("{applies_when}", a["applies_when"])
                      .replace("{steps}", " ".join(a["steps"])).replace("{n_queries}", str(args.n)))
            futures[pool.submit(ask, prompt)] = a["id"]
        for fut in as_completed(futures):
            f.write(json.dumps({"id": futures[fut], "model": MODEL, **fut.result()}, ensure_ascii=False) + "\n")
            f.flush()

    with raw_path.open(encoding="utf-8") as f:
        raw = {rec["id"]: rec for rec in map(json.loads, f)}
    n = 0
    with (out / "queries.jsonl").open("w", encoding="utf-8") as f:
        for a in articles:
            queries = parse(raw[a["id"]]["response"])
            if len(queries) != args.n:
                logging.warning("%s: got %d queries", a["id"], len(queries))
            for q in queries:
                f.write(json.dumps({"article_id": a["id"], "sub_intent": a["sub_intent"], "query": q},
                                   ensure_ascii=False) + "\n")
                n += 1
    print(f"Запросов: {n} к {len(articles)} статьям")


if __name__ == "__main__":
    main()
