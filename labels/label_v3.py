"""Разметка v3 (intent, sub_intent, sentiment, urgency) через OpenAI-совместимый API."""
import argparse
import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import openai
import pandas as pd
from dotenv import load_dotenv

HERE = Path(__file__).parent
SEED = 42
RETRIES = 5
FIELDS = ["intent", "sub_intent", "sentiment", "urgency"]

TAXONOMY = json.loads((HERE / "taxonomy_v3.json").read_text(encoding="utf-8"))
SUB_INTENTS = {name: list(item["sub_intents"]) for name, item in TAXONOMY["intents"].items()}

load_dotenv(HERE.parent / ".env")
MODEL = os.environ["LLM_MODEL"]
# повторы делаем сами, поэтому встроенные ретраи клиента выключены
client = openai.OpenAI(base_url=os.environ["LLM_BASE_URL"], api_key=os.environ["LLM_API_KEY"],
                       max_retries=0, timeout=120)
extra = {"reasoning_effort": os.environ["LLM_REASONING_EFFORT"]} if os.environ.get("LLM_REASONING_EFFORT") else {}


def build_prompt():
    """Собирает системный промпт из шаблона и таксономии."""
    lines = []
    for name, item in TAXONOMY["intents"].items():
        lines.append(f"- {name}: {item['description']}")
        lines += [f"    - {sub}: {desc}" for sub, desc in item["sub_intents"].items()]
    rules = {key: "\n".join(f"- {k}: {v}" for k, v in TAXONOMY[key].items()) for key in ["sentiment", "urgency"]}
    prompt = (HERE / "prompt_v3.txt").read_text(encoding="utf-8")
    return (prompt.replace("{taxonomy}", "\n".join(lines))
            .replace("{sentiment}", rules["sentiment"])
            .replace("{urgency}", rules["urgency"]))


SYSTEM_PROMPT = build_prompt()


def ask(text):
    """Один запрос к модели с повторами при сетевых ошибках, 429 и 5xx."""
    for attempt in range(RETRIES):
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                temperature=0,
                max_tokens=4096,
                response_format={"type": "json_object"},
                messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": text}],
                **extra,
            )
            choice = resp.choices[0]
            return {"response": choice.message.content, "finish_reason": choice.finish_reason}
        except (openai.APIConnectionError, openai.RateLimitError, openai.InternalServerError) as e:
            if attempt == RETRIES - 1:
                return {"response": None, "error": repr(e)}
            time.sleep(2 * 2 ** attempt)


def parse(raw):
    """Проверяет ответ по таксономии, поля не по таксономии оставляет пустыми."""
    labels = dict.fromkeys(FIELDS, "")
    if raw is None:
        return labels, ["no response"]
    try:
        answer = json.loads(raw)
    except json.JSONDecodeError:
        return labels, ["not json"]
    if not isinstance(answer, dict):
        return labels, ["not json object"]

    problems = []
    intent, sub_intent = answer.get("intent"), answer.get("sub_intent")
    if intent in SUB_INTENTS:
        labels["intent"] = intent
        if sub_intent in SUB_INTENTS[intent]:
            labels["sub_intent"] = sub_intent
        else:
            problems.append(f"sub_intent {sub_intent!r} not in {intent}")
    else:
        problems.append(f"intent {intent!r}")
    for field in ["sentiment", "urgency"]:
        if answer.get(field) in TAXONOMY[field]:
            labels[field] = answer[field]
        else:
            problems.append(f"{field} {answer.get(field)!r}")
    return labels, problems


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="CSV с колонками conversation_id, turn_idx, text")
    parser.add_argument("--out", required=True, help="папка для raw.jsonl, labels.csv и label.log")
    parser.add_argument("--sample", type=int, help="размер случайной выборки, без него размечаются все строки")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    data = pd.read_csv(args.input)[["conversation_id", "turn_idx", "text"]]
    if args.sample:
        data = data.sample(n=args.sample, random_state=SEED)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    raw_path = out / "raw.jsonl"
    # WARNING, а не INFO: иначе httpx пишет в лог каждый запрос вместе с адресом endpoint
    logging.basicConfig(filename=out / "label.log", encoding="utf-8", level=logging.WARNING,
                        format="%(asctime)s %(message)s")

    # при перезапуске пропускаем то, на что модель уже ответила
    done = set()
    if raw_path.exists():
        with raw_path.open(encoding="utf-8") as f:
            done = {rec["conversation_id"] for rec in map(json.loads, f) if rec["response"] is not None}
    todo = data[~data["conversation_id"].isin(done)]
    print(f"Строк {len(data)}, уже есть ответ у {len(data) - len(todo)}, запросов {len(todo)}")

    start = time.time()
    with raw_path.open("a", encoding="utf-8") as f, ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(ask, text): cid for cid, text in zip(todo["conversation_id"], todo["text"])}
        for i, fut in enumerate(as_completed(futures), 1):
            rec = {"conversation_id": futures[fut], "model": MODEL, **fut.result()}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if i % 50 == 0 or i == len(todo):
                print(f"{i}/{len(todo)}, {time.time() - start:.0f} с")

    # последняя запись по диалогу самая свежая: успешные повторно не запрашиваются
    with raw_path.open(encoding="utf-8") as f:
        raw = {rec["conversation_id"]: rec for rec in map(json.loads, f)}
    rows, n_invalid = [], 0
    for row in data.itertuples(index=False):
        rec = raw[row.conversation_id]
        labels, problems = parse(rec["response"])
        if problems:
            n_invalid += 1
            logging.warning("%s: %s | %s", row.conversation_id, "; ".join(problems),
                            rec.get("error") or rec["response"])
        rows.append({**row._asdict(), **labels})
    labels = pd.DataFrame(rows)
    labels.to_csv(out / "labels.csv", index=False)
    # для обучения: без строк, где хотя бы одно поле не по таксономии; разбиение остается общим splits.csv
    labels[(labels[FIELDS] != "").all(axis=1)].to_csv(out / "labels_nan_removed.csv", index=False)
    print(f"Ответов не по таксономии: {n_invalid} из {len(data)}, подробности в {out / 'label.log'}")


if __name__ == "__main__":
    main()
