# База знаний и retrieval

Синтетическая база troubleshooting-статей по sub-intent и поиск статей по сообщению клиента.

## Файлы

- `kb/articles.jsonl` - 127 статей на 37 sub-intent. Поля: `id`, `intent`, `sub_intent`, `title`, `applies_when`, `steps`, `do_not`, `escalate_when`.
- `kb/queries.jsonl` - 378 синтетических сообщений для оценки, у каждого своя статья `article_id`.
- `kb/embeddings.npz` - эмбеддинги статей Qwen3-Embedding-0.6B; `retriever.py` пересчитывает их, если база изменилась (на CPU это около 10 минут).
- `build_kb.py`, `prompt_kb.txt` - генерация статей LLM по репликам операторов из диалогов train.
- `make_queries.py`, `prompt_queries.txt` - генерация синтетических сообщений.
- `retriever.py` - поиск.
- `compare.py` - сравнение схем, результаты в `results/`.
- `ner_boost.py` - поиск с учетом сущностей NER, результаты в `results/ner_boost.csv`.

## Поиск

Qwen3-Embedding-0.6B отбирает 20 кандидатов, bge-reranker-v2-m3 их переранжирует, возвращаются первые `k` (по умолчанию 3). Итоговый скор: 0.3 нормированного скора реранкера и 0.7 нормированного косинуса.

```python
from retriever import Retriever
Retriever().search("I was charged twice for my monthly bill this month", k=3)
# [{"id": "KB-029", "title": "...", "steps": [...], "score": 3.33, "rerank_prob": 0.77, "cosine": ..., ...}, ...]
```

`score` нужен только для порядка. Для порога отказа в генерации использовать `rerank_prob`.

## Метрики

Реальные сообщения из `labels/v3_finetuned/` (релевантна любая статья того же sub-intent) и синтетика. Параметры выбраны по val.

| Схема | MRR val | MRR test | R@1 test | R@3 test | R@5 test | MRR синтетика |
|---|---|---|---|---|---|---|
| Qwen3-Embedding-0.6B | 0.699 | 0.707 | 0.597 | 0.783 | 0.849 | 0.799 |
| Qwen3-Embedding-0.6B + реранкер | **0.717** | **0.715** | **0.599** | **0.799** | **0.861** | 0.839 |
| Qwen3-Embedding-0.6B + BM25 | 0.706 | 0.713 | 0.604 | 0.787 | 0.849 | 0.805 |
| gte-base + реранкер | 0.695 | 0.681 | 0.552 | 0.785 | 0.848 | 0.836 |
| e5-base + реранкер | 0.691 | 0.678 | 0.545 | 0.789 | 0.852 | 0.833 |
| bge-base + реранкер | 0.690 | 0.681 | 0.548 | 0.788 | 0.851 | 0.840 |

## Эксперименты

- Эмбеддеры: Qwen3-Embedding-0.6B лучше bge, e5 и gte на реальных сообщениях на 0.02-0.03 MRR. На синтетике base-модели не хуже: она написана по тексту статей, поэтому выбор сделан по реальным сообщениям.
- Реранкер: в смеси со скором эмбеддера улучшает все эмбеддеры. Доля реранкера 0.3 для Qwen3 и 0.7 для base-моделей. Один реранкер без скора эмбеддера хуже: у Qwen3 MRR val 0.697 против 0.717.
- BM25: взвешенный RRF и линейная смесь с малым весом BM25 дают не больше 0.01 MRR. С равным весом поиск хуже: MRR val 0.67 (RRF) и 0.65 (линейная смесь) против 0.70 у одного эмбеддера.
- Число кандидатов для реранкера: при 10 / 20 / 40 эмбеддер находит статью нужного sub-intent в 91 / 97 / 99% случаев, MRR val после реранкера 0.706 / 0.717 / 0.716.
- Порог отсечения: верную первую статью от неверной сигналы отделяют слабо (AUC 0.67-0.71), неверная обычно из соседнего sub-intent. Порога нет. Для отказа годится `rerank_prob`: у `no_clear_request` медиана 0.02, у верных первых статей 0.23-0.25.
- Подсказка sub-intent от классификатора поднимает MRR примерно до 0.79, но переносит в поиск ошибки классификатора, в схему не вошла.
- Сущности NER (модель из `ner/ner_v2/ner_v2_artifacts_shared_split`, сущности есть у 80% сообщений), три способа, вес по val:
  - сущности дописаны в запрос: MRR test 0.714 против 0.715 без NER;
  - совпадение текста сущностей с текстом статьи-кандидата: не больше 0.716, с ростом веса хуже;
  - типы сущностей -> sub-intent (наивный Байес по train, скор добавлен к итоговому): MRR test 0.727, R@1 0.623, R@3 0.798, R@5 0.862 при весе 0.7. Это слабая подсказка темы, как у классификатора, и с теми же переносимыми ошибками; в схему не вошла.
- База знаний: первая версия без описаний соседних sub-intent в промпте давала статьи, залезающие в чужие темы (вход в аккаунт в `account_management`, подача claim в `warranty_and_insurance_inquiry`). С описаниями соседей пересечения ушли, MRR test на той же схеме поиска вырос с 0.601 до 0.641.

## Запуск

Нужны `.env` с OpenAI-совместимым endpoint и корпус в `telecom-conversation-corpus/` (как в `data/eda.ipynb`).

```
python retrieval/build_kb.py --labels labels/v3_finetuned/labels_fixed.csv --splits labels/v3_finetuned/splits_fixed.csv --corpus telecom-conversation-corpus/telecom_200k.csv telecom-conversation-corpus/telecom_corpus_supplimental.csv --out retrieval/kb
python retrieval/make_queries.py --articles retrieval/kb/articles.jsonl --out retrieval/kb
python retrieval/compare.py --embedder Qwen/Qwen3-Embedding-0.6B --out retrieval/results/compare_Qwen3-Embedding-0.6B.csv
python retrieval/ner_boost.py
```
