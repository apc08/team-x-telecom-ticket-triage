# Разметка

Метки intent, sub-intent, sentiment и urgency для первых реплик клиентов из 10 000 диалогов корпуса (первая реплика клиента длиной от 10 слов).

- `labeled_intent_sentiment_urgency.csv` - v1, `openai/gpt-4o-mini`, 12 intent / 33 sub-intent, ноутбук `Intent_sentiment_urgency_labellng.ipynb`.
- `updated_labeled_intent_sentiment_urgency.csv` - v2, `openai/gpt-4o-mini`, 13 intent / 41 sub-intent, ноутбук `Updated_Intent_sentiment_urgency_labellng.ipynb`.
- `v3/labels.csv` - v3, основная версия. Те же 9 643 текста, что в v2, модель `Qwen/Qwen4-35B-A3B-FP8`, 13 intent / 37 sub-intent. Сырые ответы модели в `v3/raw.jsonl`, сравнение с v2 в `v3/compare_v2_v3.txt`.
- `v3/labels_nan_removed.csv` - те же метки v3 без 7 строк, где хотя бы одно поле не по таксономии. Этот файл для обучения.
- `splits.csv` - общее разбиение train/val/test (70/15/15) для всех моделей. `splits_nan_removed.csv` - то же разбиение без 7 строк с пустыми метками, пара к `labels_nan_removed.csv`. Оба файла пишет `make_splits.py`, разбиение считается по всем 9 643 строкам. Пересчитывать его на урезанном файле нельзя: части поменяются.

## Что изменилось в v3

- У каждого intent и sub-intent есть описание в одну строку (`taxonomy_v3.json`), промпт собирается из него (`prompt_v3.txt`).
- Слиты редкие sub-intent: `no_service_or_outage` и `signal_and_coverage_issues` в `coverage_and_outage`, `sim_issues` и `sim_management` в `sim_card_service`, `refund` и `incorrect_charges` в `incorrect_charges_and_refunds`, `order_and_delivery` и `returns_and_replacements` в `order_delivery_and_returns`, `store_hours_policy` в `other_support`.
- Добавлен `general_inquiry/no_clear_request` для реплик без темы ("My account number is 1234567890").
- Sentiment: спокойное описание проблемы - neutral, negative только при выраженной эмоции. Вежливые фразы вроде "thanks for picking up my call" не делают сообщение positive, поэтому positive на первых репликах почти нет (8).
- Urgency зависит от последствий проблемы, тон клиента сам по себе ее не поднимает.
- Ответ не по таксономии не подменяется последним sub-intent из списка: поле остается пустым, случай пишется в лог. Таких ответов 7 из 9 643.

## Разбиение

Почти-дубликаты (одинаковый текст после удаления приветствия с именем) всегда попадают в одну часть, иначе метрики на test завышаются. Стратификация по intent v3, seed 42. Train 6 810, val 1 452, test 1 381.

## Как воспроизвести v3

Нужен OpenAI-совместимый endpoint, настройки в `.env` (образец `.env.example`).

```
python labels/label_v3.py --input labels/updated_labeled_intent_sentiment_urgency.csv --out labels/v3
python labels/compare_v2_v3.py --v2 labels/updated_labeled_intent_sentiment_urgency.csv --v3 labels/v3/labels.csv
python labels/make_splits.py --labels labels/v3/labels.csv --out labels/splits.csv
```

При перезапуске `label_v3.py` пропускает диалоги, на которые уже есть ответ в `raw.jsonl`.
