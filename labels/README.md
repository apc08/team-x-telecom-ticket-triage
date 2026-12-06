# Разметка

Метки intent, sub-intent, sentiment и urgency для первых реплик клиентов из 10 000 диалогов корпуса (первая реплика клиента длиной от 10 слов).

- `labeled_intent_sentiment_urgency.csv` - v1, `openai/gpt-4o-mini`, 12 intent / 33 sub-intent, ноутбук `Intent_sentiment_urgency_labellng.ipynb`.
- `updated_labeled_intent_sentiment_urgency.csv` - v2, `openai/gpt-4o-mini`, 13 intent / 41 sub-intent, ноутбук `Updated_Intent_sentiment_urgency_labellng.ipynb`.
- `v3/labels.csv` - v3, базовая версия. Те же 9 643 текста, что в v2, модель `Qwen/Qwen4-35B-A3B-FP8`, 13 intent / 37 sub-intent. Сырые ответы модели в `v3/raw.jsonl`, сравнение с v2 в `v3/compare_v2_v3.txt`.
- `splits.csv` - разбиение train/val/test (70/15/15) для `v3/labels.csv`.
- `v3_finetuned/labels_fixed.csv` и `splits_fixed.csv` - финальная версия, ее используют все модели. Получена из `v3/labels.csv` ноутбуком `v3_finetuned/lablels_v3_&_split_finetuned.ipynb`: убраны 7 строк с пустыми метками, в `mobile_payments` запросы с issue, error или trouble переведены из `wallet_and_payment_management` в `transaction_issues`, sentiment сведен к двум классам (`negative`, `non_negative`), разбиение пересчитано со стратификацией по intent + sub_intent. Скрипты ниже воспроизводят `v3/labels.csv` и `splits.csv`, финальный шаг выполняет ноутбук.

## Что изменилось в v3

- У каждого intent и sub-intent есть описание в одну строку (`taxonomy_v3.json`), промпт собирается из него (`prompt_v3.txt`).
- Слиты редкие sub-intent: `no_service_or_outage` и `signal_and_coverage_issues` в `coverage_and_outage`, `sim_issues` и `sim_management` в `sim_card_service`, `refund` и `incorrect_charges` в `incorrect_charges_and_refunds`, `order_and_delivery` и `returns_and_replacements` в `order_delivery_and_returns`, `store_hours_policy` в `other_support`.
- Добавлен `general_inquiry/no_clear_request` для реплик без темы ("My account number is 1234567890").
- Sentiment: спокойное описание проблемы - neutral, negative только при выраженной эмоции. Вежливые фразы вроде "thanks for picking up my call" не делают сообщение positive, поэтому positive на первых репликах почти нет (8).
- Urgency зависит от последствий проблемы, тон клиента сам по себе ее не поднимает.
- Ответ не по таксономии не подменяется последним sub-intent из списка: поле остается пустым, случай пишется в лог. Таких ответов 7 из 9 643.

## Разбиение

Почти-дубликаты (одинаковый текст после удаления приветствия с именем) всегда попадают в одну часть, иначе метрики на test завышаются. `splits.csv`: стратификация по intent, seed 42, train 6 810, val 1 452, test 1 381. `splits_fixed.csv`: стратификация по intent + sub_intent, train 6 780, val 1 448, test 1 408.

## Как воспроизвести v3

Нужен OpenAI-совместимый endpoint, настройки в `.env` (образец `.env.example`).

```
python labels/label_v3.py --input labels/updated_labeled_intent_sentiment_urgency.csv --out labels/v3
python labels/compare_v2_v3.py --v2 labels/updated_labeled_intent_sentiment_urgency.csv --v3 labels/v3/labels.csv
python labels/make_splits.py --labels labels/v3/labels.csv --out labels/splits.csv
```

При перезапуске `label_v3.py` пропускает диалоги, на которые уже есть ответ в `raw.jsonl`.
