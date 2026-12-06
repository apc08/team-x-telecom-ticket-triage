# Разметка

Метки intent, sub-intent, sentiment и urgency для первых реплик клиентов (от 10 слов) из 10 000 диалогов корпуса.

- `v3_finetuned/labels_fixed.csv`, `splits_fixed.csv` - финальная версия, ее используют все модели: 9 636 реплик, 13 intent / 37 sub-intent, sentiment `negative` / `non_negative`, разбиение train/val/test 70/15/15. Получена из `v3/labels.csv` ноутбуком `v3_finetuned/lablels_v3_&_split_finetuned.ipynb`.
- `v3/labels.csv` - базовая v3, модель `Qwen/Qwen4-35B-A3B-FP8`. Сырые ответы в `v3/raw.jsonl`, сравнение с v2 в `v3/compare_v2_v3.txt`.
- v1 и v2 (`openai/gpt-4o-mini`) - ноутбуки `Intent_sentiment_urgency_labellng.ipynb` и `Updated_Intent_sentiment_urgency_labellng.ipynb`, CSV есть в истории git (коммит `fdb08dc`).

## v3 относительно v2

- Описания intent и sub-intent в `taxonomy_v3.json`, промпт `prompt_v3.txt` собирается из них.
- Слиты редкие sub-intent: `no_service_or_outage` и `signal_and_coverage_issues` в `coverage_and_outage`, `sim_issues` и `sim_management` в `sim_card_service`, `refund` и `incorrect_charges` в `incorrect_charges_and_refunds`, `order_and_delivery` и `returns_and_replacements` в `order_delivery_and_returns`, `store_hours_policy` в `other_support`. Было 41 sub-intent, стало 37.
- Добавлен `general_inquiry/no_clear_request` для реплик без темы ("My account number is 1234567890").
- Sentiment: negative только при выраженной эмоции, спокойное описание проблемы и вежливые фразы - neutral. Positive на первых репликах 8 из 9 643, поэтому в финальной версии neutral и positive объединены в `non_negative`.
- Urgency по последствиям проблемы, тон клиента ее не поднимает.
- Ответ не по таксономии не подменяется последним sub-intent из списка, поле остается пустым: 7 из 9 643.
- Совпадение с v2: intent 0.771, sub-intent 0.643, sentiment 0.701, urgency 0.860 (`v3/compare_v2_v3.txt`).

Финальная версия: 7 строк с пустыми метками убраны, в `mobile_payments` запросы с issue, error или trouble перенесены из `wallet_and_payment_management` в `transaction_issues`, разбиение стратифицировано по intent + sub_intent. Почти-дубликаты (одинаковый текст после приветствия с именем) всегда в одной части, иначе метрики на test завышаются.

## Как воспроизвести v3

Нужен OpenAI-совместимый endpoint в `.env` (образец `.env.example`). Входной файл v2: `git show fdb08dc:labels/updated_labeled_intent_sentiment_urgency.csv > labels/updated_labeled_intent_sentiment_urgency.csv`.

```
python labels/label_v3.py --input labels/updated_labeled_intent_sentiment_urgency.csv --out labels/v3
python labels/compare_v2_v3.py --v2 labels/updated_labeled_intent_sentiment_urgency.csv --v3 labels/v3/labels.csv
python labels/make_splits.py --labels labels/v3/labels.csv --out labels/splits.csv
```

Финальный шаг выполняет ноутбук в `v3_finetuned/`.
