# Classifier (`classifier/`)

Многоголовая модель `DeBERTa-v3-large` (`intent`, `sub_intent`, `sentiment`, `urgency`) с маскированием `sub_intent` по таксономии `intent`.

## Файлы в папке

* **Ноутбук (`*.ipynb`)** — обучение и валидация модели.
* **`infer.py`** — офлайн-инференс на тестовом сплите (`split == "test"`).
* **`test_predictions.csv`** — предсказания на тесте.

## Подготовка данных и модели

Поместить в `classifier/` файлы `splits_fixed.csv` (`conversation_id`, `split`) и `labels_fixed.csv` (`conversation_id`, `text`, целевые колонки), затем скачать и распаковать архив модели:

```bash
cd classifier
gdown "1_RoUFTn-UN6Gmp7p7KN9ecZZntNn8q7T" -O saved_model.tar.gz
tar -xzvf saved_model.tar.gz

```

В результате появится `saved_model/` (`artifacts.json`, `model_state.pt`, `tokenizer/`).

## Запуск инференса

```bash
python classifier/infer.py

```

1. Отбирает `split == "test"` из `splits_fixed.csv` и объединяет с `labels_fixed.csv` по `conversation_id`.
2. Загружает артефакты, токенизатор и веса модели (`cuda` при наличии, иначе `cpu`).
3. Прогоняет батчи, маскирует `sub_intent` по таксономии предсказанного `intent` и сохраняет результат в `test_predictions.csv`.