# Classifier (`classifier/`)

Многоголовая модель `DeBERTa-v3-large` (`intent`, `sub_intent`, `sentiment`, `urgency`) с маскированием `sub_intent` по таксономии `intent`. Поддерживает как офлайн-прогон на тестовом сплите, так и прямой вызов `predict_texts` на произвольных текстах в пайплайне.

## Файлы и артефакты в папке

- **Ноутбук (`*.ipynb`)** — обучение и валидация модели.
- **`infer.py`** — инференс модели (`predict_texts` для произвольных текстов и `run_test_split` для тестового сплита).
- **`saved_model/`** — появляется после распаковки архива (`artifacts.json`, `model_state.pt`, `tokenizer/`).
- **`test_predictions.csv`** — формируется после офлайн-прогона на тестовом сплите.

## Подготовка данных и модели

Поместить в `classifier/` файлы `splits_fixed.csv` (`conversation_id`, `split`) и `labels_fixed.csv` (`conversation_id`, `text`, целевые колонки) — они нужны для офлайн-прогона тестового сплита. Затем скачать и распаковать архив модели:

```bash
cd classifier
gdown "1_RoUFTn-UN6Gmp7p7KN9ecZZntNn8q7T" -O saved_model.tar.gz
tar -xzvf saved_model.tar.gz
cd ..
```

В результате появится classifier/saved_model/ (artifacts.json, model_state.pt, tokenizer/).
## Запуск инференса
1. Офлайн-прогон на тестовом сплите (из корня репозитория)
```Bash
python classifier/infer.py
```

При первом вызове загружает артефакты, токенизатор и веса модели (cuda при наличии, иначе cpu).
Отбирает split == "test" из splits_fixed.csv и объединяет с labels_fixed.csv по conversation_id.
Прогоняет батчи, маскирует sub_intent по таксономии предсказанного intent и сохраняет результат в classifier/test_predictions.csv.

2. Прямой вызов из кода на произвольных текстах
Для работы в пайплайне или на лету splits_fixed.csv и labels_fixed.csv не требуются — модель загружается при первом вызове predict_texts:

```Python
from classifier.infer import predict_texts

preds = predict_texts([
    "Не работает мобильный интернет в роуминге",
    "Потерял сим-карту, нужно срочно заблокировать",
])
```