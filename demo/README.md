# Демо

Сообщение клиента -> intent и sub-intent, sentiment и urgency -> сущности -> очередь и приоритет -> статьи базы знаний -> черновик ответа.

- `pipeline.py` - `Triage()(text)` собирает классификатор, NER, маршрутизатор, поиск и генерацию и возвращает поля контракта (`intent`, `sub_intent`, `sentiment`, `urgency`, `entities`, `queue`, `priority`, `escalate`, `articles`, `draft`, `grounded`, `refused`, `refusal_reason`) и время этапов.
- `app.py`, `style.css` - интерфейс на Gradio. Последние три примера в интерфейсе взяты из test.

## Запуск

Из корня репозитория, с `.env` для LLM (образец `.env.example`):

```
cd classifier && gdown "1_RoUFTn-UN6Gmp7p7KN9ecZZntNn8q7T" -O saved_model.tar.gz && tar -xzf saved_model.tar.gz && cd ..
cd ner/ner_v2/ner_v2_artifacts_shared_split && gdown "1DihhjZi2m9bV47t-8DpcZk-76Sw5EuIU" -O best.zip && python -c "import zipfile; zipfile.ZipFile('best.zip').extractall()" && cd ../../..
cd demo && python app.py
```

Интерфейс откроется на http://127.0.0.1:7860. Без весов NER в `ner/ner_v2/ner_v2_artifacts_shared_split/best/` сущности берутся словарями и regex из разметки NER. На CPU: классификатор 0.3 с, поиск статей 16-20 с (реранкер), черновик с проверкой 2-4 с.

Консольный запуск печатает тот же результат в JSON:

```
python demo/pipeline.py --text "Hi, my phone was stolen an hour ago and I need to block my SIM card right now"
```

Скриншоты в `screenshots/`. Тема светлая, темная открывается по ссылке с `?__theme=dark`.
