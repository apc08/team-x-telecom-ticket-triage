# Демо

Сообщение клиента -> intent и sub-intent, sentiment и urgency -> сущности -> очередь и приоритет -> статьи базы знаний -> черновик ответа.

- `pipeline.py` - `Triage()(text)` собирает классификатор, NER, маршрутизатор, поиск и генерацию и возвращает поля контракта (`intent`, `sub_intent`, `sentiment`, `urgency`, `entities`, `queue`, `priority`, `escalate`, `articles`, `draft`, `grounded`, `refused`, `refusal_reason`) и время этапов.
- `app.py`, `style.css` - интерфейс на Gradio.

## Запуск

Из корня репозитория, с `.env` для LLM (образец `.env.example`):

```
cd classifier && gdown "1_RoUFTn-UN6Gmp7p7KN9ecZZntNn8q7T" -O saved_model.tar.gz && tar -xzf saved_model.tar.gz && cd ..
cd demo && python app.py
```

Интерфейс откроется на http://127.0.0.1:7860. Без весов NER в `ner/ner_v2/ner_v2_artifacts/best/` сущности берутся словарями и regex из разметки NER. На CPU: классификатор 0.3 с, поиск статей 16-20 с (реранкер), черновик с проверкой 2-4 с.

Скриншоты в `screenshots/`. Тема светлая, темная открывается по ссылке с `?__theme=dark`.
