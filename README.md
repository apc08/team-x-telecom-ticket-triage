<p align="center"><img src="demo/assets/team_x.png" alt="Team X" width="140"></p>

# Intelligent Telecom Support Ticket Triage

Командный проект хакатона, направление NLP Engineer. Мы делаем помощника для оператора поддержки мобильной связи. По сообщению клиента система определяет тему и подтему обращения, настроение и срочность, извлекает детали (услуга, устройство, период проблемы), выбирает очередь, находит подходящие инструкции в базе знаний и предлагает черновик ответа только по найденным статьям.

![Демо](demo/screenshots/stolen_phone_light.png)

## Что требуется по заданию

1. Классификация intent и sub-intent: baseline и transformer-модель, метрика macro-F1.
2. NER (услуга, устройство, период проблемы и т.п.), метрика entity-level F1. Классификация sentiment и urgency, метрика macro-F1.
3. Синтетическая база знаний и поиск по ней troubleshooting-инструкций, метрика Recall@k.
4. Черновик ответа по найденным статьям с проверкой groundedness и отказом от неподтвержденных инструкций.
5. Демо: сообщение -> класс -> маршрут и срочность -> инструкция -> черновик.

## Как работает

1. Классификатор (DeBERTa-v3-large, четыре головы) определяет intent (13 классов), sub-intent (37), sentiment (negative, non_negative) и urgency (high, medium, low). Sub-intent выбирается только среди подтем предсказанного intent.
2. NER (DeBERTa-v3-base и правила для сумм и количеств) извлекает 12 типов сущностей: услуга, тариф, устройство, деталь устройства, технология, оператор, место, время, текст ошибки, способ оплаты, сумма, количество.
3. Маршрутизатор по правилам из `router/routing_config.json` выбирает одну из 8 тематических очередей по sub-intent и приоритет P1-P3 по urgency, для части тем приоритет не ниже заданного. Негативное и срочное обращение эскалируется в `senior_support`.
4. Поиск: Qwen3-Embedding-0.6B отбирает 20 статей из базы знаний (127 статей на 37 sub-intent), bge-reranker-v2-m3 их переранжирует, в генерацию идут 3 первые.
5. Генерация: LLM пишет черновик, где каждое предложение-инструкция ссылается на один шаг статьи. LLM-судья проверяет каждое предложение по тексту его шага, неподтвержденные убираются. Если запроса нет, подходящей статьи нет или не осталось ни одного подтвержденного шага, вместо черновика клиенту уходит уточняющий вопрос.

## Метрики

Все числа на test (1 408 сообщений, у NER 1 341 сообщение с разметкой сущностей), если не указано иное. Подробности и эксперименты в README модулей.

| Задача | Метрика | Baseline | Итоговая модель |
|---|---|---|---|
| intent | macro-F1 | 0.844 | 0.910 |
| sub-intent | macro-F1 | 0.770 | 0.852 |
| sentiment | macro-F1 | 0.951 | 0.970 |
| urgency | macro-F1 | 0.838 | 0.896 |
| NER, 12 типов | micro-F1 / macro-F1 | 0.581 / 0.641 | 0.828 / 0.736 |
| Поиск статей | Recall@1 / @3 / @5 | 0.597 / 0.783 / 0.849 | 0.599 / 0.799 / 0.861 |
| Поиск статей | MRR | 0.707 | 0.715 |
| Черновик | подтвержденных шагов | | 93.9% |
| Черновик | отказ: точность / полнота | | 0.897 / 0.909 |
| Черновик | отказ на сообщениях с понятной темой | | 5.3% |

- Классификатор: baseline TF-IDF + логистическая регрессия, итоговая модель DeBERTa-v3-large, обученная на train + val. Та же модель, обученная только на train, дает на test 0.901 / 0.833 / 0.979 / 0.906.
- NER: baseline на правилах и словарях (ner_rules.baseline на том же test), итоговая система DeBERTa-v3-base + правила для MONEY и QUANTITY. Эталон - разметка LLM на том же разбиении train/val/test.
- Поиск: релевантна любая статья того же sub-intent, что у сообщения. Baseline - один эмбеддер, итог - эмбеддер и реранкер.
- Черновик: 150 сообщений test с понятной темой, 52 без запроса (`no_clear_request`) и 25 сообщений не по теме. Отказ нужен на последних двух группах.

## Структура

- `data/` - загрузка и подготовка корпуса, EDA. Сами данные в git не хранятся.
- `labels/` - разметка, таксономия и разбиение train/val/test.
- `classifier/` - классификатор intent, sub-intent, sentiment и urgency.
- `ner/` - извлечение сущностей.
- `router/` - очередь, приоритет и эскалация по предсказаниям классификатора.
- `retrieval/` - база знаний и поиск статей.
- `generation/` - черновик ответа, проверка groundedness и отказ.
- `demo/` - демо-приложение и консольный запуск.

## Запуск

Python 3.13, зависимости ставятся командой `pip install -r requirements.txt`. torch с поддержкой GPU ставится с индекса PyTorch под свою версию CUDA. Шагам, которые обращаются к LLM (разметка, база знаний, черновик), нужен OpenAI-совместимый endpoint, настройки задаются в `.env` по образцу `.env.example`. Финальные метки и разбиение лежат в `labels/v3_finetuned/`, воспроизводить разметку не требуется.

Веса классификатора и NER скачиваются отдельно, модели Hugging Face скачиваются при первом запуске:

```
cd classifier && gdown "1_RoUFTn-UN6Gmp7p7KN9ecZZntNn8q7T" -O saved_model.tar.gz && tar -xzf saved_model.tar.gz && cd ..
cd ner/ner_v2/ner_v2_artifacts_shared_split && gdown "1DihhjZi2m9bV47t-8DpcZk-76Sw5EuIU" -O best.zip && python -c "import zipfile; zipfile.ZipFile('best.zip').extractall()" && cd ../../..
```

Демо и консольный запуск:

```
cd demo && python app.py
python demo/pipeline.py --text "Hi, my phone was stolen an hour ago and I need to block my SIM card right now"
```

Docker (с GPU нужен NVIDIA Container Toolkit), веса скачать до сборки:

```
docker build -t team-x-triage .
docker run --gpus all --env-file .env -p 7860:7860 -v hf-cache:/hf team-x-triage
```

Интерфейс открывается на http://127.0.0.1:7860. На GPU (H100) все этапы без LLM занимают 0.2 с, вместе с черновиком и проверкой 2.8 с (медиана на 30 сообщениях test), подробности в `demo/README.md`.

В Colab: `colab.ipynb` ставит зависимости, скачивает веса, разбирает примеры, пересчитывает метрики классификатора, поиска и черновиков и открывает демо по публичной ссылке Gradio. Нужны среда с GPU (T4 или др.) и ключ OpenRouter в Secrets ноутбука (`LLM_API_KEY`), там же токен GitHub (`GITHUB_TOKEN`).

## Модели и данные

| Что | Где используется |
|---|---|
| [talkmap/telecom-conversation-corpus](https://huggingface.co/datasets/talkmap/telecom-conversation-corpus) | все данные |
| [microsoft/deberta-v3-large](https://huggingface.co/microsoft/deberta-v3-large) | классификатор |
| [microsoft/deberta-v3-base](https://huggingface.co/microsoft/deberta-v3-base) | NER |
| [Qwen/Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) | поиск статей |
| [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) | поиск статей |
| [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) | разметка intent, sub-intent, sentiment и urgency, база знаний, черновик и проверка |
| [openai/gpt-4o-mini](https://openrouter.ai/openai/gpt-4o-mini) | разметка сущностей NER |

Корпус синтетический: диалоги клиентов с поддержкой оператора без разметки. Метки intent, sub-intent, sentiment и urgency получены LLM для первых реплик клиентов из 10 000 диалогов, сущности NER размечены LLM с правилами и словарями, база знаний сгенерирована LLM по репликам операторов из диалогов train.

## Команда

- Ефимов Сергей (тимлид)
- Осадчук Анастасия
- Коколов Вячеслав
- Коновалова Елизавета
- Антошина Ярослава

## Видеовыступление
[![Смотреть видео](https://drive.google.com/thumbnail?id=1MN7qSNnfymmbEbee3-QH8z97TvoOBXYj&sz=w1000)](https://drive.google.com/file/d/1MN7qSNnfymmbEbee3-QH8z97TvoOBXYj/view?usp=sharing)
