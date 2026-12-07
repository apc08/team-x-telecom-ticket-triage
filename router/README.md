# TicketRouter — детерминированный маршрутизатор обращений

Модуль маршрутизации принимает предсказания классификатора (`intent`, `sub_intent`, `sentiment`, `urgency`) и вычисляет целевую очередь, приоритет, флаг эскалации (negative + high) и трассировку сработавших правил.


## Состав директории `router/`

| Файл | Назначение |
| :--- | :--- |
| `router.py` | Реализация `TicketRouter` и `RoutingDecision`: загрузка конфига, вычисление очереди и приоритета, проверка эскалации, формирование `trace` и `reason`, пакетная маршрутизация файлов, записей и списков текстов. |
| `routing_config.json` | Конфигурация правил: шкала приоритетов `priority_order`, базовый маппинг `urgency_to_priority`, таблица `sub_intent_to_queue`, переопределения `sub_intent_overrides` (`min_priority` и др.) и параметры эскалации. |
| `example_usage.py` | Скрипт запуска: маршрутизирует готовый файл предсказаний (`test_predictions.csv`) и прогоняет 20 демонстрационных текстов через классификатор и роутер. |
| `routing_results_from_file.json` | Выходной JSON по файлу предсказаний на test (`conversation_id`, предсказанные метки и блок `routing`). |
| `routing_results_demo.json` | Выходной JSON для 20 демо-текстов с сохранением исходных строк `text` для визуальной оценки правил. |

## Логика очерёдности и приоритетов

### 1. Очередь по `sub_intent` (`sub_intent_to_queue`)
Каждый `sub_intent` сопоставляется с тематической очередью:
* `security_queue` — безопасность и приватность, потеря/кража SIM, доступ к аккаунту.
* `connectivity_and_roaming` — связь, интернет, роуминг, звонки, SMS, голосовая почта, спам-блокировка, покрытие и сбои.
* `sim_and_account` — операции с SIM/eSIM, управление профилем и аккаунтом.
* `billing_and_payments` — счета, списания, возвраты, платежи, транзакции.
* `plans_and_subscriptions` — тарифы, опции/линии, смена и отмена тарифа.
* `devices_and_repairs` — устройства, ПО, аксессуары/Bluetooth, заказы и ремонт.
* `digital_services` — цифровые и облачные сервисы.
* `general_and_triage` — прочие обращения и запросы без чёткой темы.

### 2. Порядок применения приоритета
Шкала задана в `priority_order` (`["P0", "P1", "P2", "P3", "P4"]`), где `P0` — самый высокий приоритет (резервный верхний уровень для особых/аварийных правил), а дальше идёт убывание важности:

1. **Базовый приоритет по `urgency` (`urgency_to_priority`):** `high` $\rightarrow$ `P1`, `medium` $\rightarrow$ `P2`, `low` $\rightarrow$ `P3`.
2. **Порог `min_priority` из `sub_intent_overrides`:** если для `sub_intent` задан `min_priority` (например, `P1` для `security_and_privacy` или `P2` для `plan_cancellation`), приоритет не опускается ниже этого порога, даже если `urgency` ниже.
3. **Эскалация (`negative + high`):** при одновременном выполнении `sentiment == "negative"` и `urgency == "high"` выставляется `escalate: true`, целевая очередь `queue` переключается на `senior_support` (исходная сохраняется в `base_queue`), а приоритет поднимается до уровня не ниже `escalation_priority` (`P1`).

Каждый шаг фиксируется в `trace` и `reason`, чтобы по любому обращению было видно точное правило.

## Запуск

Маршрутизация из файла предсказаний:

```python
from router.router import TicketRouter

router = TicketRouter()
routed_from_file = router.route_any("classifier/test_predictions.csv")
print(routed_from_file[:2])
```

Маршрутизация по произвольным текстам через классификатор:

```python
from classifier.infer import predict_texts
from router.router import TicketRouter

router = TicketRouter()
routed_from_texts = router.route_texts(
    [
        "My mobile data isn't working in roaming",
        "I lost my SIM card",
    ],
    predict_fn=predict_texts,
)
print(routed_from_texts)
```
Для работы с произвольными текстами (не с готовым файлом предсказаний) директория classifier/ с модулем classifier/infer.py и загруженными весами модели должна лежать рядом с router/ в корне проекта (запуск лучше выполнять из корня репозитория).