from __future__ import annotations

"""Детерминированный маршрутизатор обращений по выходам классификатора.

Правила задаются в JSON-конфиге:
1. sub_intent -> очередь (из 7 тематических очередей);
2. urgency -> приоритет (high -> P1, medium -> P2, low -> P3) + опциональный min_priority по sub_intent;
3. negative + high -> эскалация на старшего оператора (escalation_queue, escalate=True).
"""

import argparse
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Callable

import pandas as pd

DEFAULT_CONFIG_PATH = Path(__file__).with_name("routing_config.json")


@dataclass(frozen=True)
class RoutingDecision:
    """Прозрачное решение маршрутизации для одного обращения."""

    queue: str
    base_queue: str
    priority: str
    escalate: bool
    matched_rule: str
    reason: str
    needs_review: bool = False
    trace: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Преобразует решение маршрутизации в обычный словарь."""
        return asdict(self)


class TicketRouter:
    """Маршрутизирует тикеты по правилам из JSON-конфига."""

    def __init__(self, config_path: str | Path = DEFAULT_CONFIG_PATH) -> None:
        """Загружает таблицы очередей, приоритетов и правило эскалации."""
        config = json.loads(Path(config_path).read_text(encoding="utf-8"))

        self.priority_order: list[str] = [
            p.strip().upper() for p in config.get("priority_order", ["P0", "P1", "P2", "P3", "P4"])
        ]
        self._priority_rank: dict[str, int] = {p: i for i, p in enumerate(self.priority_order)}

        self.urgency_to_priority: dict[str, str] = {
            k.strip().lower(): v.strip().upper()
            for k, v in config.get("urgency_to_priority", {"high": "P1", "medium": "P2", "low": "P3"}).items()
        }
        self.default_priority: str = str(config.get("default_priority", "P3")).strip().upper()
        self.default_queue: str = str(config.get("default_queue", "general_and_triage")).strip()

        self.sub_intent_to_queue: dict[str, str] = {
            k.strip().lower(): str(v).strip()
            for k, v in config.get("sub_intent_to_queue", {}).items()
        }
        self.sub_intent_overrides: dict[str, dict[str, Any]] = {
            k.strip().lower(): v
            for k, v in config.get("sub_intent_overrides", {}).items()
        }

        esc_rule = config.get("escalation_rule") or {}
        self.escalation_sentiment: str = str(esc_rule.get("sentiment", "negative")).strip().lower()
        self.escalation_urgency: str = str(esc_rule.get("urgency", "high")).strip().lower()
        self.escalation_queue: str = str(config.get("escalation_queue", "senior_support")).strip()
        self.escalation_priority: str = str(config.get("escalation_priority", "P1")).strip().upper()

        raw_threshold = config.get("low_confidence_threshold")
        self.low_confidence_threshold: float | None = float(raw_threshold) if raw_threshold is not None else None

    def _higher_priority(self, current: str, candidate: str) -> str:
        """Возвращает более высокий приоритет согласно `priority_order` (меньший индекс = выше приоритет)."""
        cur_norm = current.strip().upper()
        cand_norm = candidate.strip().upper()
        cur_rank = self._priority_rank.get(cur_norm, len(self.priority_order))
        cand_rank = self._priority_rank.get(cand_norm, len(self.priority_order))
        return cand_norm if cand_rank < cur_rank else cur_norm

    def route(
        self,
        intent: str,
        sub_intent: str,
        sentiment: str,
        urgency: str,
        confidence: float | None = None,
    ) -> RoutingDecision:
        """Вычисляет очередь, приоритет, эскалацию и трассировку сработавших правил."""
        _ = (intent or "").strip().lower()
        sub_val = (sub_intent or "").strip().lower()
        sent_val = (sentiment or "").strip().lower()
        urg_val = (urgency or "").strip().lower()

        trace: list[str] = []
        needs_review = False
        matched_rules: list[str] = []

        # 1. Таблица sub_intent -> очередь
        if sub_val in self.sub_intent_to_queue:
            base_queue = self.sub_intent_to_queue[sub_val]
            trace.append(f"queue: sub_intent='{sub_val}' -> '{base_queue}'")
            matched_rules.append("sub_intent_to_queue")
        else:
            base_queue = self.default_queue
            needs_review = True
            trace.append(f"queue: unknown sub_intent='{sub_val or 'empty'}' -> default '{base_queue}' (needs_review=True)")
            matched_rules.append("default_queue_fallback")

        # 2. Таблица urgency -> приоритет
        if urg_val in self.urgency_to_priority:
            priority = self.urgency_to_priority[urg_val]
            trace.append(f"priority: urgency='{urg_val}' -> '{priority}'")
            matched_rules.append("urgency_to_priority")
        else:
            priority = self.default_priority
            needs_review = True
            trace.append(f"priority: unknown urgency='{urg_val or 'empty'}' -> default '{priority}' (needs_review=True)")
            matched_rules.append("default_priority_fallback")

        # 3. Дополнительные переопределения по sub_intent из конфига
        override = self.sub_intent_overrides.get(sub_val, {})
        if "queue" in override:
            base_queue = str(override["queue"]).strip()
            trace.append(f"override: queue -> '{base_queue}'")
            matched_rules.append("sub_intent_override.queue")

        if "priority" in override:
            priority = str(override["priority"]).strip().upper()
            trace.append(f"override: fixed priority -> '{priority}'")
            matched_rules.append("sub_intent_override.priority")
        elif "min_priority" in override:
            min_prio = str(override["min_priority"]).strip().upper()
            new_prio = self._higher_priority(priority, min_prio)
            trace.append(f"override: min_priority='{min_prio}' with current='{priority}' -> '{new_prio}'")
            priority = new_prio
            matched_rules.append("sub_intent_override.min_priority")

        # 4. Правило эскалации: negative + high -> старший оператор
        escalate = False
        if sent_val == self.escalation_sentiment and urg_val == self.escalation_urgency:
            escalate = True
            queue = self.escalation_queue
            priority = self._higher_priority(priority, self.escalation_priority)
            trace.append(
                f"escalation: sentiment='{sent_val}' & urgency='{urg_val}' -> queue='{queue}', priority='{priority}', escalate=True"
            )
            matched_rules.append("escalation_rule(negative+high)")
        else:
            queue = base_queue
            trace.append(f"escalation: not triggered (sentiment='{sent_val}', urgency='{urg_val}') -> queue='{queue}'")

        if self.low_confidence_threshold is not None and confidence is not None and confidence < self.low_confidence_threshold:
            needs_review = True
            trace.append(f"review: confidence {confidence:.3f} < {self.low_confidence_threshold:.3f} -> needs_review=True")
            matched_rules.append("low_confidence_review")

        return RoutingDecision(
            queue=queue,
            base_queue=base_queue,
            priority=priority,
            escalate=escalate,
            matched_rule="+".join(matched_rules),
            reason=" | ".join(trace),
            needs_review=needs_review,
            trace=trace,
        )

    @staticmethod
    def _extract_columns(source: dict[str, Any] | pd.DataFrame) -> dict[str, list[Any]]:
        """Извлекает списки предсказаний (и опциональную уверенность) из dict или DataFrame."""
        required_aliases = {
            "intent": ("intent", "pred_intent"),
            "sub_intent": ("sub_intent", "pred_sub_intent"),
            "sentiment": ("sentiment", "pred_sentiment"),
            "urgency": ("urgency", "pred_urgency"),
        }
        optional_aliases = {"confidence": ("confidence", "pred_confidence", "sub_intent_prob")}

        if isinstance(source, pd.DataFrame):
            result: dict[str, list[Any]] = {}
            for target, candidates in required_aliases.items():
                found = next((col for col in candidates if col in source.columns), None)
                if found is None:
                    raise KeyError(f"Не найдена колонка для '{target}': ожидалось одно из {candidates}")
                result[target] = source[found].tolist()
            conf_col = next((col for col in optional_aliases["confidence"] if col in source.columns), None)
            result["confidence"] = source[conf_col].tolist() if conf_col is not None else [None] * len(result["intent"])
            return result

        if isinstance(source, dict):
            result = {}
            for target, candidates in required_aliases.items():
                found = next((k for k in candidates if k in source), None)
                if found is None:
                    raise KeyError(f"Не найден ключ для '{target}': ожидалось одно из {candidates}")
                result[target] = list(source[found])
            conf_key = next((k for k in optional_aliases["confidence"] if k in source), None)
            result["confidence"] = list(source[conf_key]) if conf_key is not None else [None] * len(result["intent"])
            return result

        raise TypeError("Ожидается dict, pd.DataFrame, list[dict] или путь к файлу")

    def route_preds(self, preds: dict[str, Any] | pd.DataFrame) -> list[dict[str, Any]]:
        """Маршрутизирует батч предсказаний в виде словаря списков или `DataFrame`."""
        normalized = self._extract_columns(preds)
        n = len(normalized["intent"])
        id_values = None
        if isinstance(preds, pd.DataFrame):
            id_col = next((c for c in ("conversation_id", "ticket_id") if c in preds.columns), None)
            if id_col is not None:
                id_values = preds[id_col].tolist()
        elif isinstance(preds, dict):
            id_key = next((k for k in ("conversation_id", "ticket_id") if k in preds), None)
            if id_key is not None:
                id_values = list(preds[id_key])

        rows: list[dict[str, Any]] = []
        for i in range(n):
            raw_conf = normalized["confidence"][i]
            conf_val = float(raw_conf) if raw_conf is not None and pd.notna(raw_conf) else None
            item: dict[str, Any] = {
                "intent": str(normalized["intent"][i]),
                "sub_intent": str(normalized["sub_intent"][i]),
                "sentiment": str(normalized["sentiment"][i]),
                "urgency": str(normalized["urgency"][i]),
            }
            if id_values is not None and pd.notna(id_values[i]):
                item["conversation_id"] = id_values[i]
            if conf_val is not None:
                item["confidence"] = conf_val
            decision = self.route(
                intent=item["intent"],
                sub_intent=item["sub_intent"],
                sentiment=item["sentiment"],
                urgency=item["urgency"],
                confidence=conf_val,
            )
            item["routing"] = decision.to_dict()
            rows.append(item)
        return rows

    def route_texts(
        self,
        texts: list[str],
        predict_fn: Callable[..., dict[str, Any] | pd.DataFrame],
        batch_size: int | None = None,
    ) -> list[dict[str, Any]]:
        """Прогоняет тексты через `predict_fn` в памяти и маршрутизирует результат."""
        text_list = list(texts)
        preds = predict_fn(text_list, batch_size=batch_size) if batch_size is not None else predict_fn(text_list)
        routed = self.route_preds(preds)
        for i, row in enumerate(routed):
            row["text"] = text_list[i]
        return routed

    def route_records(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Маршрутизирует список словарей-записей, сохраняя исходные поля тикета."""
        rows: list[dict[str, Any]] = []
        for rec in records:
            intent = str(rec.get("intent", rec.get("pred_intent", "")))
            sub_intent = str(rec.get("sub_intent", rec.get("pred_sub_intent", "")))
            sentiment = str(rec.get("sentiment", rec.get("pred_sentiment", "")))
            urgency = str(rec.get("urgency", rec.get("pred_urgency", "")))
            raw_conf = rec.get("confidence", rec.get("pred_confidence", rec.get("sub_intent_prob")))
            conf_val = float(raw_conf) if raw_conf is not None and pd.notna(raw_conf) else None
            decision = self.route(
                intent=intent,
                sub_intent=sub_intent,
                sentiment=sentiment,
                urgency=urgency,
                confidence=conf_val,
            )
            enriched = dict(rec)
            enriched.update({
                "intent": intent,
                "sub_intent": sub_intent,
                "sentiment": sentiment,
                "urgency": urgency,
                "routing": decision.to_dict(),
            })
            rows.append(enriched)
        return rows

    def route_file(self, file_path: str | Path) -> list[dict[str, Any]]:
        """Загружает предсказания из `.csv` или `.json` и возвращает решения маршрутизации."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Файл не найден: {path}")
        suffix = path.suffix.lower()
        if suffix == ".csv":
            return self.route_preds(pd.read_csv(path))
        if suffix == ".json":
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                return self.route_records(raw)
            if isinstance(raw, dict):
                return self.route_preds(raw)
            raise ValueError("JSON должен содержать список записей или словарь списков")
        raise ValueError(f"Неподдерживаемый формат файла: {path.suffix} (ожидается .csv или .json)")

    def route_any(self, source: dict[str, Any] | pd.DataFrame | list[dict[str, Any]] | str | Path) -> list[dict[str, Any]]:
        """Маршрутизирует данные любого поддерживаемого типа (в памяти или из файла)."""
        if isinstance(source, (str, Path)):
            return self.route_file(source)
        if isinstance(source, list):
            return self.route_records(source)
        return self.route_preds(source)


def _parse_args() -> argparse.Namespace:
    """Разбирает аргументы CLI для проверки или пакетного запуска роутера."""
    parser = argparse.ArgumentParser(description="Прозрачная маршрутизация предсказаний классификатора.")
    parser.add_argument("--input", type=str, default=None, help="Путь к CSV/JSON с предсказаниями.")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH), help="Путь к routing_config.json.")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    ticket_router = TicketRouter(config_path=args.config)

    if args.input:
        routed = ticket_router.route_any(args.input)
    else:
        sample_batch = [
            {
                "ticket_id": "t-1",
                "text": "My mobile data isn't working in roaming and I'm really frustrated",
                "intent": "roaming",
                "sub_intent": "roaming_issues",
                "sentiment": "negative",
                "urgency": "high",
            },
            {
                "ticket_id": "t-2",
                "text": "How can I switch to a family plan?",
                "intent": "plan_and_tariff",
                "sub_intent": "plan_information",
                "sentiment": "non_negative",
                "urgency": "low",
            },
        ]
        routed = ticket_router.route_records(sample_batch)

    print(f"Обработано обращений: {len(routed)}")
    for item in routed:
        print(json.dumps(item, ensure_ascii=False, indent=2))


__all__ = ["DEFAULT_CONFIG_PATH", "RoutingDecision", "TicketRouter"]