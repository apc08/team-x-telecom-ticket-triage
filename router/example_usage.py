from __future__ import annotations

"""Демонстрация полной маршрутизации обращений из файла предсказаний и по произвольному тексту."""

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from classifier.infer import predict_texts
from router.router import TicketRouter

router = TicketRouter()

# Вариант 1: из готового файла предсказаний с сохранением полного результата в JSON
preds_path = PROJECT_ROOT / "classifier" / "test_predictions.csv"
routed_from_file = router.route_any(preds_path)

out_path = PROJECT_ROOT / "router" / "routing_results_from_file.json"
out_path.write_text(json.dumps(routed_from_file, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"Из файла обработано: {len(routed_from_file)} (сохранено в {out_path})")
for item in routed_from_file[:5]:
    print(json.dumps(item, ensure_ascii=False))

# Вариант 2: прямой вызов классификатора на произвольных обращениях с сохранением в демо-JSON
sample_texts = [
    "My mobile data isn't working in roaming",
    "I lost my SIM card",
    "Someone logged into my account without permission",
    "I see a suspicious charge on my bill",
    "My payment failed twice today",
    "How much does international roaming cost in Italy?",
    "Can I activate roaming from the app?",
    "No signal and no internet at home since morning",
    "Outgoing calls drop after a few seconds",
    "I can't send SMS messages to another carrier",
    "How do I block spam calls on my number?",
    "Voicemail isn't notifying me about new messages",
    "I need a replacement eSIM for my new phone",
    "How do I update my billing address in my profile?",
    "Why was I charged a late fee this month?",
    "I want to switch to a cheaper monthly plan",
    "Can I add an extra line to my family plan?",
    "How do I cancel my current plan?",
    "My phone screen glitches after the latest update",
    "My Bluetooth headset won't pair with the device",
]
routed_from_texts = router.route_texts(sample_texts, predict_fn=predict_texts)

demo_out_path = PROJECT_ROOT / "router" / "routing_results_demo.json"
demo_out_path.write_text(json.dumps(routed_from_texts, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"\nПо произвольным текстам обработано: {len(routed_from_texts)} (сохранено в {demo_out_path})")
for item in routed_from_texts[:5]:
    print(json.dumps(item, ensure_ascii=False, indent=2))