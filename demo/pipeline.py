"""triage(text): классификатор, NER, маршрутизация, поиск статей и черновик ответа."""
import argparse
import json
import sys
import time
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from classifier.infer import predict_texts  # noqa: E402
from generation.generate import Generator  # noqa: E402
from retrieval.retriever import Retriever  # noqa: E402
from router.router import TicketRouter  # noqa: E402

NER_DIR = ROOT / "ner" / "ner_v2" / "ner_v2_artifacts_shared_split"


def load_ner():
    """Обученная модель NER, если веса скачаны; иначе словари и regex из ее разметки."""
    if (NER_DIR / "best").exists():
        from ner.ner_v2.ner_inference import NERPredictor
        return NERPredictor(NER_DIR).predict, "deberta-v3-base"
    spec = spec_from_file_location("ner_rules", NER_DIR / "annotation" / "ner_rules.py")
    rules = module_from_spec(spec)
    spec.loader.exec_module(rules)
    return rules.baseline, "словари и regex"


class Triage:
    def __init__(self):
        self.ner, self.ner_source = load_ner()
        self.router = TicketRouter()
        self.retriever = Retriever()
        self.generator = Generator()
        predict_texts(["warm up"])

    def __call__(self, text):
        timings, start = {}, time.perf_counter()

        def tick(name):
            nonlocal start
            timings[name] = round(time.perf_counter() - start, 2)
            start = time.perf_counter()

        labels = {k: str(v[0]) for k, v in predict_texts([text]).items()}
        tick("classifier")
        entities = self.ner(text)
        tick("ner")
        route = self.router.route(**labels).to_dict()
        tick("router")
        articles = self.retriever.search(text, k=3)
        tick("retrieval")
        draft = self.generator.draft(text, articles, labels["sub_intent"], entities)
        tick("generation")
        return {**labels, "entities": entities, "queue": route["queue"], "base_queue": route["base_queue"],
                "priority": route["priority"], "escalate": route["escalate"], "route_trace": route["trace"],
                "articles": articles, **draft, "ner_source": self.ner_source, "timings": timings}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", required=True, help="сообщение клиента")
    print(json.dumps(Triage()(parser.parse_args().text), ensure_ascii=False, indent=1, default=str))
