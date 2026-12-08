"""Сравнение проверки шагов: NLI-модели против LLM-судьи на предложениях из черновиков evaluate.py."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import CrossEncoder
from sklearn.metrics import cohen_kappa_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import generation.generate as gen  # noqa: E402

NLI_MODELS = ["cross-encoder/nli-deberta-v3-base", "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"]
THRESHOLDS = [0.05, 0.2, 0.5]


def entailment(name, pairs):
    model = CrossEncoder(name, device="cuda" if torch.cuda.is_available() else "cpu")
    label = {v.lower(): int(k) for k, v in model.model.config.id2label.items()}["entailment"]
    return model.predict(pairs, apply_softmax=True, batch_size=32)[:, label]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drafts", default=str(ROOT / "generation/results/drafts.jsonl"))
    parser.add_argument("--n", type=int, default=200)
    args = parser.parse_args()

    rows = [json.loads(line) for line in open(args.drafts, encoding="utf-8")]
    sentences = [({**s}, r["steps"]) for r in rows if r["group"] == "in_domain" for s in r["sentences"]
                 if s["kind"] == "step" and s["source"] in r["steps"]]
    rng = np.random.default_rng(42)
    sentences = [sentences[i] for i in rng.choice(len(sentences), min(args.n, len(sentences)), replace=False)]

    # судья по одному предложению, чтобы вердикт не зависел от соседних шагов
    generator = gen.Generator()
    judge = np.array([generator.check([s], steps)[0]["supported"] for s, steps in sentences])
    pairs = [(steps[s["source"]], s["text"]) for s, steps in sentences]
    print(f"Предложений {len(pairs)}, судья подтверждает {judge.mean():.3f}")
    for name in NLI_MODELS:
        scores = entailment(name, pairs)
        print(f"\n{name}: AUC {roc_auc_score(judge, scores):.3f}")
        for th in THRESHOLDS:
            pred = scores >= th
            print(f"  порог {th}: подтверждено {pred.mean():.3f}, согласие с судьей {np.mean(pred == judge):.3f}, "
                  f"kappa {cohen_kappa_score(pred, judge):.3f}")


if __name__ == "__main__":
    main()
