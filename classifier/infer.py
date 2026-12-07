"""Многоголовая модель DeBERTa-v3-large: инференс на произвольных текстах и на тестовом сплите."""

# Загрузка и распаковка артефактов обученной модели:
# gdown "1_RoUFTn-UN6Gmp7p7KN9ecZZntNn8q7T" -O saved_model.tar.gz
# tar -xzvf saved_model.tar.gz

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent
SPLITS_CSV = BASE_DIR / "splits_fixed.csv"
LABELS_CSV = BASE_DIR / "labels_fixed.csv"
SAVE_DIR = BASE_DIR / "saved_model"
OUT_PATH = BASE_DIR / "test_predictions.csv"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 16


class InferenceDataset(Dataset):
    """Датасет текстов для пакетного инференса."""

    def __init__(self, texts: Iterable[str]) -> None:
        self.texts = list(texts)

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict[str, str]:
        return {"text": self.texts[idx]}


class MultiHeadDeberta(nn.Module):
    """Энкодер DeBERTa с отдельными головами под каждую целевую задачу."""

    def __init__(self, model_name: str, num_classes_dict: dict[str, int]) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(0.2)
        self.heads = nn.ModuleDict({
            col: nn.Linear(hidden, n_cls) for col, n_cls in num_classes_dict.items()
        })

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        feat = self.dropout(pooled)
        return {col: head(feat) for col, head in self.heads.items()}


def load_classifier(
    save_dir: Path = SAVE_DIR,
    device: torch.device = DEVICE,
) -> tuple[
    MultiHeadDeberta,
    AutoTokenizer,
    dict[str, object],
    dict[int, set[int]],
]:
    """Загружает токенизатор, веса модели, метаданные и маску таксономии."""
    with open(save_dir / "artifacts.json", encoding="utf-8") as f:
        artifacts = json.load(f)

    model_name = artifacts["model_name"]
    max_len = int(artifacts["max_len"])
    targets = artifacts["targets"]
    num_classes = artifacts["num_classes"]
    label2id = artifacts["label2id"]
    id2label = {
        col: {int(k): v for k, v in mapping.items()}
        for col, mapping in artifacts["id2label"].items()
    }
    taxonomy = artifacts["taxonomy"]

    tokenizer = AutoTokenizer.from_pretrained(save_dir / "tokenizer")

    model = MultiHeadDeberta(model_name, num_classes).to(device).float()
    state_dict = torch.load(save_dir / "model_state.pt", map_location=device)
    if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
        state_dict = state_dict["model_state_dict"]
    model.load_state_dict(state_dict)
    model.eval()

    allowed_sub_ids_by_intent_id = {
        intent_id: {
            label2id["sub_intent"][s]
            for s in taxonomy.get(intent_name, [])
            if s in label2id["sub_intent"]
        }
        for intent_id, intent_name in id2label["intent"].items()
    }

    meta = {
        "max_len": max_len,
        "targets": targets,
        "num_classes": num_classes,
        "id2label": id2label,
    }
    return model, tokenizer, meta, allowed_sub_ids_by_intent_id


_MODEL: MultiHeadDeberta | None = None
_TOKENIZER = None
_META: dict[str, object] | None = None
_ALLOWED_SUB_IDS: dict[int, set[int]] | None = None


def _get_runtime() -> tuple[MultiHeadDeberta, AutoTokenizer, dict[str, object], dict[int, set[int]]]:
    """инициализирует модель и токенизатор при первом вызове predict_texts."""
    global _MODEL, _TOKENIZER, _META, _ALLOWED_SUB_IDS
    if _MODEL is None or _TOKENIZER is None or _META is None or _ALLOWED_SUB_IDS is None:
        _MODEL, _TOKENIZER, _META, _ALLOWED_SUB_IDS = load_classifier(SAVE_DIR, DEVICE)
    return _MODEL, _TOKENIZER, _META, _ALLOWED_SUB_IDS


def predict_texts(texts: Iterable[str], batch_size: int = BATCH_SIZE) -> dict[str, np.ndarray]:
    """Предсказывает intent, sub_intent (с маской таксономии), sentiment и urgency для любых текстов."""
    text_list = list(texts)
    targets: list[str] = _META["targets"] if _META else []
    if not text_list:
        model, tokenizer, meta, allowed_sub_ids = _get_runtime()
        return {col: np.array([], dtype=object) for col in meta["targets"]}

    model, tokenizer, meta, allowed_sub_ids = _get_runtime()
    max_len: int = meta["max_len"]
    targets = meta["targets"]
    num_classes: dict[str, int] = meta["num_classes"]
    id2label: dict[str, dict[int, str]] = meta["id2label"]

    def infer_collate_fn(batch: list[dict[str, str]]) -> dict[str, torch.Tensor]:
        return tokenizer(
            [x["text"] for x in batch],
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )

    loader = DataLoader(
        InferenceDataset(text_list),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=infer_collate_fn,
    )
    raw_preds = {col: [] for col in targets}
    sub_probs_list = []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            logits = model(input_ids, attention_mask)
            for col in targets:
                raw_preds[col].append(logits[col].argmax(dim=-1).cpu().numpy())
            sub_probs_list.append(
                torch.softmax(logits["sub_intent"].float(), dim=-1).cpu().numpy()
            )

    for col in targets:
        raw_preds[col] = np.concatenate(raw_preds[col])
    sub_probs = np.concatenate(sub_probs_list)

    masked_sub_ids = np.empty_like(raw_preds["sub_intent"])
    for i, intent_id in enumerate(raw_preds["intent"]):
        allowed = allowed_sub_ids.get(int(intent_id), set())
        if allowed:
            row = np.full(num_classes["sub_intent"], -1.0, dtype=np.float32)
            idx = list(allowed)
            row[idx] = sub_probs[i, idx]
            masked_sub_ids[i] = int(np.argmax(row))
        else:
            masked_sub_ids[i] = raw_preds["sub_intent"][i]

    preds = {
        col: np.array([id2label[col][int(x)] for x in raw_preds[col]])
        for col in targets
    }
    preds["sub_intent"] = np.array([id2label["sub_intent"][int(x)] for x in masked_sub_ids])
    return preds


def run_test_split(splits_csv: Path = SPLITS_CSV, labels_csv: Path = LABELS_CSV, out_path: Path = OUT_PATH, batch_size: int = BATCH_SIZE) -> pd.DataFrame:
    """Запускает офлайн-инференс на тестовом сплите и сохраняет CSV."""
    splits_df = pd.read_csv(splits_csv)
    labels_df = pd.read_csv(labels_csv)

    test_df = (
        splits_df[splits_df["split"] == "test"]
        .merge(labels_df, on="conversation_id", how="inner")
        .reset_index(drop=True)
    )
    preds = predict_texts(test_df["text"].tolist(), batch_size=batch_size)

    result_df = test_df.copy()
    for col, arr in preds.items():
        result_df[f"pred_{col}"] = arr

    _, _, meta, _ = _get_runtime()
    for col in meta["targets"]:
        pred_col = f"pred_{col}"
        if col in result_df.columns and pred_col in result_df.columns:
            result_df[f"match_{col}"] = result_df[col].astype(str) == result_df[pred_col].astype(str)

    result_df.to_csv(out_path, index=False, encoding="utf-8")
    print(f"Сохранено {len(result_df)} строк в {out_path}")
    return result_df


if __name__ == "__main__":
    run_test_split()