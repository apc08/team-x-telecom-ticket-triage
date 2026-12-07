"""Офлайн-инференс многоголовой модели DeBERTa-v3-large на тестовом сплите."""

import json
from pathlib import Path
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

splits_df = pd.read_csv(SPLITS_CSV)
labels_df = pd.read_csv(LABELS_CSV)

test_df = (
    splits_df[splits_df["split"] == "test"]
    .merge(labels_df, on="conversation_id", how="inner")
    .reset_index(drop=True)
)
test_texts = test_df["text"].tolist()

# Загрузка и распаковка артефактов модели при необходимости:
# gdown "1_RoUFTn-UN6Gmp7p7KN9ecZZntNn8q7T" -O saved_model.tar.gz
# tar -xzvf saved_model.tar.gz

with open(SAVE_DIR / "artifacts.json", encoding="utf-8") as f:
    artifacts = json.load(f)

MODEL_NAME = artifacts["model_name"]
MAX_LEN = int(artifacts["max_len"])
targets = artifacts["targets"]
num_classes = artifacts["num_classes"]
label2id = artifacts["label2id"]
id2label = {
    col: {int(k): v for k, v in mapping.items()}
    for col, mapping in artifacts["id2label"].items()
}
taxonomy = artifacts["taxonomy"]

tokenizer = AutoTokenizer.from_pretrained(SAVE_DIR / "tokenizer")


class InferenceDataset(Dataset):
    def __init__(self, texts):
        self.texts = list(texts)

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return {"text": self.texts[idx]}


def infer_collate_fn(batch):
    return tokenizer(
        [x["text"] for x in batch],
        padding=True,
        truncation=True,
        max_length=MAX_LEN,
        return_tensors="pt",
    )


class MultiHeadDeberta(nn.Module):
    def __init__(self, model_name, num_classes_dict):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(0.2)
        self.heads = nn.ModuleDict({
            col: nn.Linear(hidden, n_cls) for col, n_cls in num_classes_dict.items()
        })

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        feat = self.dropout(pooled)
        return {col: head(feat) for col, head in self.heads.items()}


model = MultiHeadDeberta(MODEL_NAME, num_classes).to(DEVICE).float()
state_dict = torch.load(SAVE_DIR / "model_state.pt", map_location=DEVICE)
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


def predict_texts(texts, batch_size: int = BATCH_SIZE) -> dict[str, np.ndarray]:
    loader = DataLoader(
        InferenceDataset(texts),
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
        allowed = allowed_sub_ids_by_intent_id.get(int(intent_id), set())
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


preds = predict_texts(test_texts)

result_df = test_df.copy()
for col, arr in preds.items():
    result_df[f"pred_{col}"] = arr

for col in targets:
    pred_col = f"pred_{col}"
    if col in result_df.columns and pred_col in result_df.columns:
        result_df[f"match_{col}"] = result_df[col].astype(str) == result_df[pred_col].astype(str)

result_df.to_csv(OUT_PATH, index=False, encoding="utf-8")
print(f"Сохранено {len(result_df)} строк в {OUT_PATH}")