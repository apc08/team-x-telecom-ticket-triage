"""Инференс NER v2: DeBERTa и формальные сущности MONEY/QUANTITY."""

import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer


class NERPredictor:
    """Загружает готовые артефакты и извлекает сущности из текста."""

    def __init__(self, artifacts_dir, device=None, batch_size=None):
        root = Path(artifacts_dir).resolve()
        self.config = json.loads((root / "pipeline.json").read_text(encoding="utf-8"))
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.batch_size = int(batch_size if batch_size is not None else self.config["eval_batch"])
        self.max_length = int(self.config["max_length"])
        self.context = int(self.config["context"])
        if self.batch_size < 1 or self.context < 0 or self.max_length - 2 <= 2 * self.context:
            raise ValueError("Некорректные параметры батча или окон.")

        # Загружаем локальные веса и токенизатор лучшего чекпоинта
        self.tokenizer = AutoTokenizer.from_pretrained(root / "best", use_fast=True, local_files_only=True)
        self.model = AutoModelForTokenClassification.from_pretrained(root / "best", local_files_only=True)
        self.model = self.model.float().to(self.device).eval()
        self.id2label = {int(i): tag for i, tag in self.model.config.id2label.items()}
        if self.id2label != {int(i): tag for i, tag in self.config["id2label"].items()}:
            raise ValueError("BIO-метки модели не совпадают с pipeline.json.")
        self.use_fp16 = self.device.type == "cuda" and bool(self.config["fp16"])

        # Используем именно правила из сохранённой версии эксперимента
        spec = spec_from_file_location("ner_rules_v2_runtime", root / "annotation" / "ner_rules.py")
        self.rules = module_from_spec(spec)
        spec.loader.exec_module(self.rules)

    @staticmethod
    def _normalize_offsets(text, offsets):
        """Нормализует границы субтокенов как в ноутбуке обучения."""
        result, last = [], 0
        for start, end in offsets:
            start = min(end, max(start, last))
            while start < end and text[start].isspace():
                start += 1
            while end > start and text[end - 1].isspace():
                end -= 1
            result.append((start, end))
            last = max(last, end)
        return result

    def _decode(self, text, offsets, ids):
        """Преобразует BIO-метки в символьные спаны."""
        spans, current = [], None
        for (start, end), tag_id in zip(offsets, ids, strict=True):
            if start == end:
                continue
            tag = self.id2label[int(tag_id)]
            if tag == "O":
                current = None
                continue
            prefix, label = tag.split("-", 1)
            if prefix == "B" or current is None or current["label"] != label:
                current = {"start": start, "end": end, "label": label, "sources": ["deberta"]}
                spans.append(current)
            else:
                current["end"] = end
        for span in spans:
            span["text"] = text[span["start"]:span["end"]]
        return spans

    @torch.inference_mode()
    def predict_batch(self, texts):
        """Возвращает список аннотаций для списка исходных текстов."""
        if isinstance(texts, str):
            raise TypeError("Для одного текста используйте predict().")
        texts = list(texts)
        if any(not isinstance(text, str) for text in texts):
            raise TypeError("Каждая реплика должна быть строкой.")
        docs, pieces, sequences = [], [], []
        width = self.max_length - 2
        step = width - 2 * self.context

        # Токенизация и окна с контекстом без усечения длинных реплик
        for doc_id, text in enumerate(texts):
            encoded = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
            tokens = encoded.input_ids
            offsets = self._normalize_offsets(text, encoded.offset_mapping)
            docs.append(offsets)
            n = len(tokens)
            sequences.append([self.config["label2id"]["O"]] * n)
            core = n if 0 < n <= width else step
            for start in range(0, n, core):
                end = min(start + core, n)
                left = max(0, start - self.context)
                right = min(n, end + self.context)
                ids = [self.tokenizer.cls_token_id] + tokens[left:right] + [self.tokenizer.sep_token_id]
                pieces.append((doc_id, start, end, 1 + start - left, ids))

        # Инференс батчами с динамическим padding
        for pos in range(0, len(pieces), self.batch_size):
            batch = pieces[pos:pos + self.batch_size]
            size = max(len(piece[-1]) for piece in batch)
            inputs = [p[-1] + [self.tokenizer.pad_token_id] * (size - len(p[-1])) for p in batch]
            masks = [[1] * len(p[-1]) + [0] * (size - len(p[-1])) for p in batch]
            inputs = torch.tensor(inputs, dtype=torch.long, device=self.device)
            masks = torch.tensor(masks, dtype=torch.long, device=self.device)
            with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.use_fp16):
                logits = self.model(input_ids=inputs, attention_mask=masks).logits
            predictions = logits.argmax(dim=-1).cpu().tolist()
            for (doc_id, start, end, local, _), ids in zip(batch, predictions):
                sequences[doc_id][start:end] = ids[local:local + end - start]

        # Восстанавливаем сущности и добавляем формальные классы с приоритетом regex
        return [
            self.rules.flat(self._decode(text, offsets, ids) + self.rules.formal_spans(text))
            for text, offsets, ids in zip(texts, docs, sequences)
        ]

    def predict(self, text):
        """Извлекает сущности из одной реплики."""
        return self.predict_batch([text])[0]
