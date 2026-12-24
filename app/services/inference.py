import json
from pathlib import Path
from typing import Protocol, cast

from fastapi import HTTPException, Request

from app.schemas import LABELS, ClassScore, Label


class Classifier(Protocol):
    max_length: int

    def predict(self, text: str) -> list[ClassScore]: ...


class BertClassifier:
    def __init__(self, path: Path) -> None:
        if not (path / "model.safetensors").is_file():
            raise FileNotFoundError("Trained BERT model.safetensors not found")

        import torch
        from transformers import BertForSequenceClassification, BertTokenizerFast

        self.torch = torch
        config_file = path / "training_config.json"
        self.max_length = int(json.loads(config_file.read_text())["max_length"]) if config_file.exists() else 256
        if not 2 <= self.max_length <= 512:
            raise ValueError("Invalid BERT max_length")
        self.tokenizer = BertTokenizerFast.from_pretrained(path, local_files_only=True)
        self.model = BertForSequenceClassification.from_pretrained(
            path, local_files_only=True, use_safetensors=True
        )
        mapping = self.model.config.id2label
        if len(mapping) != len(LABELS) or set(mapping.values()) != set(LABELS):
            raise ValueError("Checkpoint labels do not match the seven expected classes")
        self.labels = [cast(Label, mapping[i]) for i in range(len(LABELS))]
        self.model.eval()

    def predict(self, text: str) -> list[ClassScore]:
        inputs = self.tokenizer(" ".join(text.split()), truncation=True, max_length=self.max_length,
                                return_tensors="pt")
        with self.torch.inference_mode():
            probabilities = self.model(**inputs).logits.softmax(dim=-1)[0].tolist()
        return sorted(
            [ClassScore(label=label, score=score) for label, score in zip(self.labels, probabilities, strict=True)],
            key=lambda item: item.score, reverse=True,
        )


def get_classifier(request: Request) -> Classifier:
    classifier: Classifier | None = request.app.state.classifier
    if classifier is None:
        raise HTTPException(503, "Trained BERT is not loaded; see README")
    return classifier
