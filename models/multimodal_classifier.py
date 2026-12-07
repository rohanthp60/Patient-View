from collections.abc import Sequence
from copy import deepcopy

import torch
from torch import Tensor, nn


PUBMEDBERT_MODEL_NAME = (
    "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext"
)


def _as_text_batch(clinical_letters: str | Sequence[str]) -> list[str]:
    if isinstance(clinical_letters, str):
        return [clinical_letters]
    return list(clinical_letters)


class TinyCNN(nn.Module):
    """Encode an image tensor as a four-dimensional feature vector."""

    def __init__(self, in_channels: int = 3, output_dim: int = 4) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )
        self.projection = nn.Linear(32, output_dim)

    def forward(self, images: Tensor) -> Tensor:
        return self.projection(self.features(images))


class BloodMarkerMLP(nn.Module):
    """Encode markers ordered as eGFR, uACR, FGF23, and Hb."""

    def __init__(self, hidden_dim: int = 16, output_dim: int = 4) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(4, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, blood_markers: Tensor) -> Tensor:
        if blood_markers.ndim != 2 or blood_markers.shape[1] != 4:
            raise ValueError(
                "blood_markers must have shape (batch_size, 4), ordered "
                "as eGFR, uACR, FGF23, Hb"
            )
        return self.layers(blood_markers)


class PubMedBERTEncoder(nn.Module):
    """Tokenize and encode clinical letters into four-dimensional features."""

    def __init__(
        self,
        model_name: str = PUBMEDBERT_MODEL_NAME,
        max_length: int = 512,
        output_dim: int = 4,
    ) -> None:
        super().__init__()
        if max_length < 1:
            raise ValueError("max_length must be at least 1")

        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.bert = AutoModel.from_pretrained(model_name)
        self.max_length = max_length
        self.projection = nn.Linear(self.bert.config.hidden_size, output_dim)

    def forward(self, clinical_letters: str | Sequence[str]) -> Tensor:
        texts = _as_text_batch(clinical_letters)
        if not texts:
            raise ValueError("clinical_letters must contain at least one letter")

        device = next(self.bert.parameters()).device
        tokens = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        tokens = {name: tensor.to(device) for name, tensor in tokens.items()}
        outputs = self.bert(**tokens)
        cls_embedding = outputs.last_hidden_state[:, 0]
        return self.projection(cls_embedding)


class MultimodalClassifier(nn.Module):
    """Fuse image, marker, and clinical-letter features into class logits."""

    def __init__(
        self,
        bert_model_name: str = PUBMEDBERT_MODEL_NAME,
        max_text_length: int = 512,
        image_channels: int = 3,
        text_encoder: nn.Module | None = None,
        num_classes: int = 3,
    ) -> None:
        super().__init__()
        if num_classes < 2:
            raise ValueError("num_classes must be at least 2")
        self.image_encoder = TinyCNN(in_channels=image_channels)
        self.marker_encoder = BloodMarkerMLP()
        self.text_encoder = (
            text_encoder
            if text_encoder is not None
            else PubMedBERTEncoder(
                model_name=bert_model_name,
                max_length=max_text_length,
            )
        )
        self.fusion_dropout = nn.Dropout(p=0.0)
        self.classifier = nn.Linear(4 + 4 + 4, num_classes)

    def forward(
        self,
        images: Tensor,
        blood_markers: Tensor,
        clinical_letters: str | Sequence[str],
    ) -> Tensor:
        texts = _as_text_batch(clinical_letters)
        if (
            images.shape[0] != blood_markers.shape[0]
            or len(texts) != images.shape[0]
        ):
            raise ValueError(
                "images, blood_markers, and clinical_letters must have "
                "the same batch size"
            )

        image_features = self.image_encoder(images)
        marker_features = self.marker_encoder(blood_markers)
        text_features = self.text_encoder(texts)
        combined = torch.cat(
            (image_features, marker_features, text_features), dim=1
        )
        return self.classifier(self.fusion_dropout(combined))

    def predict_proba(
        self,
        images: Tensor,
        blood_markers: Tensor,
        clinical_letters: str | Sequence[str],
    ) -> Tensor:
        """Return probabilities in the classifier's output class order."""
        logits = self(images, blood_markers, clinical_letters)
        return torch.softmax(logits, dim=1)

