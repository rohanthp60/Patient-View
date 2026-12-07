import argparse
import base64
import io
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from sklearn.model_selection import train_test_split
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset, Subset

if __package__:
    from .multimodal_classifier import (
        PUBMEDBERT_MODEL_NAME,
        MultimodalClassifier,
    )
else:
    from multimodal_classifier import (
        PUBMEDBERT_MODEL_NAME,
        MultimodalClassifier,
    )


MARKER_NAMES = ("eGFR", "uACR", "FGF23", "Hb")
ROOT = Path(__file__).resolve().parent.parent
REPRODUCTION_RESULTS_DIR = ROOT / "reprodcution results"


class MultimodalDataset(Dataset[tuple[Tensor, Tensor, str, Tensor]]):
    def __init__(
        self,
        examples: list[dict[str, Any]],
        marker_mean: Tensor,
        marker_std: Tensor,
        image_size: int,
    ) -> None:
        self.examples = examples
        self.marker_mean = marker_mean
        self.marker_std = marker_std
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, str, Tensor]:
        example = self.examples[index]
        encoded_image = example["image"]
        image_bytes = base64.b64decode(encoded_image, validate=True)
        with Image.open(io.BytesIO(image_bytes)) as source_image:
            image = source_image.convert("RGB").resize(
                (self.image_size, self.image_size),
                Image.Resampling.BILINEAR,
            )
            pixels = np.asarray(image, dtype=np.float32) / 255.0
        image_tensor = torch.from_numpy(pixels.transpose(2, 0, 1).copy())

        marker_values = torch.tensor(
            [float(example["blood_markers"][name]) for name in MARKER_NAMES],
            dtype=torch.float32,
        )
        marker_tensor = (marker_values - self.marker_mean) / self.marker_std
        label = torch.tensor(example["agree_type"], dtype=torch.long)
        return image_tensor, marker_tensor, example["clinical_letter"], label


def _load_examples(data_path: Path) -> list[dict[str, Any]]:
    data = json.loads(data_path.read_text(encoding="utf-8"))
    examples = data.get("examples")
    if not isinstance(examples, list) or not examples:
        raise ValueError(f"{data_path} must contain a non-empty 'examples' list")

    for index, example in enumerate(examples):
        if not isinstance(example, dict):
            raise ValueError(f"Example {index} must be a JSON object")
        for field in ("image", "blood_markers", "clinical_letter", "agree_type"):
            if field not in example:
                raise ValueError(f"Example {index} is missing {field!r}")

        if not isinstance(example["image"], str):
            raise ValueError(f"Example {index} image must be a base64 string")
        if not isinstance(example["clinical_letter"], str):
            raise ValueError(f"Example {index} clinical_letter must be a string")
        label = example["agree_type"]
        if type(label) is not int or label not in (0, 1, 2):
            raise ValueError(f"Example {index} agree_type must be 0, 1, or 2")

        markers = example["blood_markers"]
        if not isinstance(markers, dict):
            raise ValueError(f"Example {index} blood_markers must be an object")
        for name in MARKER_NAMES:
            if name not in markers:
                raise ValueError(f"Example {index} is missing marker {name!r}")
            try:
                value = float(markers[name])
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Example {index} marker {name!r} must be numeric"
                ) from error
            if not math.isfinite(value):
                raise ValueError(
                    f"Example {index} marker {name!r} must be finite"
                )
    return examples


def _run_epoch(
    model: MultimodalClassifier,
    loader: DataLoader,
    loss_function: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> float:
    training = optimizer is not None
    model.train(training)
    if training:
        backbone = getattr(model.text_encoder, "bert", None)
        if isinstance(backbone, nn.Module):
            backbone_parameters = tuple(backbone.parameters())
            if backbone_parameters and not any(
                parameter.requires_grad for parameter in backbone_parameters
            ):
                backbone.eval()
    total_loss = 0.0
    example_count = 0
    gradient_context = torch.enable_grad() if training else torch.no_grad()

    with gradient_context:
        for images, markers, clinical_letters, labels in loader:
            images = images.to(device)
            markers = markers.to(device)
            labels = labels.to(device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)

            logits = model(images, markers, clinical_letters)
            loss = loss_function(logits, labels)
            if optimizer is not None:
                loss.backward()
                optimizer.step()

            batch_size = labels.shape[0]
            total_loss += loss.item() * batch_size
            example_count += batch_size

    if example_count == 0:
        raise ValueError("Cannot calculate loss for an empty dataset")
    return total_loss / example_count


def _freeze_pretrained_text_backbone(
    model: MultimodalClassifier,
) -> bool:
    backbone = getattr(model.text_encoder, "bert", None)
    if not isinstance(backbone, nn.Module):
        return False
    for parameter in backbone.parameters():
        parameter.requires_grad_(False)
    return True


def train_model(
    data_path: str | Path = "data/train.json",
    checkpoint_dir: str | Path = "models/checkpoint",
    *,
    epochs: int = 5,
    batch_size: int = 4,
    test_size: float = 0.2,
    learning_rate: float = 1e-3,
    bert_learning_rate: float = 2e-5,
    bert_model_name: str = PUBMEDBERT_MODEL_NAME,
    max_text_length: int = 512,
    image_size: int = 224,
    seed: int = 42,
    device: str | None = None,
    model: MultimodalClassifier | None = None,
) -> Path:
    if epochs < 1 or batch_size < 1 or image_size < 1:
        raise ValueError("epochs, batch_size, and image_size must be positive")
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    if learning_rate <= 0 or bert_learning_rate <= 0:
        raise ValueError("learning rates must be positive")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    examples = _load_examples(Path(data_path))
    labels = np.asarray([example["agree_type"] for example in examples])
    train_indices, test_indices = train_test_split(
        np.arange(len(examples)),
        test_size=test_size,
        random_state=seed,
        stratify=labels,
    )

    marker_values = torch.tensor(
        [
            [float(example["blood_markers"][name]) for name in MARKER_NAMES]
            for example in examples
        ],
        dtype=torch.float32,
    )
    marker_mean = marker_values[train_indices].mean(dim=0)
    marker_std = marker_values[train_indices].std(dim=0, unbiased=False)
    marker_std = torch.where(marker_std > 0, marker_std, torch.ones_like(marker_std))
    dataset = MultimodalDataset(
        examples,
        marker_mean=marker_mean,
        marker_std=marker_std,
        image_size=image_size,
    )

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        Subset(dataset, train_indices.tolist()),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )
    test_loader = DataLoader(
        Subset(dataset, test_indices.tolist()),
        batch_size=batch_size,
        shuffle=False,
    )

    selected_device = torch.device(
        device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    classifier = (
        model
        if model is not None
        else MultimodalClassifier(
            bert_model_name=bert_model_name,
            max_text_length=max_text_length,
        )
    )
    bert_backbone_frozen = _freeze_pretrained_text_backbone(classifier)
    classifier.to(selected_device)
    if bert_backbone_frozen:
        print(
            "Frozen pretrained BERT backbone; training its projection "
            "and classifier."
        )

    text_parameter_ids = {
        id(parameter) for parameter in classifier.text_encoder.parameters()
    }
    other_parameters = [
        parameter
        for parameter in classifier.parameters()
        if parameter.requires_grad and id(parameter) not in text_parameter_ids
    ]
    text_parameters = [
        parameter
        for parameter in classifier.text_encoder.parameters()
        if parameter.requires_grad
    ]
    parameter_groups = []
    if other_parameters:
        parameter_groups.append(
            {"params": other_parameters, "lr": learning_rate}
        )
    if text_parameters:
        parameter_groups.append(
            {"params": text_parameters, "lr": bert_learning_rate}
        )
    if not parameter_groups:
        raise ValueError("The model has no trainable parameters")

    optimizer = torch.optim.AdamW(parameter_groups)
    loss_function = nn.CrossEntropyLoss()
    train_losses = []
    test_losses = []
    best_test_loss = math.inf
    best_epoch = 0
    best_state_dict = None

    for epoch in range(epochs):
        train_loss = _run_epoch(
            classifier,
            train_loader,
            loss_function,
            selected_device,
            optimizer,
        )
        test_loss = _run_epoch(
            classifier,
            test_loader,
            loss_function,
            selected_device,
        )
        train_losses.append(train_loss)
        test_losses.append(test_loss)
        if test_loss < best_test_loss:
            best_test_loss = test_loss
            best_epoch = epoch + 1
            best_state_dict = {
                name: value.detach().cpu().clone()
                for name, value in classifier.state_dict().items()
            }
        print(
            f"Epoch {epoch + 1}/{epochs}: "
            f"train_loss={train_loss:.4f}, test_loss={test_loss:.4f}"
        )

    if best_state_dict is None:
        raise RuntimeError("Training completed without a best model checkpoint")
    classifier.load_state_dict(best_state_dict)
    final_train_loss = _run_epoch(
        classifier, train_loader, loss_function, selected_device
    )
    final_test_loss = _run_epoch(
        classifier, test_loader, loss_function, selected_device
    )

    output_dir = Path(checkpoint_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "multimodal_classifier_final.pt"
    torch.save(
        {
            "model_state_dict": classifier.state_dict(),
            "train_losses": train_losses,
            "test_losses": test_losses,
            "best_epoch": best_epoch,
            "best_test_loss": best_test_loss,
            "final_train_loss": final_train_loss,
            "final_test_loss": final_test_loss,
            "marker_mean": marker_mean.tolist(),
            "marker_std": marker_std.tolist(),
            "config": {
                "bert_model_name": bert_model_name,
                "bert_backbone_frozen": bert_backbone_frozen,
                "max_text_length": max_text_length,
                "image_size": image_size,
                "marker_order": list(MARKER_NAMES),
                "epochs": epochs,
                "batch_size": batch_size,
                "test_size": test_size,
                "learning_rate": learning_rate,
                "bert_learning_rate": bert_learning_rate,
                "seed": seed,
            },
        },
        checkpoint_path,
    )
    for existing_checkpoint in output_dir.glob("multimodal_classifier_*.pt"):
        if existing_checkpoint != checkpoint_path:
            existing_checkpoint.unlink()
    print(
        f"Saved best checkpoint from epoch {best_epoch} to {checkpoint_path} "
        f"(train_loss={final_train_loss:.4f}, "
        f"test_loss={final_test_loss:.4f})"
    )
    return checkpoint_path


def _save_training_curve(
    train_losses: list[float],
    validation_losses: list[float],
    output_path: str | Path,
) -> None:
    if not train_losses or len(train_losses) != len(validation_losses):
        raise ValueError("Training and validation losses must have matching epochs")
    if not all(
        math.isfinite(loss)
        for loss in (*train_losses, *validation_losses)
    ):
        raise ValueError("Training and validation losses must be finite")

    width, height = 720, 440
    left, top, right, bottom = 70, 60, 30, 65
    plot_width = width - left - right
    plot_height = height - top - bottom
    minimum_loss = min(*train_losses, *validation_losses)
    maximum_loss = max(*train_losses, *validation_losses)
    if minimum_loss == maximum_loss:
        padding = max(abs(minimum_loss) * 0.05, 0.5)
        minimum_loss -= padding
        maximum_loss += padding

    def point(epoch: int, loss: float) -> tuple[int, int]:
        x = (
            left + plot_width // 2
            if len(train_losses) == 1
            else left + round(epoch * plot_width / (len(train_losses) - 1))
        )
        y = top + round(
            (maximum_loss - loss) * plot_height / (maximum_loss - minimum_loss)
        )
        return x, y

    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    draw.text((left, 20), "Training and validation loss", fill="black", font=font)
    draw.line(
        (left, top, left, top + plot_height, left + plot_width, top + plot_height),
        fill="#304050",
        width=2,
    )
    draw.text((8, top), f"{maximum_loss:.3g}", fill="black", font=font)
    draw.text(
        (8, top + plot_height - 10),
        f"{minimum_loss:.3g}",
        fill="black",
        font=font,
    )
    draw.text((left + plot_width // 2, height - 25), "Epoch", fill="black", font=font)

    for losses, color in (
        (train_losses, "#1f77b4"),
        (validation_losses, "#d62728"),
    ):
        points = [point(epoch, loss) for epoch, loss in enumerate(losses)]
        if len(points) > 1:
            draw.line(points, fill=color, width=3)
        for x, y in points:
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color)

    draw.line((left + 10, 43, left + 28, 43), fill="#1f77b4", width=3)
    draw.text((left + 34, 37), "Train", fill="black", font=font)
    draw.line((left + 100, 43, left + 118, 43), fill="#d62728", width=3)
    draw.text((left + 124, 37), "Validation", fill="black", font=font)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)
    print(f"Saved training curve: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the multimodal classifier, optionally reproducing results."
    )
    parser.add_argument("--checkpoint-dir", default="models/checkpoint")
    parser.add_argument(
        "--reproduction",
        action="store_true",
        help=(
            "Train on data/train.json, evaluate on data/test.json, and save "
            "reproduction artifacts in 'reprodcution results'."
        ),
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--bert-learning-rate", type=float, default=2e-5)
    parser.add_argument("--bert-model-name", default=PUBMEDBERT_MODEL_NAME)
    parser.add_argument("--max-text-length", type=int, default=512)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    checkpoint_dir = (
        REPRODUCTION_RESULTS_DIR if args.reproduction else args.checkpoint_dir
    )
    checkpoint_path = train_model(
        data_path=ROOT / "data" / "train.json",
        checkpoint_dir=checkpoint_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        test_size=args.test_size,
        learning_rate=args.learning_rate,
        bert_learning_rate=args.bert_learning_rate,
        bert_model_name=args.bert_model_name,
        max_text_length=args.max_text_length,
        image_size=args.image_size,
        seed=args.seed,
        device=args.device,
    )

    if args.reproduction:
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
        _save_training_curve(
            checkpoint["train_losses"],
            checkpoint["test_losses"],
            REPRODUCTION_RESULTS_DIR / "training_curve.png",
        )
        if __package__:
            from .evaluate_multimodal import evaluate_multimodal_checkpoint
        else:
            from evaluate_multimodal import evaluate_multimodal_checkpoint

        evaluate_multimodal_checkpoint(
            checkpoint_path=checkpoint_path,
            data_path=ROOT / "data" / "test.json",
            batch_size=args.batch_size,
            device=args.device,
            output_dir=REPRODUCTION_RESULTS_DIR,
        )


if __name__ == "__main__":
    main()
