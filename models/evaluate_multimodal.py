import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader

if __package__:
    from .multimodal_classifier import (
        PUBMEDBERT_MODEL_NAME,
        HierarchicalMultimodalClassifier,
        MultimodalClassifier,
    )
    from .train_multimodal import MultimodalDataset, _load_examples
else:
    from multimodal_classifier import (
        PUBMEDBERT_MODEL_NAME,
        HierarchicalMultimodalClassifier,
        MultimodalClassifier,
    )
    from train_multimodal import MultimodalDataset, _load_examples


LABELS = (0, 1, 2)


@dataclass(frozen=True)
class EvaluationResult:
    accuracy: float
    confusion_matrix: list[list[int]]
    example_count: int


def _calculate_metrics(
    true_labels: list[int],
    predicted_labels: list[int],
) -> EvaluationResult:
    if not true_labels:
        raise ValueError("Evaluation data must contain at least one example")
    if len(true_labels) != len(predicted_labels):
        raise ValueError("True and predicted label counts must match")

    matrix = confusion_matrix(
        true_labels,
        predicted_labels,
        labels=list(LABELS),
    )
    accuracy = float(np.mean(np.asarray(true_labels) == predicted_labels))
    return EvaluationResult(
        accuracy=accuracy,
        confusion_matrix=matrix.tolist(),
        example_count=len(true_labels),
    )


def _report(name: str, result: EvaluationResult) -> None:
    print(
        f"{name}: accuracy={result.accuracy:.4f} "
        f"({result.example_count} examples)"
    )
    print("Confusion matrix (rows=true, columns=predicted; labels=0,1,2):")
    for row in result.confusion_matrix:
        print("  " + " ".join(f"{value:5d}" for value in row))


def _save_artifacts(
    name: str,
    result: EvaluationResult,
    output_dir: str | Path,
) -> None:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    image = Image.new("RGB", (480, 370), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    matrix_x = 140
    matrix_y = 120
    cell_size = 82
    matrix_width = cell_size * len(LABELS)

    draw.text((20, 18), f"{name.title()} confusion matrix", fill="black", font=font)
    draw.text(
        (matrix_x + matrix_width // 2 - 43, 76),
        "Predicted label",
        fill="black",
        font=font,
    )
    draw.text((30, 104), "True label", fill="black", font=font)

    for column, label in enumerate(LABELS):
        draw.text(
            (matrix_x + column * cell_size + cell_size // 2 - 3, 100),
            str(label),
            fill="black",
            font=font,
        )
    for row, label in enumerate(LABELS):
        draw.text(
            (matrix_x - 25, matrix_y + row * cell_size + cell_size // 2 - 4),
            str(label),
            fill="black",
            font=font,
        )
        for column, value in enumerate(result.confusion_matrix[row]):
            left = matrix_x + column * cell_size
            top = matrix_y + row * cell_size
            draw.rectangle(
                (left, top, left + cell_size, top + cell_size),
                fill="#E8F0FE",
                outline="#304050",
                width=1,
            )
            text = str(value)
            bounds = draw.textbbox((0, 0), text, font=font)
            text_width = bounds[2] - bounds[0]
            text_height = bounds[3] - bounds[1]
            draw.text(
                (
                    left + (cell_size - text_width) // 2,
                    top + (cell_size - text_height) // 2,
                ),
                text,
                fill="black",
                font=font,
            )

    matrix_path = output_path / f"{name}_confusion_matrix.png"
    image.save(matrix_path)
    print(f"Saved confusion matrix: {matrix_path}")


def _evaluate_checkpoint(
    *,
    checkpoint_path: str | Path,
    data_path: str | Path,
    batch_size: int,
    device: str | None,
    output_dir: str | Path,
    artifact_name: str,
    hierarchical: bool,
) -> EvaluationResult:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    selected_device = torch.device(
        device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    config = checkpoint["config"]
    if hierarchical:
        model = HierarchicalMultimodalClassifier(
            bert_model_name=config.get(
                "bert_model_name", PUBMEDBERT_MODEL_NAME
            ),
            max_text_length=config.get("max_text_length", 512),
        )
    else:
        model = MultimodalClassifier(
            bert_model_name=config.get(
                "bert_model_name", PUBMEDBERT_MODEL_NAME
            ),
            max_text_length=config.get("max_text_length", 512),
        )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(selected_device)
    model.eval()

    examples = _load_examples(Path(data_path))
    dataset = MultimodalDataset(
        examples,
        marker_mean=torch.tensor(checkpoint["marker_mean"], dtype=torch.float32),
        marker_std=torch.tensor(checkpoint["marker_std"], dtype=torch.float32),
        image_size=config.get("image_size", 224),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    true_labels = []
    predicted_labels = []

    with torch.inference_mode():
        for images, markers, clinical_letters, labels in loader:
            images = images.to(selected_device)
            markers = markers.to(selected_device)
            if isinstance(model, HierarchicalMultimodalClassifier):
                predictions = model.predict(images, markers, clinical_letters)
            else:
                predictions = model(images, markers, clinical_letters).argmax(dim=1)
            true_labels.extend(labels.tolist())
            predicted_labels.extend(predictions.cpu().tolist())

    result = _calculate_metrics(true_labels, predicted_labels)
    model_name = "Hierarchical multimodal" if hierarchical else "Multimodal"
    _report(model_name, result)
    _save_artifacts(artifact_name, result, output_dir)
    return result


def evaluate_multimodal_checkpoint(
    checkpoint_path: str | Path = "models/checkpoint/multimodal_classifier_final.pt",
    data_path: str | Path = "data/test.json",
    *,
    batch_size: int = 4,
    device: str | None = None,
    output_dir: str | Path = "output",
) -> EvaluationResult:
    """Evaluate the original three-class multimodal classifier."""
    return _evaluate_checkpoint(
        checkpoint_path=checkpoint_path,
        data_path=data_path,
        batch_size=batch_size,
        device=device,
        output_dir=output_dir,
        artifact_name="multimodal",
        hierarchical=False,
    )


def evaluate_hierarchical_checkpoint(
    checkpoint_path: str | Path = (
        "models/checkpoint_hierarchical/multimodal_hierarchical_best.pt"
    ),
    data_path: str | Path = "data/test.json",
    *,
    batch_size: int = 4,
    device: str | None = None,
    output_dir: str | Path = "output",
) -> EvaluationResult:
    """Evaluate the two-stage hierarchical multimodal classifier."""
    return _evaluate_checkpoint(
        checkpoint_path=checkpoint_path,
        data_path=data_path,
        batch_size=batch_size,
        device=device,
        output_dir=output_dir,
        artifact_name="hierarchical",
        hierarchical=True,
    )


def evaluate_both_versions(
    data_path: str | Path = "data/test.json",
    *,
    multimodal_checkpoint: str | Path = (
        "models/checkpoint/multimodal_classifier_final.pt"
    ),
    hierarchical_checkpoint: str | Path = (
        "models/checkpoint_hierarchical/multimodal_hierarchical_best.pt"
    ),
    batch_size: int = 4,
    device: str | None = None,
    output_dir: str | Path = "output",
) -> dict[str, EvaluationResult]:
    """Report evaluation metrics for both saved classifier versions."""
    return {
        "multimodal": evaluate_multimodal_checkpoint(
            checkpoint_path=multimodal_checkpoint,
            data_path=data_path,
            batch_size=batch_size,
            device=device,
            output_dir=output_dir,
        ),
        "hierarchical": evaluate_hierarchical_checkpoint(
            checkpoint_path=hierarchical_checkpoint,
            data_path=data_path,
            batch_size=batch_size,
            device=device,
            output_dir=output_dir,
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate both multimodal classifier versions."
    )
    parser.add_argument("--data-path", default="data/test.json")
    parser.add_argument(
        "--multimodal-checkpoint",
        default="models/checkpoint/multimodal_classifier_final.pt",
    )
    parser.add_argument(
        "--hierarchical-checkpoint",
        default="models/checkpoint_hierarchical/multimodal_hierarchical_best.pt",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output-dir", default="output")
    args = parser.parse_args()

    evaluate_both_versions(
        data_path=args.data_path,
        multimodal_checkpoint=args.multimodal_checkpoint,
        hierarchical_checkpoint=args.hierarchical_checkpoint,
        batch_size=args.batch_size,
        device=args.device,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
