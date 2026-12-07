import base64
import io
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Callable
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from transformers import pipeline

import numpy as np
import torch
from PIL import Image


NLI_MODEL_NAME = "pritamdeka/PubMedBERT-MNLI-MedNLI"
BLOOD_MARKER_NAMES = ("eGFR", "uACR", "FGF23", "Hb")
BLOOD_MARKER_UNITS = {
    "eGFR": "mL/min/1.73 m^2",
    "uACR": "mg/g",
    "FGF23": "RU/mL",
    "Hb": "g/dL",
}


def _grayscale_pixels(
    image: Image.Image | np.ndarray | torch.Tensor | str | Path | bytes,
) -> np.ndarray:
    if isinstance(image, (str, Path, bytes)):
        if isinstance(image, bytes):
            image_bytes = image
        elif isinstance(image, Path):
            image_bytes = image.read_bytes()
        else:
            image_path = Path(image)
            try:
                is_file = image_path.is_file()
            except OSError:
                is_file = False
            if is_file:
                image_bytes = image_path.read_bytes()
            else:
                try:
                    image_bytes = base64.b64decode(image, validate=True)
                except ValueError as error:
                    raise ValueError(
                        "image must be an image path or base64 data"
                    ) from error
        try:
            with Image.open(io.BytesIO(image_bytes)) as opened_image:
                pixels = np.asarray(opened_image.convert("L"), dtype=np.float64)
        except (OSError, ValueError) as error:
            raise ValueError("image data could not be decoded") from error
    elif isinstance(image, Image.Image):
        pixels = np.asarray(image.convert("L"), dtype=np.float64)
    else:
        if isinstance(image, torch.Tensor):
            image = image.detach().cpu().numpy()
        pixels = np.asarray(image, dtype=np.float64)
        if pixels.ndim == 3:
            if pixels.shape[0] in (1, 3, 4) and pixels.shape[-1] not in (1, 3, 4):
                pixels = np.moveaxis(pixels, 0, -1)
            if pixels.shape[-1] == 1:
                pixels = pixels[..., 0]
            elif pixels.shape[-1] in (3, 4):
                pixels = pixels[..., :3]
                pixels = (
                    0.299 * pixels[..., 0]
                    + 0.587 * pixels[..., 1]
                    + 0.114 * pixels[..., 2]
                )
            else:
                raise ValueError("image must have one, three, or four channels")
        if pixels.ndim != 2 or not pixels.size:
            raise ValueError("image must be a non-empty 2D or 3D array")
        if not np.isfinite(pixels).all() or pixels.min() < 0 or pixels.max() > 255:
            raise ValueError("image pixel values must be finite and between 0 and 255")
        if pixels.max() <= 1:
            pixels = pixels * 255

    if not pixels.size:
        raise ValueError("image must not be empty")
    return pixels


def _marker_values(
    blood_markers: Mapping[str, float] | Sequence[float],
) -> dict[str, float] | list[float]:
    if isinstance(blood_markers, Mapping):
        values = {str(name): float(value) for name, value in blood_markers.items()}
        if not values:
            raise ValueError("blood_markers must not be empty")
        if not all(math.isfinite(value) for value in values.values()):
            raise ValueError("blood marker values must be finite numbers")
        return values

    if isinstance(blood_markers, (str, bytes)):
        raise ValueError("blood_markers must be a mapping or numeric sequence")
    try:
        values = [float(value) for value in blood_markers]
    except (TypeError, ValueError) as error:
        raise ValueError("blood_markers must contain numeric values") from error
    if not values:
        raise ValueError("blood_markers must not be empty")
    if not all(math.isfinite(value) for value in values):
        raise ValueError("blood marker values must be finite numbers")
    return values


def _sentences(text: str) -> list[str]:
    return [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", text.strip())
        if sentence.strip()
    ]


class ClinicalLetterNLI:
    """Score how strongly each blood-marker premise entails each letter sentence."""

    def __init__(
        self,
        model_name: str = NLI_MODEL_NAME,
        *,
        device: int = -1,
        use_groq: bool = False,
        nli_pipeline: Callable[..., Any] | None = None,
    ) -> None:
        self.use_groq = use_groq
        if nli_pipeline is None:
            

            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForSequenceClassification.from_pretrained(model_name)
            nli_pipeline = pipeline(
                "text-classification",
                model=model,
                tokenizer=tokenizer,
                device=device,
                top_k=None,
            )
        self.nli_pipeline = nli_pipeline

    def analyze(
        self,
        image: Image.Image | np.ndarray | torch.Tensor | str | Path | bytes,
        blood_markers: Mapping[str, float] | Sequence[float],
        clinical_letter: str,
    ) -> tuple[str, list[tuple[str, dict[str, float]]]]:
        """Return the four-sentence premise and average per-sentence NLI scores."""
        if not isinstance(clinical_letter, str) or not clinical_letter.strip():
            raise ValueError("clinical_letter must be a non-empty string")

        # Validate the image input; the generated premise intentionally uses markers only.
        _grayscale_pixels(image)
        markers = _marker_values(blood_markers)
        if isinstance(markers, list):
            if len(markers) != len(BLOOD_MARKER_NAMES):
                raise ValueError("blood_markers must contain exactly four values")
            marker_values = dict(zip(BLOOD_MARKER_NAMES, markers))
        else:
            if set(markers) != set(BLOOD_MARKER_NAMES):
                raise ValueError(
                    "blood_markers must contain eGFR, uACR, FGF23, and Hb"
                )
            marker_values = markers
        premises = [
            f"The {name} is {marker_values[name]} {BLOOD_MARKER_UNITS[name]}."
            for name in BLOOD_MARKER_NAMES
        ]
        premise = " ".join(premises)

        results = []
        for sentence in _sentences(clinical_letter):
            score_totals = {
                "contradiction": 0.0,
                "entailment": 0.0,
                "neutral": 0.0,
            }
            for marker_premise in premises:
                predictions = self.nli_pipeline(
                    marker_premise,
                    text_pair=sentence,
                )
                if (
                    isinstance(predictions, list)
                    and predictions
                    and isinstance(predictions[0], list)
                ):
                    predictions = predictions[0]
                if not isinstance(predictions, list):
                    raise RuntimeError("NLI model returned an unexpected response")
                scores = {}
                for prediction in predictions:
                    if (
                        not isinstance(prediction, dict)
                        or not isinstance(prediction.get("label"), str)
                        or "score" not in prediction
                    ):
                        raise RuntimeError("NLI model returned an unexpected response")
                    label = prediction["label"].casefold()
                    scores[label] = float(prediction["score"])
                if not set(score_totals).issubset(scores):
                    raise RuntimeError(
                        "NLI model response did not include all three class scores"
                    )
                for label in score_totals:
                    score_totals[label] += scores[label]
            results.append(
                (
                    sentence,
                    {
                        label: score / len(premises)
                        for label, score in score_totals.items()
                    },
                )
            )
        return premise, results
