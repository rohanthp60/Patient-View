import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image

from dataset.eval_dataset import _generate_clinical_letter
from episodes import measure_kidney_stats, simulate_kidney
from models.clinical_letter_nli import ClinicalLetterNLI
from models.multimodal_classifier import MultimodalClassifier
from render import render_kidney


ROOT = Path(__file__).resolve().parent
CHECKPOINT_PATH = ROOT / "models" / "checkpoint" / "multimodal_classifier_final.pt"
MARKER_NAMES = ("eGFR", "uACR", "FGF23", "Hb")
LABEL_DESCRIPTIONS = {
    0: ("Agree", "The three views are consistent."),
    1: (
        "Disagree: disease state changed",
        "The views are most consistent with measurements from different disease states.",
    ),
    2: (
        "Disagree: corrupted view",
        "At least one view may be incorrect (the training data includes image, marker, and letter corruption).",
    ),
}
NLI_LABEL_COLORS = {
    "neutral": "#6c757d",
    "entailment": "#198754",
    "contradiction": "#dc3545",
}


def _generate_episodes() -> None:
    seed = random.SystemRandom().getrandbits(64)
    episodes = simulate_kidney(
        k1=0.12,
        initial_nephrons=1000,
        episode_count=200,
        seed=seed,
    )
    st.session_state.episodes = episodes
    st.session_state.measurements = measure_kidney_stats(episodes)
    st.session_state.pop("kidney_image", None)
    st.session_state.pop("image_episode_index", None)
    st.session_state.pop("blood_markers", None)
    st.session_state.pop("markers_episode_index", None)
    st.session_state.pop("generated_letter", None)
    st.session_state.pop("letter_override", None)
    st.session_state.pop("inference", None)
    st.session_state.pop("image_corruption_percent", None)
    st.session_state.pop("image_index", None)
    st.session_state.pop("marker_index", None)
    st.session_state.corrupt_image = False
    st.session_state.previous_letter = ""
    for marker_name in MARKER_NAMES:
        st.session_state.pop(f"marker_override_text_{marker_name}", None)


@st.cache_resource
def _load_multimodal_model(checkpoint_path: str):
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    config = checkpoint["config"]
    model = MultimodalClassifier(
        bert_model_name=config["bert_model_name"],
        max_text_length=config["max_text_length"],
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    marker_mean = torch.tensor(checkpoint["marker_mean"], dtype=torch.float32)
    marker_std = torch.tensor(checkpoint["marker_std"], dtype=torch.float32)
    return model, marker_mean, marker_std, config["image_size"], device


@st.cache_resource
def _load_nli_model() -> ClinicalLetterNLI:
    return ClinicalLetterNLI()


def _prepare_inputs(
    image: Image.Image,
    markers: dict[str, float],
    clinical_letter: str,
    marker_mean: torch.Tensor,
    marker_std: torch.Tensor,
    image_size: int,
) -> tuple[torch.Tensor, torch.Tensor, str]:
    resized = image.convert("RGB").resize(
        (image_size, image_size),
        Image.Resampling.BILINEAR,
    )
    pixels = np.asarray(resized, dtype=np.float32) / 255.0
    image_tensor = torch.from_numpy(pixels.transpose(2, 0, 1).copy()).unsqueeze(0)
    marker_values = torch.tensor(
        [float(markers[name]) for name in MARKER_NAMES],
        dtype=torch.float32,
    )
    marker_tensor = ((marker_values - marker_mean) / marker_std).unsqueeze(0)
    return image_tensor, marker_tensor, clinical_letter


def _predict(
    image: Image.Image,
    markers: dict[str, float],
    clinical_letter: str,
) -> tuple[int, float]:
    model, marker_mean, marker_std, image_size, device = _load_multimodal_model(
        str(CHECKPOINT_PATH)
    )
    image_tensor, marker_tensor, letter = _prepare_inputs(
        image,
        markers,
        clinical_letter,
        marker_mean,
        marker_std,
        image_size,
    )
    with torch.inference_mode():
        probabilities = torch.softmax(
            model(
                image_tensor.to(device),
                marker_tensor.to(device),
                [letter],
            ),
            dim=1,
        )[0]
    label = int(probabilities.argmax().item())
    return label, float(probabilities[label].item())


def _active_image() -> Image.Image | None:
    image = st.session_state.get("kidney_image")
    if image is None:
        return None
    if st.session_state.get("corrupt_image", False):
        episode_index = st.session_state.image_episode_index
        corruption_percent = st.session_state.get("image_corruption_percent", 10)
        return _add_random_noise(image, corruption_percent, seed=episode_index)
    return image


def _add_random_noise(
    image: Image.Image,
    area_percent: int,
    *,
    seed: int,
) -> Image.Image:
    if not isinstance(area_percent, int) or isinstance(area_percent, bool):
        raise ValueError("area_percent must be an integer")
    if not 0 <= area_percent <= 100:
        raise ValueError("area_percent must be between 0 and 100")

    pixels = np.asarray(image.convert("L"), dtype=np.uint8).copy()
    kidney_pixels = np.flatnonzero(pixels)
    if area_percent == 0:
        return Image.fromarray(pixels)
    if not kidney_pixels.size:
        raise ValueError("cannot add noise to an image without kidney pixels")

    corruption_count = max(1, round(kidney_pixels.size * area_percent / 100))
    rng = np.random.default_rng(seed)
    selected_pixels = rng.permutation(kidney_pixels)
    selected_pixels = selected_pixels[:corruption_count]
    noise = rng.integers(0, 256, size=corruption_count, dtype=np.uint8)
    original_values = pixels.flat[selected_pixels]
    noise += noise >= original_values
    pixels.flat[selected_pixels] = noise
    return Image.fromarray(pixels)


def _active_letter() -> str:
    override = st.session_state.get("letter_override", "").strip()
    return override or st.session_state.get("generated_letter", "")


def _nli_rows(
    results: list[tuple[str, dict[str, float]]],
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Sentence": sentence,
                "Highest label": max(scores, key=scores.get).title(),
                "Contradiction": scores["contradiction"],
                "Entailment": scores["entailment"],
                "Neutral": scores["neutral"],
            }
            for sentence, scores in results
        ]
    )


def _style_nli_row(row: pd.Series) -> list[str]:
    label = str(row["Highest label"]).casefold()
    style = f"background-color: {NLI_LABEL_COLORS[label]}; color: white;"
    return [style] * len(row)


def main() -> None:
    st.set_page_config(page_title="Kidney Views", page_icon="🩺", layout="wide")
    st.title("Kidney multimodal views")
    st.caption(
        "Explore simulated kidney episodes, create three clinical views, and "
        "classify whether they agree."
    )

    if "episodes" not in st.session_state:
        with st.spinner("Generating kidney episodes..."):
            _generate_episodes()

    with st.sidebar:
        st.header("Kidney episodes")
        st.write(
            f"{len(st.session_state.episodes)} snapshots generated "
            "(episode indices 0–200)."
        )
        if st.button("Generate a new episode series"):
            with st.spinner("Generating kidney episodes..."):
                _generate_episodes()
            st.rerun()

    image_column, marker_column = st.columns(2)
    with image_column:
        st.subheader("Kidney image")
        image_index = st.number_input(
            "Image episode index",
            min_value=0,
            max_value=len(st.session_state.episodes) - 1,
            value=0,
            step=1,
            key="image_index",
        )
        if st.button("Generate kidney image"):
            st.session_state.kidney_image = render_kidney(
                st.session_state.episodes[int(image_index)],
                seed=int(image_index),
            )
            st.session_state.image_episode_index = int(image_index)
            st.session_state.pop("inference", None)
        st.checkbox(
            "Corrupt image with random noise",
            key="corrupt_image",
            on_change=lambda: st.session_state.pop("inference", None),
        )
        if st.session_state.corrupt_image:
            corruption_percent = st.slider(
                "Kidney area corrupted (%)",
                min_value=1,
                max_value=100,
                value=10,
                step=1,
                key="image_corruption_percent",
                on_change=lambda: st.session_state.pop("inference", None),
            )
        else:
            corruption_percent = 0
        selected_image = _active_image()
        if selected_image is None:
            st.info("Choose an episode index and generate an image.")
        else:
            st.caption(
                f"Displaying episode {st.session_state.image_episode_index}"
                + (
                    f" ({corruption_percent}% kidney area corrupted with noise)"
                    if st.session_state.corrupt_image
                    else ""
                )
            )
            st.image(selected_image, caption="Selected kidney image")

    with marker_column:
        st.subheader("Blood markers")
        marker_index = st.number_input(
            "Blood-marker episode index",
            min_value=0,
            max_value=len(st.session_state.episodes) - 1,
            value=0,
            step=1,
            key="marker_index",
        )
        if st.button("Record blood markers"):
            st.session_state.blood_markers = dict(
                st.session_state.measurements[int(marker_index)]
            )
            st.session_state.markers_episode_index = int(marker_index)
            st.session_state.pop("inference", None)

        markers = st.session_state.get("blood_markers")
        if markers is None:
            st.info("Choose an episode index and record its blood markers.")
        else:
            st.caption(
                f"Recorded from episode {st.session_state.markers_episode_index}"
            )
            st.dataframe(
                [{"Marker": name, "Value": value} for name, value in markers.items()],
                hide_index=True,
                width="stretch",
            )
            st.markdown("**Manually corrupt one marker**")
            edited_marker = st.selectbox("Marker to override", MARKER_NAMES)
            marker_text = st.text_input(
                f"Replacement value for {edited_marker}",
                value=str(markers[edited_marker]),
                key=f"marker_override_text_{edited_marker}",
            )
            if st.button("Apply marker override"):
                try:
                    replacement = float(marker_text)
                except ValueError:
                    st.error("Enter a numeric blood-marker value.")
                else:
                    if not math.isfinite(replacement):
                        st.error("The replacement value must be finite.")
                    else:
                        updated_markers = dict(st.session_state.blood_markers)
                        updated_markers[edited_marker] = replacement
                        st.session_state.blood_markers = updated_markers
                        st.session_state.pop("inference", None)
                        st.rerun()

    st.divider()
    st.subheader("Clinical letter")
    previous_letter = st.text_area(
        "Previous clinical letter (optional)",
        key="previous_letter",
        height=120,
    )
    letter_provider = st.radio(
        "Clinical-letter provider",
        ("Local Ollama", "Groq"),
        horizontal=True,
        key="letter_provider",
    )
    st.caption(
        "Groq uses GROQ_API_KEY from the environment or .env file. "
        "Ollama uses the configured local endpoint."
    )
    if st.button("Generate clinical letter"):
        image = _active_image()
        markers = st.session_state.get("blood_markers")
        if image is None or markers is None:
            st.error("Generate a kidney image and record blood markers first.")
        else:
            use_groq = letter_provider == "Groq"
            try:
                with st.spinner(f"Generating a clinical letter with {letter_provider}..."):
                    generated_letter = _generate_clinical_letter(
                        image,
                        markers,
                        "No patient-reported symptoms were provided for this visit.",
                        previous_letter,
                        use_groq=use_groq,
                    )
            except (RuntimeError, ValueError) as error:
                st.error(f"Clinical-letter generation failed: {error}")
            else:
                st.session_state.generated_letter = generated_letter
                st.session_state.letter_override = ""
                st.session_state.pop("inference", None)

    generated_letter = st.session_state.get("generated_letter", "")
    if generated_letter:
        st.text_area(
            "Generated clinical letter",
            value=generated_letter,
            height=130,
            disabled=True,
        )
        st.text_area(
            "Corrupt / replace the letter (optional)",
            key="letter_override",
            height=130,
            on_change=lambda: st.session_state.pop("inference", None),
            help="If non-empty, this typed text is submitted instead of the generated letter.",
        )
        active_letter = _active_letter()
        st.markdown("**Letter submitted to the model**")
        st.write(active_letter or "The submitted letter is empty.")

    st.divider()
    if st.button("Submit views for inference", type="primary"):
        image = _active_image()
        markers = st.session_state.get("blood_markers")
        letter = _active_letter()
        if image is None or markers is None or not letter.strip():
            st.error(
                "Submit requires a generated image, recorded blood markers, "
                "and a non-empty clinical letter."
            )
        else:
            with st.spinner("Running multimodal inference and sentence-level NLI..."):
                label, confidence = _predict(image, markers, letter)
                nli_results = _load_nli_model().analyze(
                    image,
                    markers,
                    letter,
                )[1]
                st.session_state.inference = {
                    "label": label,
                    "confidence": confidence,
                    "nli_results": nli_results,
                }

    inference = st.session_state.get("inference")
    if inference is not None:
        label = inference["label"]
        title, description = LABEL_DESCRIPTIONS[label]
        st.subheader(f"Predicted label {label}: {title}")
        st.write(description)
        st.metric("Model confidence", f"{inference['confidence']:.1%}")
        st.subheader("NLI scores for each clinical-letter sentence")
        if inference["nli_results"]:
            st.caption(
                "Rows are colored by the highest score: gray = neutral, "
                "green = entailment, red = contradiction."
            )
            st.dataframe(
                _nli_rows(inference["nli_results"]).style.apply(
                    _style_nli_row,
                    axis=1,
                ),
                hide_index=True,
                width="stretch",
            )
        else:
            st.info("No sentences were found in the clinical letter.")


if __name__ == "__main__":
    main()
