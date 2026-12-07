import random
from collections.abc import Callable

import numpy as np

from episodes import measure_kidney_stats, simulate_kidney
from llm import chat
from render import render_kidney

_MARKER_NAMES = ("eGFR", "uACR", "FGF23", "Hb")
_DAMAGE_THRESHOLD = 0.1
_VISITS_PER_TYPE = 5
_UPDATES_PER_EPISODE = 200
_INITIAL_NEPHRONS = 1000


def _maximum_disjoint_pairs(alive_fractions, agree_type: int, rng):
    order = list(range(len(alive_fractions)))
    rng.shuffle(order)
    order.sort(key=alive_fractions.__getitem__)
    pairs = []

    if agree_type in (0, 2):
        index = 0
        while index < len(order) - 1:
            first, second = order[index : index + 2]
            if (
                alive_fractions[second] - alive_fractions[first]
                < _DAMAGE_THRESHOLD
            ):
                pairs.append((first, second))
                index += 2
            else:
                index += 1
        return pairs

    left = 0
    right = (len(order) + 1) // 2
    while left < len(order) // 2 and right < len(order):
        first, second = order[left], order[right]
        if (
            alive_fractions[second] - alive_fractions[first]
            > _DAMAGE_THRESHOLD
        ):
            pairs.append((first, second))
            left += 1
            right += 1
        else:
            right += 1
    return pairs


def _order_pairs_by_mean_alive_fraction(pairs, alive_fractions):
    ordered_pairs = [
        tuple(
            sorted(
                pair,
                key=alive_fractions.__getitem__,
                reverse=True,
            )
        )
        for pair in pairs
    ]
    return sorted(
        ordered_pairs,
        key=lambda pair: (
            alive_fractions[pair[0]] + alive_fractions[pair[1]]
        )
        / 2,
        reverse=True,
    )


def _kidney_symptom_context(alive_fraction: float) -> str:
    if alive_fraction >= 0.9:
        return (
            "The simulated kidney state has near-normal remaining function; "
            "there may be no noticeable kidney-related symptoms."
        )
    if alive_fraction >= 0.6:
        return (
            "The simulated kidney state has mildly to moderately reduced "
            "function; kidney-related symptoms may be absent or subtle."
        )
    if alive_fraction >= 0.3:
        return (
            "The simulated kidney state has substantially reduced function. "
            "Possible kidney-related effects include fatigue, swelling, or "
            "urination changes, but symptoms are not guaranteed."
        )
    return (
        "The simulated kidney state has severely reduced function. Possible "
        "kidney-related effects include fatigue, swelling, appetite changes, "
        "or urination changes, but symptoms are not guaranteed."
    )


def _select_view_pairs(episodes, agree_type: int, rng):
    alive_fractions = [
        kidney.get_alive_nephrons_fraction() for kidney in episodes
    ]
    eligible_pairs = [
        (first, second)
        for first in range(len(episodes))
        for second in range(first + 1, len(episodes))
        if (
            abs(alive_fractions[first] - alive_fractions[second])
            < _DAMAGE_THRESHOLD
            if agree_type in (0, 2)
            else abs(alive_fractions[first] - alive_fractions[second])
            > _DAMAGE_THRESHOLD
        )
    ]

    rng.shuffle(eligible_pairs)
    selected_pairs = []
    selected_visits = set()
    for pair in eligible_pairs:
        if pair[0] in selected_visits or pair[1] in selected_visits:
            continue
        selected_pairs.append(pair)
        selected_visits.update(pair)
        if len(selected_pairs) == _VISITS_PER_TYPE:
            break

    if len(selected_pairs) < _VISITS_PER_TYPE:
        maximum_pairs = _maximum_disjoint_pairs(
            alive_fractions,
            agree_type,
            rng,
        )
        selected_pairs = rng.sample(
            maximum_pairs,
            min(_VISITS_PER_TYPE, len(maximum_pairs)),
        )
    return _order_pairs_by_mean_alive_fraction(
        selected_pairs,
        alive_fractions,
    )


def _generate_clinical_letter(
    image,
    markers: dict[str, float],
    patient_statement: str,
    running_clinical_letter: str,
    use_groq: bool,
) -> str:
    average_whiteness = float(np.asarray(image, dtype=np.float64).mean())
    letter = chat(
        "As the patient's doctor, write one concise paragraph of 4-5 "
        "sentences, never exceeding 5 sentences. Do not use headings, bullet points, "
        "greetings, sign-offs, or line breaks. Include only kidney-related "
        "symptoms, kidney blood markers, kidney image assessment, and "
        "kidney-related information from prior letters. Exclude all unrelated "
        "conditions, symptoms, and personal details. Distinguish reported "
        "symptoms from measurements, and do not invent findings or make "
        "unsupported diagnoses. Current blood markers are authoritative for "
        "this visit. When mentioning a current marker, reproduce its exact "
        "raw value. Prior letters are historical context only; never carry "
        "forward or substitute their marker values for current values.\n"
        f"Average kidney-image whiteness (grayscale intensity, 0-255): "
        f"{average_whiteness:.3f}\n"
        f"Current blood markers for this visit (raw values; authoritative): "
        f"{markers}\n"
        f"Patient-reported experience: {patient_statement}\n"
        f"Prior clinical letter (history): "
        f"{running_clinical_letter or 'None'}",
        system_prompt=(
            "You are a doctor writing a concise clinical letter strictly "
            "about the patient's kidney health. Include only kidney-related "
            "symptoms, findings, markers, and history; omit unrelated "
            "information even if it appears in prior letters. Use professional "
            "clinical language and describe average image whiteness as a "
            "numeric image measure, not as a kidney-function estimate. "
            "Current blood-marker values are authoritative for this visit; "
            "never replace them with values from prior letters."
        ),
        use_groq=use_groq,
    )
    return " ".join(letter.split())


def get_views(
    episodes,
    agree_type,
    *,
    rng=None,
    use_groq: bool = False,
    progress_callback: Callable[[int], None] | None = None,
):
    """Build up to five labeled image/marker/clinical-note examples."""
    if agree_type not in (0, 1, 2):
        raise ValueError(
            "agree_type must be 0 (agree), 1 (disagree), or 2 (contaminated agree)"
        )
    if len(episodes) < 2:
        return []

    rng = rng or random
    measurements = measure_kidney_stats(episodes)
    view_pairs = _select_view_pairs(episodes, agree_type, rng)
    dataset = []
    running_clinical_letter = ""

    for first_view, second_view in view_pairs:
        image_index, marker_index = rng.choice(
            ((first_view, second_view), (second_view, first_view))
        )
        image = render_kidney(episodes[image_index], seed=rng.getrandbits(64))
        markers = dict(measurements[marker_index])
        patient_alive_fraction = episodes[
            max(image_index, marker_index)
        ].get_alive_nephrons_fraction()
        patient_statement = chat(
            "In first person, briefly describe only physical sensations or "
            "symptoms related to your kidneys. Use plain everyday language "
            "in 1-2 short sentences, no more than 3. Do not mention kidney "
            "function estimates, percentages, diagnoses, medical advice, or "
            "unrelated details. Do not claim symptoms that are not supported "
            "by the kidney-state context below; if symptoms are uncertain, "
            "say you have no noticeable kidney-related symptoms.\n"
            f"Kidney-state context: "
            f"{_kidney_symptom_context(patient_alive_fraction)}",
            system_prompt=(
                "You are a patient with chronic kidney disease. Respond concisely in everyday language and discuss "
                "only plausible kidney-related physical sensations or "
                "symptoms. Do not introduce any unrelated topic or detail." \
                "Remaining alive fraction represent the proportion of functional nephrons in the kidneys, which may " \
                "affect the patient's physical sensations or symptoms. If the " \
                "remaining alive fraction is high, the patient may not notice " \
                "any kidney-related symptoms. If the remaining alive fraction " \
                "is low, the patient will get more serious symptoms. It will range from 0.0 to 100.0." \
            ),
            use_groq=use_groq,
        )

        dataset_image = image
        dataset_markers = dict(markers)
        dataset_patient_statement = patient_statement
        prompt_image = image
        prompt_markers = markers
        prompt_patient_statement = patient_statement

        if agree_type == 2:
            corrupted_view = rng.choice(
                ("image", "blood_markers", "clinical_letter")
            )
            target_view = (
                rng.choice(("image", "blood_markers"))
                if corrupted_view == "clinical_letter"
                else corrupted_view
            )

            if target_view == "image":
                corrupted_image = image.point(lambda value: 255 - value)
                if corrupted_view == "clinical_letter":
                    prompt_image = corrupted_image
                else:
                    dataset_image = corrupted_image
            elif target_view == "blood_markers":
                marker_name = rng.choice(_MARKER_NAMES)
                corrupted_markers = dict(markers)
                corrupted_markers[marker_name] = (
                    corrupted_markers[marker_name] * 2 + 1
                )
                if corrupted_view == "clinical_letter":
                    prompt_markers = corrupted_markers
                else:
                    dataset_markers = corrupted_markers
        clean_clinical_letter = _generate_clinical_letter(
            image,
            markers,
            patient_statement,
            running_clinical_letter,
            use_groq,
        )
        clinical_letter = clean_clinical_letter
        if agree_type == 2 and corrupted_view == "clinical_letter":
            clinical_letter = _generate_clinical_letter(
                prompt_image,
                prompt_markers,
                prompt_patient_statement,
                running_clinical_letter,
                use_groq,
            )

        dataset.append(
            {
                "image": dataset_image,
                "blood_markers": dataset_markers,
                "patient_statement": dataset_patient_statement,
                "clinical_letter": clinical_letter,
                "agree_type": agree_type,
            }
        )
        if progress_callback is not None:
            progress_callback(len(dataset))
        running_clinical_letter = "\n".join(
            part
            for part in (running_clinical_letter, clean_clinical_letter)
            if part
        )

    return dataset


def gen_eval_dataset(
    episodes_count: int,
    *,
    seed: int | None = None,
    use_groq: bool = False,
):
    """Generate evaluation examples from independent 200-update kidney episodes."""
    if not isinstance(episodes_count, int) or isinstance(episodes_count, bool):
        raise ValueError("episodes_count must be an integer")
    if episodes_count < 1:
        raise ValueError("episodes_count must be positive")

    rng = random.Random(seed)
    dataset = []
    for _ in range(episodes_count):
        episodes = simulate_kidney(
            k1=0.12,
            initial_nephrons=_INITIAL_NEPHRONS,
            episode_count=_UPDATES_PER_EPISODE,
            seed=rng.getrandbits(64),
        )
        for agree_type in (0,1,2):
            def report_progress(group_count: int) -> None:
                total_count = len(dataset) + group_count
                print(f"Generated {total_count} evaluation examples so far.")

            dataset.extend(
                get_views(
                    episodes,
                    agree_type,
                    rng=rng,
                    use_groq=use_groq,
                    progress_callback=report_progress,
                )
            )

    return dataset
