from copy import deepcopy

from organ import Kidney


def simulate_kidney(k1, initial_nephrons, episode_count, seed=None):
    kidney = Kidney(k1, initial_nephrons, seed=seed)
    episodes = [deepcopy(kidney)]
    for _ in range(episode_count):
        kidney.update()
        episodes.append(deepcopy(kidney))
    return episodes


def measure_kidney_stats(kidney_states: list[Kidney]) -> list[dict[str, float]]:
    measurement_cv = {
        "eGFR": 0.05,
        "uACR": 0.01875,
        "FGF23": 0.10,
        "Hb": 0.0025,
    }
    precision = {
        "eGFR": 0,
        "uACR": 0,
        "FGF23": 1,
        "Hb": 1,
    }

    measurements = []
    for current_index, current_kidney in enumerate(kidney_states):
        fgf23_index = max(0, current_index - round(current_kidney.p.fgf23_tau))
        hb_index = max(0, current_index - round(current_kidney.p.hb_tau))
        markers = {
            "eGFR": current_kidney.get_egfr(),
            "uACR": current_kidney.get_uacr(),
            "FGF23": kidney_states[fgf23_index].get_fgf23(),
            "Hb": kidney_states[hb_index].get_hemoglobin(),
        }

        episode_measurements = {}
        for marker, value in markers.items():
            error = current_kidney.rng.gauss(0, value * measurement_cv[marker])
            episode_measurements[marker] = round(
                max(0, value + error), precision[marker]
            )
        measurements.append(episode_measurements)
    return measurements


