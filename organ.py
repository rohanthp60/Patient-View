import random
from dataclasses import dataclass


@dataclass
class MarkerParams:
    """Every number here is an assumption or a hand-fit, not a validated value.
    Noise terms here model biological variation; measurement error is applied
    separately by the episode measurement function."""
    # eGFR (mL/min/1.73 m^2)
    gfr_normal: float = 100.0
    gfr_bio_sigma: float = 0.05      # day-to-day true-GFR variation (log scale)
    # uACR (mg/g)
    uacr_base: float = 6.0           # healthy level
    uacr_leak_gain: float = 500.0    # scales leak -> uACR
    uacr_bio_sigma: float = 0.05     # within-person albumin excretion varies a lot (log)
    # FGF-23 (RU/mL, C-terminal-like)
    fgf23_base: float = 45.0
    fgf23_exponent: float = 1.6      # FGF23 = base * gfr_fraction ** -exponent
    fgf23_tau: float = 5.0           # measurement lookback, in update steps
    fgf23_bio_sigma: float = 0.15
    # Hemoglobin (g/dL)
    hb_base: float = 14.0
    hb_max_drop: float = 3.5
    hb_onset_alive: float = 0.4      # alive fraction below which EPO capacity falls
    hb_shape: float = 1.5
    hb_tau: float = 30.0             # measurement lookback, in update steps
    hb_patient_sd: float = 0.3       # fixed person-to-person offset
    hb_bio_sd: float = 0.05          # within-person variation


class Nephron:
    def __init__(self, k1):
        self.integrity = 1.0
        self.working = 1.0           # single-nephron filtration (hyperfiltration factor)
        self.k1 = k1

    def is_alive(self):
        return self.integrity > 0

    def get_size_scale(self):
        return max(self.working ** 0.8, 0.85)

    def albumin_leak(self):
        """Damaged but alive glomeruli leak albumin; a hyperfiltering one leaks more.
        Dead nephrons contribute nothing."""
        if not self.is_alive():
            return 0.0
        return (1.0 - self.integrity) ** 2 * self.working

    def update(self, alive_nephrons_fraction, rng):
        if self.integrity <= 0:
            return
        self.integrity = max(0.0, self.integrity - self.k1 * self.working * 0.01)
        self.working = min(1.5, 1 / max(alive_nephrons_fraction, 0.0001))

        prob_die = (1 - self.integrity) ** 2
        if rng.random() < prob_die:
            self.integrity = 0
            self.working = 0


class Kidney:
    def __init__(self, k1, initial_nephrons=10000, params=None, seed=None):
        self.nephrons_count = initial_nephrons
        self.k1 = k1
        self.p = params or MarkerParams()
        self.rng = random.Random(seed)
        self.nephrons = [Nephron(k1) for _ in range(initial_nephrons)]

        # fixed trait of this patient
        self.hb_patient_offset = self.rng.gauss(0, self.p.hb_patient_sd)
    
    def update_k1(self, new_k1):
        self.k1 = new_k1
        for n in self.nephrons:
            n.k1 = new_k1

    # ---------- structure ----------
    def get_size_scale(self):
        return (sum(n.get_size_scale() for n in self.nephrons) / self.nephrons_count
                if self.nephrons_count > 0 else 0)

    def get_alive_nephrons_count(self):
        return sum(n.is_alive() for n in self.nephrons)

    def get_alive_nephrons_fraction(self):
        return (self.get_alive_nephrons_count() / self.nephrons_count
                if self.nephrons_count > 0 else 0)

    def _stats(self):
        """One pass: (alive_fraction, gfr_fraction, mean_leak), all noise-free."""
        alive = gfr = leak = 0.0
        for n in self.nephrons:
            if n.is_alive():
                alive += 1
                gfr += n.working
                leak += n.albumin_leak()
        N = self.nephrons_count
        return alive / N, gfr / N, leak / N

    # ---------- dynamics ----------
    def update(self):
        fraction = self.get_alive_nephrons_fraction()   # once per step, not per nephron
        for n in self.nephrons:
            n.update(fraction, self.rng)

    def _fgf23_target(self, gfr_fraction):
        return self.p.fgf23_base * max(gfr_fraction, 0.02) ** (-self.p.fgf23_exponent)

    def _hb_target(self, alive_fraction):
        # EPO comes from kidney tissue, so Hb follows alive fraction, not hyperfiltered GFR
        p = self.p
        x = min(1.0, max(0.0, (p.hb_onset_alive - alive_fraction) / p.hb_onset_alive))
        return p.hb_base - p.hb_max_drop * x ** p.hb_shape

    # ---------- marker getters (noisy=False gives the value for this kidney state) ----------
    def get_egfr(self, noisy=True):
        _, gfr_f, _ = self._stats()
        v = self.p.gfr_normal * gfr_f
        return v * self.rng.lognormvariate(0, self.p.gfr_bio_sigma) if noisy else v

    def get_uacr(self, noisy=True):
        _, _, mean_leak = self._stats()
        v = self.p.uacr_base * (1 + self.p.uacr_leak_gain * mean_leak)
        return v * self.rng.lognormvariate(0, self.p.uacr_bio_sigma) if noisy else v

    def get_fgf23(self, noisy=True):
        _, gfr_f, _ = self._stats()
        v = self._fgf23_target(gfr_f)
        return v * self.rng.lognormvariate(0, self.p.fgf23_bio_sigma) if noisy else v

    def get_hemoglobin(self, noisy=True):
        alive_f, _, _ = self._stats()
        v = self._hb_target(alive_f) + self.hb_patient_offset
        if noisy:
            v += self.rng.gauss(0, self.p.hb_bio_sd)
        return max(v, 0.0)

    def get_markers(self, noisy=True):
        return {"eGFR": self.get_egfr(noisy), "uACR": self.get_uacr(noisy),
                "FGF23": self.get_fgf23(noisy), "Hb": self.get_hemoglobin(noisy)}