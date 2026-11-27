"""Simulated multi-hospital DILI cohort (Section 2.1 of the manuscript).

Five hospitals with distinct hepatotoxic drug exposure. For each patient the
generator draws host factors, drug exposures and baseline labs; DILI occurs
with a probability that rises with drug load and host susceptibility. Each DILI
case is attributed to a culprit drug that determines the injury pattern (and,
for nevirapine, antiepileptics and amoxicillin-clavulanate, a possible
hypersensitivity picture).

Timing: the generator draws the *peak* liver tests over follow-up, and the DILI
label, severity and pattern are derived from those peak values. Day-7 tests lie
on a linear rise from baseline to peak: lab(t) = base + (peak - base) * min(1, t / t_peak),
with t_peak = 7 / f and f ~ Beta(a, b) the random onset factor. The day on which
each case first meets the consensus definition is recorded (``onset_day``), as
is whether it already meets the definition at day 7 (``meets_def_day7``).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .features import ALL_FEATURES, recompute_derived
from .outcomes import dili_definition, pattern_from_peaks


@dataclass
class Site:
    id: str
    name: str
    n: int
    expo: dict  # exposure probabilities
    hiv: float
    viral: float
    alcohol: float
    female: float
    age: tuple  # (mean, sd)
    albumin_mu: float
    alt_assay: float  # laboratory ALT assay multiplier
    statin: float = 0.08


SITES = [
    Site("H1", "TB centre", 3500,
         dict(anti_tb=0.90, nevirapine=0.02, methotrexate=0.01, amox_clav=0.055,
              antiepileptic=0.03, chemotherapy=0.01, paracetamol_high=0.075, herbal=0.08),
         hiv=0.12, viral=0.07, alcohol=0.28, female=0.38, age=(40, 15), albumin_mu=3.55,
         alt_assay=1.00, statin=0.04),
    Site("H2", "Oncology", 2500,
         dict(anti_tb=0.025, nevirapine=0.015, methotrexate=0.16, amox_clav=0.10,
              antiepileptic=0.05, chemotherapy=0.81, paracetamol_high=0.11, herbal=0.13),
         hiv=0.03, viral=0.05, alcohol=0.12, female=0.55, age=(55, 13), albumin_mu=3.6,
         alt_assay=0.90, statin=0.12),
    Site("H3", "HIV/ART", 2000,
         dict(anti_tb=0.30, nevirapine=0.35, methotrexate=0.01, amox_clav=0.105,
              antiepileptic=0.04, chemotherapy=0.025, paracetamol_high=0.05, herbal=0.06),
         hiv=0.95, viral=0.12, alcohol=0.18, female=0.48, age=(38, 11), albumin_mu=3.7,
         alt_assay=1.10, statin=0.05),
    Site("H4", "General/ICU", 3000,
         dict(anti_tb=0.10, nevirapine=0.02, methotrexate=0.03, amox_clav=0.35,
              antiepileptic=0.15, chemotherapy=0.03, paracetamol_high=0.15, herbal=0.08),
         hiv=0.03, viral=0.05, alcohol=0.20, female=0.46, age=(52, 17), albumin_mu=3.8,
         alt_assay=1.00, statin=0.20),
    Site("H5", "Rheum-Neuro", 2000,
         dict(anti_tb=0.03, nevirapine=0.01, methotrexate=0.45, amox_clav=0.08,
              antiepileptic=0.39, chemotherapy=0.015, paracetamol_high=0.065, herbal=0.20),
         hiv=0.02, viral=0.04, alcohol=0.10, female=0.62, age=(47, 14), albumin_mu=4.0,
         alt_assay=0.95, statin=0.12),
]


@dataclass
class GeneratorParams:
    intercept: float = -4.95
    # drug-load coefficients (log-odds)
    w_anti_tb: float = 1.30
    w_inh_dose: float = 0.30       # per mg/kg above 5
    w_nevirapine: float = 1.45
    w_nvp_female: float = 0.30
    w_methotrexate: float = 1.05
    w_amox_clav: float = 0.95
    w_antiepileptic: float = 1.05
    w_chemotherapy: float = 0.80
    w_paracetamol: float = 0.60    # per g/day above 2
    w_herbal: float = 1.05
    w_statin: float = 0.30
    w_polypharmacy: float = 0.20   # per additional hepatotoxic drug
    # host susceptibility
    w_age: float = 0.020           # per year above 45
    w_female: float = 0.15
    w_alcohol: float = 0.70
    w_alcohol_tb: float = 0.35
    w_viral: float = 0.80
    w_hiv: float = 0.35
    w_diabetes: float = 0.25
    w_prior_liver: float = 0.50
    w_albumin: float = -0.45       # per g/dL above 3.8
    w_bmi_low: float = 0.06        # per kg/m2 below 20
    latent_sd: float = 1.20        # unexplained idiosyncratic susceptibility
    # benign adaptation (non-DILI on anti-TB therapy)
    benign_tb_rate: float = 0.18
    # onset factor f ~ Beta(a, b); t_peak = 7 / f
    onset_a: float = 2.0
    onset_b: float = 1.4
    late_onset_rate: float = 0.08   # DILI cases with almost no biochemical signal by day 7
    nonspecific_rise_rate: float = 0.08  # non-drug transaminase rises in non-DILI patients
    lab_noise_sd: float = 0.12      # log-scale measurement noise
    hypersensitivity_rate: float = 0.5
    culprit_other_weight: float = 0.35
    pattern_probs: dict = field(default_factory=lambda: {
        # P(hepatocellular, cholestatic, mixed) given the culprit
        "anti_tb": (0.86, 0.05, 0.09),
        "nevirapine": (0.55, 0.15, 0.30),
        "methotrexate": (0.72, 0.08, 0.20),
        "amox_clav": (0.18, 0.47, 0.35),
        "antiepileptic": (0.52, 0.16, 0.32),
        "chemotherapy": (0.42, 0.28, 0.30),
        "paracetamol": (0.95, 0.00, 0.05),
        "herbal": (0.74, 0.10, 0.16),
        "statin": (0.58, 0.17, 0.25),
        "other": (0.50, 0.20, 0.30),
    })
    jaundice_probs: dict = field(default_factory=lambda: {0: 0.36, 1: 0.50, 2: 0.32})


HYPERSENSITIVITY_DRUGS = {"nevirapine", "antiepileptic", "amox_clav"}
CULPRITS = ["anti_tb", "nevirapine", "methotrexate", "amox_clav", "antiepileptic",
            "chemotherapy", "paracetamol", "herbal", "statin", "other"]


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _first_day_meeting_definition(base, peak, t_peak, max_day=90):
    """First integer day t (1..max_day) at which the linear trajectory meets the definition."""
    n = base["alt"].shape[0]
    onset = np.full(n, np.nan)
    remaining = np.ones(n, dtype=bool)
    for t in range(1, max_day + 1):
        frac = np.minimum(1.0, t / t_peak)
        alt = base["alt"] + frac * (peak["alt"] - base["alt"])
        alp = base["alp"] + frac * (peak["alp"] - base["alp"])
        bil = base["bili"] + frac * (peak["bili"] - base["bili"])
        hit = remaining & dili_definition(alt, alp, bil)
        onset[hit] = t
        remaining &= ~hit
        if not remaining.any():
            break
    return onset


def generate_site(site: Site, rng: np.random.Generator, p: GeneratorParams) -> pd.DataFrame:
    n = site.n
    e = site.expo
    df = pd.DataFrame(index=np.arange(n))

    # ---- host factors -------------------------------------------------------
    df["age"] = np.clip(rng.normal(*site.age, n), 16, 90).round()
    df["sex_female"] = rng.binomial(1, site.female, n).astype(float)
    bmi_mu = 20.5 if site.id == "H1" else 23.5
    df["bmi"] = np.clip(rng.normal(bmi_mu, 4.0, n), 14, 45).round(1)
    df["alcohol_use"] = rng.binomial(1, site.alcohol * np.where(df.sex_female > 0, 0.4, 1.4)).astype(float)
    df["viral_hepatitis"] = rng.binomial(1, site.viral, n).astype(float)
    df["hiv"] = rng.binomial(1, site.hiv, n).astype(float)
    df["diabetes"] = rng.binomial(1, np.clip(0.03 + 0.003 * (df.age - 30), 0.02, 0.35)).astype(float)
    df["prior_liver_disease"] = rng.binomial(1, 0.03 + 0.25 * df.viral_hepatitis + 0.05 * df.alcohol_use).astype(float)

    # ---- drug exposure ------------------------------------------------------
    tb_p = np.clip(e["anti_tb"] + 0.15 * df.hiv * (site.id != "H3"), 0, 1)
    df["anti_tb_regimen"] = rng.binomial(1, tb_p).astype(float)
    inh_sd = 1.8 if site.id == "H3" else 1.1  # more variable isoniazid dosing (IPT) at HIV clinic
    inh = np.clip(rng.normal(5.3, inh_sd, n), 3.0, 12.0)
    df["isoniazid_mg_kg"] = np.where(df.anti_tb_regimen > 0, inh, 0.0).round(1)
    # nevirapine is given to people living with HIV; keep the site-level exposure rate
    nvp_p = np.clip(df.hiv * e["nevirapine"] / max(site.hiv, e["nevirapine"]), 0, 1)
    df["nevirapine"] = rng.binomial(1, nvp_p).astype(float)
    df["methotrexate"] = rng.binomial(1, e["methotrexate"], n).astype(float)
    df["amox_clav"] = rng.binomial(1, e["amox_clav"], n).astype(float)
    df["antiepileptic"] = rng.binomial(1, e["antiepileptic"], n).astype(float)
    df["chemotherapy"] = rng.binomial(1, e["chemotherapy"], n).astype(float)
    high = rng.random(n) < e["paracetamol_high"]
    some = (~high) & (rng.random(n) < 0.40)
    df["paracetamol_g_day"] = np.where(high, rng.uniform(4.0, 8.0, n),
                                       np.where(some, rng.uniform(0.5, 3.0, n), 0.0)).round(1)
    df["herbal_supplement"] = rng.binomial(1, e["herbal"], n).astype(float)
    df["statin"] = rng.binomial(1, np.clip(site.statin * (1 + 0.03 * (df.age - 45)), 0, 0.6)).astype(float)
    recompute_derived(df)

    # ---- true baseline labs (x ULN) -----------------------------------------
    base_alt = np.clip(np.exp(rng.normal(np.log(0.55), 0.30, n)) * (1 + 0.9 * df.viral_hepatitis + 0.3 * df.alcohol_use + 0.3 * df.prior_liver_disease), 0.15, 2.5)
    base_alp = np.clip(np.exp(rng.normal(np.log(0.65), 0.25, n)) * (1 + 0.25 * df.prior_liver_disease + 0.15 * (site.id == "H2")), 0.2, 1.6)
    base_bil = np.clip(np.exp(rng.normal(np.log(0.55), 0.30, n)) * (1 + 0.4 * df.prior_liver_disease), 0.15, 1.8)
    df["albumin"] = np.clip(rng.normal(site.albumin_mu, 0.45, n) - 0.3 * df.prior_liver_disease, 1.8, 5.2).round(2)
    df["platelets"] = np.clip(rng.normal(255, 70, n) - 70 * df.prior_liver_disease, 30, 600).round()

    # ---- DILI occurrence ----------------------------------------------------
    contrib = {
        "anti_tb": df.anti_tb_regimen * (p.w_anti_tb + p.w_inh_dose * (df.isoniazid_mg_kg - 5.0)),
        "nevirapine": df.nevirapine * (p.w_nevirapine + p.w_nvp_female * df.sex_female),
        "methotrexate": df.methotrexate * p.w_methotrexate,
        "amox_clav": df.amox_clav * p.w_amox_clav,
        "antiepileptic": df.antiepileptic * p.w_antiepileptic,
        "chemotherapy": df.chemotherapy * p.w_chemotherapy,
        "paracetamol": p.w_paracetamol * np.maximum(df.paracetamol_g_day - 2.0, 0.0),
        "herbal": df.herbal_supplement * p.w_herbal,
        "statin": df.statin * p.w_statin,
    }
    drug_load = sum(contrib.values())
    host = (p.w_age * (df.age - 45) + p.w_female * df.sex_female + p.w_alcohol * df.alcohol_use
            + p.w_alcohol_tb * df.alcohol_use * df.anti_tb_regimen + p.w_viral * df.viral_hepatitis
            + p.w_hiv * df.hiv + p.w_diabetes * df.diabetes + p.w_prior_liver * df.prior_liver_disease
            + p.w_albumin * (df.albumin - 3.8) + p.w_bmi_low * np.maximum(20 - df.bmi, 0)
            + p.w_polypharmacy * np.maximum(df.n_hepatotoxic_drugs - 1, 0))
    logit = p.intercept + drug_load + host + rng.normal(0, p.latent_sd, n)
    p_dili = _sigmoid(logit)
    dili = rng.random(n) < p_dili

    # ---- culprit attribution ------------------------------------------------
    W = np.column_stack([np.clip(contrib[c].to_numpy(), 0, None) for c in CULPRITS[:-1]]
                        + [np.full(n, p.culprit_other_weight)])
    W = W / W.sum(1, keepdims=True)
    cum = W.cumsum(1)
    u = rng.random(n)[:, None]
    culprit_idx = (u > cum).sum(1)
    culprit = np.array(CULPRITS)[culprit_idx]

    # ---- peak liver tests ---------------------------------------------------
    intended = np.zeros(n, dtype=int)
    for c in CULPRITS:
        m = culprit == c
        intended[m] = rng.choice(3, size=m.sum(), p=p.pattern_probs[c])
    intensity = np.exp(rng.normal(0, 0.45, n))
    peak_alt = base_alt * np.exp(rng.normal(0.05, 0.08, n))
    peak_alp = base_alp * np.exp(rng.normal(0.03, 0.06, n))
    peak_bil = base_bil * np.exp(rng.normal(0.02, 0.10, n))

    d = dili
    hc, ch, mx = d & (intended == 0), d & (intended == 1), d & (intended == 2)
    # hepatocellular: ALT >= 5x, R >= 5
    a = 5.0 * np.exp(rng.exponential(0.65, n)) * intensity
    r = rng.uniform(5.5, 20.0, n)
    peak_alt[hc] = np.maximum(a[hc], 5.0)
    peak_alp[hc] = np.maximum(peak_alt[hc] / r[hc], base_alp[hc])
    # cholestatic: ALP >= 2x, R <= 2
    alp_c = 2.0 * np.exp(rng.exponential(0.40, n)) * np.sqrt(intensity)
    r = rng.uniform(0.3, 1.8, n)
    peak_alp[ch] = np.maximum(alp_c[ch], 2.0)
    peak_alt[ch] = np.maximum(r[ch] * peak_alp[ch], base_alt[ch])
    # mixed: ALP >= 2x, 2 < R < 5
    alp_m = 2.0 * np.exp(rng.exponential(0.30, n)) * np.sqrt(intensity)
    r = rng.uniform(2.3, 4.7, n)
    peak_alp[mx] = np.maximum(alp_m[mx], 2.0)
    peak_alt[mx] = r[mx] * peak_alp[mx]

    jp = np.vectorize(p.jaundice_probs.get)(intended)
    jaund = d & (rng.random(n) < np.clip(jp * np.clip(intensity, 0.5, 2.0) * (1 + 0.01 * (df.age - 45)), 0, 0.95))
    peak_bil[jaund] = base_bil[jaund] + 2.0 * np.exp(rng.exponential(0.6, jaund.sum()))
    peak_bil[d & ~jaund] = np.minimum(peak_bil[d & ~jaund] * rng.uniform(1.0, 1.8, (d & ~jaund).sum()), 1.95)

    inr_base = np.clip(rng.normal(1.0, 0.06, n), 0.85, 1.3)
    inr_peak = inr_base.copy()
    inr_peak[jaund] += rng.exponential(0.28, jaund.sum()) * np.clip(intensity[jaund], 0.6, 2.0)
    liver_failure = jaund & (rng.random(n) < 0.04)

    # ---- outcomes (derived from peak values) --------------------------------
    meets = dili_definition(peak_alt, peak_alp, peak_bil)
    assert np.all(meets[d]), "every DILI case must meet the consensus definition at peak"
    # clip non-DILI peaks so that they do not meet the definition
    nd = ~d
    peak_alt[nd] = np.minimum(peak_alt[nd], 2.9)
    peak_alp[nd] = np.minimum(peak_alp[nd], 1.9)
    peak_bil[nd] = np.minimum(peak_bil[nd], 1.9)

    # non-specific (non-drug) rises in non-DILI patients, below the DILI threshold
    nonspec = nd & (rng.random(n) < p.nonspecific_rise_rate)
    peak_alt[nonspec] = np.minimum(peak_alt[nonspec] * rng.uniform(1.5, 4.0, nonspec.sum()), 4.5)
    peak_alp[nonspec] = np.minimum(peak_alp[nonspec] * rng.uniform(1.0, 1.8, nonspec.sum()), 1.9)

    # benign transaminase rise (adaptation) on anti-TB therapy, below the DILI threshold
    benign = nd & (df.anti_tb_regimen.to_numpy() > 0) & (rng.random(n) < p.benign_tb_rate)
    peak_alt[benign] = rng.uniform(1.5, 4.5, benign.sum())

    hy = d & (peak_alt >= 3) & (peak_bil > 2) & (peak_alp < 2)
    severe = d & (hy | (inr_peak >= 1.5) | liver_failure)
    severity = np.where(severe, 2, np.where(d, 1, 0))
    pattern = np.where(d, pattern_from_peaks(peak_alt, peak_alp), -1)

    # ---- day-7 values -------------------------------------------------------
    f = rng.beta(p.onset_a, p.onset_b, n)
    late = rng.random(n) < p.late_onset_rate
    f[late] = rng.uniform(0.0, 0.08, late.sum())
    t_peak = 7.0 / np.clip(f, 1e-3, 1.0)
    f_eff = np.where(d, f, 1.0)  # non-DILI (incl. benign adaptation) are at their plateau by day 7
    day7_alt = base_alt + f_eff * (peak_alt - base_alt)
    day7_alp = base_alp + f_eff * (peak_alp - base_alp)
    day7_bil = base_bil + f_eff * (peak_bil - base_bil)
    base = dict(alt=base_alt, alp=base_alp, bili=base_bil)
    peak = dict(alt=peak_alt, alp=peak_alp, bili=peak_bil)
    onset_day = np.where(d, _first_day_meeting_definition(base, peak, t_peak), np.nan)
    meets_day7 = d & dili_definition(day7_alt, day7_alp, day7_bil)

    # measured values with assay-specific ALT calibration and noise
    noise = lambda: np.exp(rng.normal(0, p.lab_noise_sd, n))
    df["baseline_alt_uln"] = (base_alt * site.alt_assay * noise()).round(3)
    df["baseline_alp_uln"] = (base_alp * noise()).round(3)
    df["baseline_bilirubin"] = (base_bil * noise()).round(3)
    df["day7_alt_uln"] = (day7_alt * site.alt_assay * noise()).round(3)
    df["day7_alp_uln"] = (day7_alp * noise()).round(3)
    df["day7_bilirubin"] = (day7_bil * noise()).round(3)
    df["inr"] = np.clip(inr_base + f_eff * (inr_peak - inr_base) + rng.normal(0, 0.03, n), 0.8, 6).round(2)

    hyp = d & np.isin(culprit, list(HYPERSENSITIVITY_DRUGS)) & (rng.random(n) < p.hypersensitivity_rate)
    eos = np.exp(rng.normal(np.log(2.3), 0.45, n)) + hyp * f * rng.uniform(4, 12, n) + d * f * rng.uniform(0, 1.5, n)
    df["eosinophil_pct"] = np.clip(eos, 0, 40).round(1)
    df["nausea_anorexia"] = rng.binomial(1, np.clip(0.07 + d * f * 0.55 + benign * 0.05, 0, 1)).astype(float)
    df["ruq_pain"] = rng.binomial(1, np.clip(0.04 + d * f * (0.25 + 0.15 * (intended > 0)), 0, 1)).astype(float)
    df["rash_fever"] = rng.binomial(1, np.clip(0.02 + hyp * f * 0.70, 0, 1)).astype(float)

    df = df[ALL_FEATURES].copy()
    df["site"] = site.id
    df["dili"] = d.astype(int)
    df["severity"] = severity
    df["pattern"] = pattern
    df["culprit"] = np.where(d, culprit, "none")
    df["hypersensitivity"] = hyp.astype(int)
    df["benign_adaptation"] = benign.astype(int)
    df["onset_day"] = onset_day
    df["meets_def_day7"] = meets_day7.astype(int)
    df["peak_alt_uln"] = peak_alt
    df["peak_alp_uln"] = peak_alp
    df["peak_bilirubin"] = peak_bil
    df["peak_inr"] = inr_peak
    return df


def generate_cohort(seed: int, params: GeneratorParams | None = None, sites=None) -> pd.DataFrame:
    """Generate the full five-hospital cohort for one replicate."""
    params = params or GeneratorParams()
    sites = sites or SITES
    rng = np.random.default_rng(seed)
    frames = [generate_site(s, rng, params) for s in sites]
    return pd.concat(frames, ignore_index=True)


def cohort_summary(df: pd.DataFrame) -> dict:
    d = df[df.dili == 1]
    out = {
        "n": int(len(df)),
        "dili_rate": float(df.dili.mean()),
        "severe_rate": float((df.severity == 2).mean()),
        "pattern_share": {k: float((d.pattern == i).mean()) for i, k in enumerate(["hepatocellular", "cholestatic", "mixed"])},
        "median_onset_day": float(np.nanmedian(d.onset_day)) if len(d) else float("nan"),
        "iqr_onset_day": [float(np.nanpercentile(d.onset_day, 25)), float(np.nanpercentile(d.onset_day, 75))] if len(d) else None,
        "prop_meeting_definition_by_day7": float(d.meets_def_day7.mean()) if len(d) else float("nan"),
        "benign_rise_rate_nondili_on_tb": float(df[(df.dili == 0) & (df.anti_tb_regimen > 0)].benign_adaptation.mean()),
        "by_site": {},
    }
    for s, g in df.groupby("site"):
        out["by_site"][s] = {
            "n": int(len(g)),
            "dili_rate": float(g.dili.mean()),
            "severe_rate": float((g.severity == 2).mean()),
        }
    return out
