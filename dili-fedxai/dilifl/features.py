"""Feature definitions for the simulated DILI cohort (32 features).

24 pre-treatment ("baseline") features are available at prescribing time;
8 further day-7 features are added for early detection.
"""

HOST = [
    "age",
    "sex_female",
    "bmi",
    "alcohol_use",
    "viral_hepatitis",
    "hiv",
    "diabetes",
    "prior_liver_disease",
]

# Ten hepatotoxic drugs or doses
DRUGS = [
    "anti_tb_regimen",
    "isoniazid_mg_kg",
    "nevirapine",
    "methotrexate",
    "amox_clav",
    "antiepileptic",
    "chemotherapy",
    "paracetamol_g_day",
    "herbal_supplement",
    "statin",
]

DERIVED = ["n_hepatotoxic_drugs"]

BASELINE_LABS = [
    "baseline_alt_uln",
    "baseline_alp_uln",
    "baseline_bilirubin",  # x ULN
    "albumin",  # g/dL
    "platelets",  # x10^9/L
]

DAY7 = [
    "day7_alt_uln",
    "day7_alp_uln",
    "day7_bilirubin",  # x ULN
    "inr",
    "eosinophil_pct",
    "nausea_anorexia",
    "ruq_pain",
    "rash_fever",
]

BASELINE_FEATURES = HOST + DRUGS + DERIVED + BASELINE_LABS  # 24
ALL_FEATURES = BASELINE_FEATURES + DAY7  # 32

assert len(BASELINE_FEATURES) == 24
assert len(ALL_FEATURES) == 32

# Drugs/exposures that count towards n_hepatotoxic_drugs
COUNTED_EXPOSURES = [
    "anti_tb_regimen",
    "nevirapine",
    "methotrexate",
    "amox_clav",
    "antiepileptic",
    "chemotherapy",
    "herbal_supplement",
    "statin",
]
PARACETAMOL_HIGH_DOSE = 4.0  # g/day; counted as a hepatotoxic exposure above this

SEVERITY_NAMES = ["none", "mild-moderate", "severe"]
PATTERN_NAMES = ["hepatocellular", "cholestatic", "mixed"]


def recompute_derived(df):
    """Recompute n_hepatotoxic_drugs after any change to drug columns (in place)."""
    n = df[COUNTED_EXPOSURES].gt(0).sum(axis=1)
    n = n + (df["paracetamol_g_day"] > PARACETAMOL_HIGH_DOSE).astype(int)
    df["n_hepatotoxic_drugs"] = n.astype(float)
    return df
