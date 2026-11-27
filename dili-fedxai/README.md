# dili-fedxai

**Explainable federated learning for drug-induced liver injury (DILI) prediction: a multi-hospital simulation study**

This is the code for the manuscript *"Explainable federated learning for drug-induced liver injury prediction"*
(Manavadaria, Aloni, Srilakshmi, Lenka, Thirupathi, Williams). It contains the cohort generator, the federated
multi-task model, federated temperature scaling, all comparators, leave-one-hospital-out evaluation, the
prescribing-time model, federated Shapley explanations, actionable counterfactuals, the statistics and
the figure scripts.

> ⚠️ **Simulation only.** Every result comes from synthetic data. The explanations and counterfactuals
> recover relationships that the generator encodes. They are not clinical or causal findings. Do not use
> this code for patient care.

---

## What it does

```
             ┌───────────── 5 simulated hospitals (13,000 patients, 32 features) ─────────────┐
             │ H1 TB centre │ H2 Oncology │ H3 HIV/ART │ H4 General/ICU │ H5 Rheum-Neuro      │
             └──────┬───────┴──────┬──────┴─────┬──────┴───────┬────────┴──────┬────────────┘
       local epoch  │              │            │              │               │   (records never leave)
                    ▼              ▼            ▼              ▼               ▼
                 params         params       params         params          params
                    └──────────────┴──── FedAvg server ───────┴───────────────┘
                                   │  • weighted parameter averaging (80 rounds)
                                   │  • federated temperature  T* = argmin_T Σ_k NLL_k(T)
                                   │  • federated importance   Φ_j = Σ_k n_k Φ_j^(k) / Σ_k n_k
                                   ▼
            P(DILI), severity (none / mild-moderate / severe), pattern (HC / cholestatic / mixed)
            + per-patient Shapley values + actionable counterfactuals
```

| Manuscript section | Code |
|---|---|
| 2.1 Simulated cohort (5 sites, 32 features, culprit drugs, benign isoniazid adaptation, assay differences) | `dilifl/generator.py`, `dilifl/features.py` |
| 2.2 Outcomes (consensus DILI definition, Hy's law severity, R-ratio pattern) | `dilifl/outcomes.py` |
| 2.3 70/15/15 split, federated standardisation from per-site sums | `dilifl/data.py` |
| 2.3 Multi-task network (64-32 ReLU trunk, severity + pattern heads) | `dilifl/nn.py` (pure NumPy, Adam) |
| 2.3 FedAvg, best-round selection on federated validation loss | `dilifl/federated.py` |
| 2.3 Federated temperature scaling | `dilifl/calibration.py` |
| 2.4 Comparators: local, FedAvg logistic, FedProx, personalised heads, centralised MLP, centralised GBDT | `dilifl/federated.py`, `dilifl/experiment.py` |
| 2.4 Leave-one-site-out | `dilifl/experiment.py` |
| 2.4 Paired t-tests, Holm–Bonferroni | `dilifl/stats.py`, `scripts/summarize.py` |
| 2.5 Permutation Shapley, federated aggregation, faithfulness, counterfactuals | `dilifl/explain.py` |
| Figures 2–6 | `scripts/make_figures.py` |

## Installation

Python ≥ 3.10. No GPU or deep-learning framework is needed: the network is written in NumPy.

```bash
git clone https://github.com/<OWNER>/dili-fedxai.git
cd dili-fedxai
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q tests          # 10 unit tests (gradient check, Shapley efficiency, FedAvg, Holm, ...)
```

## Reproducing the study

```bash
# 1. all 10 replicates (seed = 1000 + replicate index); ~90 s per replicate per core
python scripts/run_experiments.py --replicates 10 --jobs 4 --outdir results

# 2. tables 1-3, explanation statistics, paired t-tests with Holm correction
python scripts/summarize.py --indir results          # -> results/summary.md, results/summary.json

# 3. figures 2-6
python scripts/make_figures.py --indir results --outdir figures

# optional: export the simulated cohorts as CSV
python scripts/generate_data.py --replicates 10 --outdir data
```

Or use `make all` (or `make quick` for a 2-replicate smoke test in about a minute).

Each `results/replicate_XX.json` holds the cohort summary, all model metrics (pooled and per site), training
curves, leave-one-site-out results, the prescribing-time results, per-patient Shapley values and the
counterfactual summaries for that replicate.

## Implementation details (values used for the reported results)

These settings fill the `[AUTHORS: value]` placeholders in Section 2.6 of the manuscript. All can be changed from the command line or in `TrainConfig` / `ExperimentConfig` / `GeneratorParams`.

| Setting | Value |
|---|---|
| Language / libraries | Python 3.13; NumPy 2.x, pandas, SciPy, scikit-learn 1.x, matplotlib |
| Network | 2 ReLU layers (64, 32) shared trunk; 3-class severity head; 3-class pattern head (DILI cases only); λ = 1 |
| Optimiser | Adam, learning rate 1 × 10⁻³, β = (0.9, 0.999), batch size 64, L2 weight decay 1 × 10⁻⁴, no dropout |
| Federated training | 80 rounds × 1 local epoch; FedAvg weighted by site training size; round with the lowest federated validation loss kept |
| FedProx | μ = 0.01 |
| Personalised heads | Trunk averaged; severity and pattern heads kept local (FedPer) |
| Temperature grid | 0.50 to 3.00, step 0.01, applied to the severity logits |
| Local / centralised models | Same network, 80 epochs, best epoch on (local / pooled) validation loss; local temperature for local models |
| GBDT reference | scikit-learn `HistGradientBoostingClassifier`, 300 iterations, max depth 4, learning rate 0.05, L2 = 1.0 |
| Shapley values | P = 100 permutations per patient; 50 background patients per site from that site's **training** data; 50 test patients per site (250 total) |
| Faithfulness | 5 most important vs 5 random features replaced with the training mean |
| Counterfactuals | Greedy, at most 2 changes; threshold 0.5 (day-7 detection) or pooled top-decile cut-off (prescribing) |
| Seeds | Replicate *r* uses seed 1000 + *r* for cohort generation, splitting, initialisation and Shapley sampling |

### Timing of onset and label overlap (Section 2.2 author note)

In `generator.py` the DILI label, severity and pattern are derived from the **peak** liver tests over
follow-up. Day-7 values lie on a linear rise from baseline to peak, `lab(t) = base + (peak − base)·min(1, t/t_peak)`,
with `t_peak = 7/f`, where `f ~ Beta(2.0, 1.4)` is the random onset factor (8% of cases are late-onset, with
`f ~ U(0, 0.08)`). For every case the generator records the first day it meets the consensus definition
(`onset_day`) and whether it already does so at day 7 (`meets_def_day7`). `scripts/summarize.py` reports the
median onset day and that proportion in its *Cohort* section, so those values can go straight into the manuscript.

## Results from this repository (10 replicates)

See `results/summary.md` for the full tables and every paired test. The headline numbers are below.

| Result | This repository | Manuscript |
|---|---|---|
| DILI / severe DILI incidence | 12.95 % / 3.64 % | 13.1 % / 3.7 % |
| Detection AUROC: local → **federated** → centralised MLP → GBDT | 94.79 → **96.36** → 96.50 → 97.59 | 95.52 → 96.88 → 97.25 → 97.72 |
| Pattern macro-F1: local → **federated** | 54.82 → **74.28** (+19.5, p < 0.001) | 59.81 → 78.37 (+18.6) |
| FedAvg vs FedProx | no difference (p ≥ 0.06) | no difference |
| Unseen hospital AUROC (federated vs single partner) | 95.85 vs 92.35 | 96.39 vs 93.25 |
| Unseen hospital pattern F1 (federated vs single partner) | 69.64 vs 47.07 | 71.55 vs 48.96 |
| Prescribing-time AUROC: local / federated / centralised | 74.96 / 76.85 / 77.23 | 73.01 / 75.72 / 75.88 |
| Top-decile DILI rate at prescribing (lift) | 44.4 % (3.4×) | 47.7 % (3.6×) |
| Median onset day; DILI meeting definition by day 7 | 7; 52.3 % | *[AUTHORS] placeholder* |
| Federated vs pooled importance (Spearman ρ) | 0.89 ± 0.04 | 0.994 |
| Faithfulness, |Δp| top-5 vs random-5 | 0.18 vs 0.04 (p < 0.001) | 0.417 vs 0.090 |
| Counterfactuals: day-7 flagged / prescribing top decile brought below threshold | 19.5 % / 96.4 % | 17.1 % / 94.4 % |
| Most common counterfactual change at prescribing | paracetamol to 2 g/day (49 %) | paracetamol (61.5 %) |
| ECE before → after federated temperature scaling | 1.29 → 1.35 (no improvement, p = 0.76) | 1.91 → 1.41 |

**Two results that do not reproduce here:** (1) federated temperature scaling selects T* = 1.08–1.25 but does
not lower the ECE, because the FedAvg model is already well calibrated in this generator; (2) federated vs
pooled importance agreement is ρ ≈ 0.89 rather than 0.994, mostly because low-importance features are ranked
noisily with 100 permutations.

Because the generator is a re-implementation from the description in the manuscript, these numbers are close
to but **not identical** to those in the manuscript tables. If the manuscript is to cite this repository,
regenerate its tables from `results/summary.md` (or tune `GeneratorParams` to the original generator), so
that paper and code agree.

## Repository layout

```
dili-fedxai/
├── dilifl/
│   ├── features.py       # 32 features (24 baseline + 8 day-7)
│   ├── generator.py      # five-hospital cohort simulator
│   ├── outcomes.py       # DILI definition, severity, R-ratio pattern
│   ├── data.py           # per-site splits, federated standardisation
│   ├── nn.py             # NumPy multi-task MLP + Adam
│   ├── federated.py      # FedAvg / FedProx / FedPer / local / centralised
│   ├── calibration.py    # federated temperature scaling, ECE
│   ├── metrics.py        # AUROC, AUPRC, sens@90%spec, F1, ECE, Brier
│   ├── explain.py        # permutation Shapley, aggregation, faithfulness, counterfactuals
│   ├── stats.py          # paired t-test, Holm–Bonferroni
│   └── experiment.py     # one full replicate
├── scripts/
│   ├── run_experiments.py
│   ├── summarize.py
│   ├── make_figures.py
│   └── generate_data.py
├── tests/test_core.py
├── results/              # replicate JSONs + summary.md (included)
├── figures/              # Figures 2-6 (included)
├── Makefile, requirements.txt, CITATION.cff, LICENSE (MIT)
└── .github/workflows/tests.yml
```

## Limitations

- The data are simulated, so the federated advantage depends on the heterogeneity built into the generator.
- Day-7 ALT, ALP and bilirubin are both inputs and parts of the outcome definition, so the day-7 detection
  results are an optimistic upper bound. The prescribing-time model has no such overlap.
- Sharing parameters gives no formal privacy guarantee. Secure aggregation and differential privacy are not implemented.
- Causality assessment (e.g. RUCAM) is not modelled.

## Citation

If you use this code, please cite the article (see `CITATION.cff`). Before publishing, add the repository URL and Zenodo DOI to the manuscript's *Code availability* statement.

## License

MIT, see `LICENSE`.
