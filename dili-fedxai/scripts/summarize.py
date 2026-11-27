#!/usr/bin/env python
"""Aggregate replicate JSON files into the manuscript tables, with paired t-tests
and Holm-Bonferroni correction across all reported comparisons.

    python scripts/summarize.py --indir results
Writes results/summary.md and results/summary.json.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dilifl.stats import holm, mean_sd, paired_t  # noqa: E402

MODELS = [("local", "Local MLPs"), ("fedavg_logistic", "FedAvg logistic"), ("fedprox", "FedProx MLP"),
          ("personalised", "Personalised heads"), ("proposed", "Proposed: FedAvg MLP + federated calibration"),
          ("centralised_mlp", "Centralised MLP †"), ("centralised_gbdt", "Centralised GBDT †")]
METRICS = [("auroc", "AUROC"), ("auprc", "AUPRC"), ("sens_at_90spec", "Sens. at 90% spec."),
           ("severe_auroc", "Severe AUROC"), ("severity_f1", "Severity F1"), ("pattern_f1", "Pattern F1"),
           ("ece", "ECE"), ("brier", "Brier")]


def fmt(x):
    m, s = mean_sd(x)
    return f"{m:.2f} ± {s:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--indir", default="results")
    a = ap.parse_args()
    reps = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(a.indir, "replicate_*.json")))]
    if not reps:
        sys.exit("no replicate_*.json files found")
    R = len(reps)
    sites = reps[0]["sites"]
    det = lambda m, k: [r["detection"][m][k] for r in reps]
    md, js, tests = [], {"n_replicates": R}, []

    # ---- cohort ------------------------------------------------------------
    c = [r["cohort"] for r in reps]
    md.append(f"# Results summary ({R} replicates; mean ± SD)\n")
    md.append("## Cohort\n")
    md.append(f"- DILI: {fmt([100*x['dili_rate'] for x in c])} %; severe DILI: {fmt([100*x['severe_rate'] for x in c])} %")
    md.append(f"- Median simulated onset day (first day meeting the definition): {fmt([x['median_onset_day'] for x in c])}")
    md.append(f"- DILI cases already meeting the definition at or before day 7: {fmt([100*x['prop_meeting_definition_by_day7'] for x in c])} %")
    md.append(f"- Benign rises among non-DILI patients on anti-TB therapy: {fmt([100*x['benign_rise_rate_nondili_on_tb'] for x in c])} %")
    md.append("- DILI incidence by site: " + ", ".join(f"{s} {fmt([100*x['by_site'][s]['dili_rate'] for x in c])}" for s in sites))
    md.append("")

    # ---- Table 1 -----------------------------------------------------------
    md.append("## Table 1. Early detection, pooled test set (%)\n")
    md.append("| Model | " + " | ".join(n for _, n in METRICS) + " |")
    md.append("|---" * (len(METRICS) + 1) + "|")
    js["table1"] = {}
    for m, name in MODELS:
        md.append(f"| {name} | " + " | ".join(fmt(det(m, k)) for k, _ in METRICS) + " |")
        js["table1"][m] = {k: mean_sd(det(m, k)) for k, _ in METRICS}
    T = [r["proposed_T"] for r in reps]
    md.append(f"\nFederated temperature T* range: {min(T):.2f}–{max(T):.2f}. "
              f"ECE before/after federated temperature scaling: {fmt(det('fedavg_uncalibrated','ece'))} → {fmt(det('proposed','ece'))}\n")

    def add(label, a_, b_):
        t = paired_t(a_, b_)
        tests.append({"comparison": label, **t, "mean_a": mean_sd(a_)[0], "mean_b": mean_sd(b_)[0]})

    for k in ["auroc", "auprc", "pattern_f1", "ece"]:
        add(f"Detection {k}: proposed vs local", det("proposed", k), det("local", k))
    for k in ["auroc", "pattern_f1"]:
        add(f"Detection {k}: proposed vs FedProx", det("proposed", k), det("fedprox", k))
    for k in ["auroc", "severity_f1"]:
        add(f"Detection {k}: personalised vs proposed", det("personalised", k), det("proposed", k))
    for k in ["auroc", "pattern_f1"]:
        add(f"Detection {k}: centralised MLP vs proposed", det("centralised_mlp", k), det("proposed", k))
    add("ECE: calibrated vs uncalibrated FedAvg", det("proposed", "ece"), det("fedavg_uncalibrated", "ece"))

    # ---- per-site gains ------------------------------------------------------
    md.append("## Per-hospital test performance (proposed vs local)\n")
    md.append("| Hospital | Local AUROC | Federated AUROC | Local pattern F1 | Federated pattern F1 |")
    md.append("|---|---|---|---|---|")
    js["by_site"] = {}
    for i, s in enumerate(sites):
        g = lambda m, k: [r["detection_by_site"][m][i][k] for r in reps]
        md.append(f"| {s} | {fmt(g('local','auroc'))} | {fmt(g('proposed','auroc'))} | {fmt(g('local','pattern_f1'))} | {fmt(g('proposed','pattern_f1'))} |")
        js["by_site"][s] = {m: {k: mean_sd(g(m, k)) for k in ("auroc", "pattern_f1")} for m in ("local", "proposed")}
        add(f"{s} pattern_f1: proposed vs local", g("proposed", "pattern_f1"), g("local", "pattern_f1"))
        add(f"{s} auroc: proposed vs local", g("proposed", "auroc"), g("local", "auroc"))
    md.append("")

    # ---- Table 2 -----------------------------------------------------------
    if "loso" in reps[0]:
        md.append("## Table 2. Leave-one-hospital-out (%)\n")
        md.append("| Held-out | Single-hospital AUROC | Federated AUROC | Own local AUROC | Single-hospital pattern F1 | Federated pattern F1 | Own local pattern F1 |")
        md.append("|---|---|---|---|---|---|---|")
        L = lambda s, w, k: [r["loso"][s][w][k] for r in reps]
        js["table2"] = {}
        for s in sites:
            md.append(f"| {s} | " + " | ".join(fmt(L(s, w, k)) for k in ("auroc", "pattern_f1") for w in ("single_hospital", "federated", "own_local")) + " |")
            js["table2"][s] = {w: {k: mean_sd(L(s, w, k)) for k in ("auroc", "pattern_f1")} for w in ("single_hospital", "federated", "own_local")}
        M = lambda w, k: [np.mean([r["loso"][s][w][k] for s in sites]) for r in reps]
        md.append("| Mean | " + " | ".join(fmt(M(w, k)) for k in ("auroc", "pattern_f1") for w in ("single_hospital", "federated", "own_local")) + " |\n")
        for k in ("auroc", "pattern_f1"):
            add(f"LOSO {k}: federated vs single-hospital", M("federated", k), M("single_hospital", k))
            add(f"LOSO {k}: federated vs own local", M("federated", k), M("own_local", k))

    # ---- Table 3 -----------------------------------------------------------
    if "prescribing" in reps[0]:
        md.append("## Table 3. Prescribing-time risk (24 baseline features, %)\n")
        P = lambda m, k: [r["prescribing"][m][k] for r in reps]
        md.append("| Metric | Local MLPs | Federated MLP | Centralised MLP † |")
        md.append("|---|---|---|---|")
        js["table3"] = {}
        for k in ("auroc", "auprc", "ece", "brier"):
            md.append(f"| {k.upper()} | {fmt(P('local',k))} | {fmt(P('federated',k))} | {fmt(P('centralised_mlp',k))} |")
            js["table3"][k] = {m: mean_sd(P(m, k)) for m in ("local", "federated", "centralised_mlp")}
        md.append(f"\nTop-decile DILI rate {fmt(P('federated','top_decile_dili_rate'))} % vs base rate "
                  f"{fmt(P('federated','base_rate'))} % (lift {fmt(P('federated','top_decile_lift'))})\n")
        for k in ("auroc", "auprc", "ece"):
            add(f"Prescribing {k}: federated vs local", P("federated", k), P("local", k))
            add(f"Prescribing {k}: federated vs centralised", P("federated", k), P("centralised_mlp", k))

    # ---- explanations --------------------------------------------------------
    if "explain" in reps[0]:
        E = [r["explain"] for r in reps]
        F = E[0]["features"]
        imp = np.array([e["federated_importance"] for e in E]).mean(0)
        order = np.argsort(-imp)
        md.append("## Federated explanations\n")
        md.append("Top features by federated mean |φ| (averaged over replicates): " +
                  ", ".join(f"{F[j]} ({imp[j]:.3f})" for j in order[:10]))
        md.append(f"\n- Spearman ρ, federated vs pooled importance: {fmt([e['spearman_federated_vs_pooled'] for e in E])}")
        for s in sites:
            md.append(f"- Spearman ρ, {s} vs federated: {fmt([e['spearman_site_vs_federated'][s] for e in E])}")
        md.append(f"- Spearman ρ, φ(anti-TB) vs day-7 ALT among exposed: {fmt([e['spearman_phi_antitb_vs_day7alt'] for e in E])}")
        fa = [e["faithfulness"] for e in E]
        md.append(f"- Faithfulness: |Δp| top-5 {fmt([x['delta_top'] for x in fa])} vs random-5 {fmt([x['delta_random'] for x in fa])}")
        add("Faithfulness: top-5 vs random-5 removal", [x["delta_top"] for x in fa], [x["delta_random"] for x in fa])
        for key, label in (("counterfactual_detection", "Day-7 detection (P ≥ 0.5)"),
                           ("counterfactual_prescribing", "Prescribing (top decile)")):
            if key in E[0]:
                cf = [e[key] for e in E]
                md.append(f"\n**Counterfactuals – {label}:** {fmt([x['pct_below_threshold'] for x in cf])} % brought below threshold; "
                          f"mean risk {fmt([x['mean_risk_before'] for x in cf])} → {fmt([x['mean_risk_after'] for x in cf])}")
                acts = cf[0]["action_pct"].keys()
                md.append("  Changes used: " + ", ".join(f"{a_} {np.mean([x['action_pct'][a_] for x in cf]):.1f}%" for a_ in acts))
        js["explain"] = {"features": F, "federated_importance_mean": imp.tolist()}
        md.append("")

    # ---- statistics ----------------------------------------------------------
    adj, rej = holm([t["p"] for t in tests])
    for t, a_, r_ in zip(tests, adj, rej):
        t["p_holm"] = float(a_)
        t["significant_after_holm"] = bool(r_)
    md.append(f"## Paired t-tests over replicates (Holm–Bonferroni across {len(tests)} tests)\n")
    md.append("| Comparison | Mean A | Mean B | Diff | p (nominal) | p (Holm) | Significant |")
    md.append("|---|---|---|---|---|---|---|")
    for t in tests:
        md.append(f"| {t['comparison']} | {t['mean_a']:.2f} | {t['mean_b']:.2f} | {t['mean_diff']:+.2f} | "
                  f"{t['p']:.3g} | {t['p_holm']:.3g} | {'yes' if t['significant_after_holm'] else 'no'} |")
    js["tests"] = tests
    md.append("\nSDs and p-values describe simulation and training variability across regenerated cohorts, "
              "not uncertainty about performance in real patients.")

    with open(os.path.join(a.indir, "summary.md"), "w") as fh:
        fh.write("\n".join(md) + "\n")
    with open(os.path.join(a.indir, "summary.json"), "w") as fh:
        json.dump(js, fh, indent=2)
    print("\n".join(md))


if __name__ == "__main__":
    main()
