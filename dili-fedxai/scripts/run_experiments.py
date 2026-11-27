#!/usr/bin/env python
"""Run the simulation replicates and write one JSON file per replicate.

Example
-------
    python scripts/run_experiments.py --replicates 10 --jobs 4
    python scripts/run_experiments.py --replicates 1 --rounds 10 --quick   # smoke test
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dilifl.experiment import ExperimentConfig  # noqa: E402
from dilifl.experiment import run_replicate  # noqa: E402
from dilifl.federated import TrainConfig  # noqa: E402


def _job(args):
    rep, cfg, outdir = args
    res = run_replicate(rep, cfg)
    path = os.path.join(outdir, f"replicate_{rep:02d}.json")
    with open(path, "w") as fh:
        json.dump(res, fh)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--replicates", type=int, default=10)
    ap.add_argument("--start", type=int, default=1, help="first replicate index (seed = 1000 + index)")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--rounds", type=int, default=80)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--mu", type=float, default=0.01, help="FedProx proximal coefficient")
    ap.add_argument("--no-loso", action="store_true")
    ap.add_argument("--no-explain", action="store_true")
    ap.add_argument("--quick", action="store_true", help="few Shapley permutations / patients")
    a = ap.parse_args()

    os.makedirs(a.outdir, exist_ok=True)
    tc = TrainConfig(rounds=a.rounds, lr=a.lr, batch_size=a.batch_size, weight_decay=a.weight_decay)
    cfg = ExperimentConfig(train=tc, fedprox_mu=a.mu, run_loso=not a.no_loso, run_explain=not a.no_explain)
    if a.quick:
        cfg = replace(cfg, shap_permutations=10, shap_explain=10, shap_background=10)

    jobs = [(r, cfg, a.outdir) for r in range(a.start, a.start + a.replicates)]
    if a.jobs > 1:
        with ProcessPoolExecutor(a.jobs) as ex:
            for p in ex.map(_job, jobs):
                print("wrote", p)
    else:
        for j in jobs:
            print("wrote", _job(j))


if __name__ == "__main__":
    main()
