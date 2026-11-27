#!/usr/bin/env python
"""Export the simulated cohort of each replicate to CSV (one file per replicate).

    python scripts/generate_data.py --replicates 10 --outdir data
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dilifl.generator import cohort_summary, generate_cohort  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replicates", type=int, default=10)
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--outdir", default="data")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    for rep in range(a.start, a.start + a.replicates):
        seed = 1000 + rep
        df = generate_cohort(seed)
        df.to_csv(os.path.join(a.outdir, f"cohort_rep{rep:02d}_seed{seed}.csv"), index=False)
        s = cohort_summary(df)
        with open(os.path.join(a.outdir, f"cohort_rep{rep:02d}_summary.json"), "w") as fh:
            json.dump(s, fh, indent=2)
        print(f"rep {rep} seed {seed}: n={s['n']} DILI={100*s['dili_rate']:.1f}% severe={100*s['severe_rate']:.1f}% "
              f"median onset day={s['median_onset_day']:.0f} meeting definition by day 7={100*s['prop_meeting_definition_by_day7']:.1f}%")


if __name__ == "__main__":
    main()
