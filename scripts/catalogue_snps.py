"""
Build the catalogue variant sets from the two WHO 2023 catalogue sheets.

    python scripts/catalogue_snps.py

Replaces the hand-run part of scripts/notebooks/snp-json.ipynb, so a clean
clone can rebuild these without opening a notebook or renaming its output.

Reads data/sheet1.csv (the catalogue, with its two banner rows) and
data/sheet2.csv (variant -> genome coordinates), keeps only grade 1
("Assoc w R") and grade 2 ("Assoc w R - Interim") variants, and writes:

  results/essentials/who_snps.json
      {drug: {"<pos>_<ref>_<alt>": 1}}, the starting weights for every
      script. Drug names are the catalogue's own ('Rifampicin').
  results/essentials/snp_grading.json
      {"NC_000962.3": {snp: {drug: [grade, ...]}}}, the same variants with
      their grades, for reference.

A variant with no coordinates in sheet2 is dropped, as the notebook's
inner merge did. One mutation can map to several coordinate rows (an
indel written both ways); each becomes its own variant key.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd

from tbml.paths import DATA, RESULTS

KEPT_GRADES = ('1', '2')          # Assoc w R, Assoc w R - Interim


def catalogue(sheet1, sheet2):
    """Graded catalogue variants with genome coordinates, one row per variant key."""
    cat = pd.read_csv(sheet1, skiprows=2, low_memory=False)
    missing = {'variant', 'drug', 'FINAL CONFIDENCE GRADING'} - set(cat.columns)
    if missing:
        raise SystemExit(f"{sheet1} has no {sorted(missing)} column; expected the "
                         "WHO catalogue sheet with its two banner rows")
    cat['grade'] = cat['FINAL CONFIDENCE GRADING'].astype(str).str[0]
    cat = cat.loc[cat['grade'].isin(KEPT_GRADES), ['variant', 'drug', 'grade']]

    loc = pd.read_csv(sheet2)
    loc['snp'] = (loc['position'].astype(str) + '_'
                  + loc['reference_nucleotide'] + '_'
                  + loc['alternative_nucleotide'])
    return cat.merge(loc[['variant', 'snp']], on='variant', how='inner')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--sheet1', default=DATA / 'sheet1.csv')
    ap.add_argument('--sheet2', default=DATA / 'sheet2.csv')
    ap.add_argument('--results', default=RESULTS)
    args = ap.parse_args()

    graded = catalogue(args.sheet1, args.sheet2)

    weights = defaultdict(dict)
    grading = defaultdict(lambda: defaultdict(list))
    for drug, snp, grade in zip(graded['drug'], graded['snp'], graded['grade']):
        weights[drug][snp] = 1
        grading[snp][drug].append(grade)

    out = Path(args.results) / 'essentials'
    out.mkdir(parents=True, exist_ok=True)
    with open(out / 'who_snps.json', 'w') as f:
        json.dump({d: weights[d] for d in sorted(weights)}, f)
    with open(out / 'snp_grading.json', 'w') as f:
        json.dump({'NC_000962.3': {s: dict(d) for s, d in grading.items()}}, f)

    print(f"Saved {out / 'who_snps.json'}: {len(weights)} drugs, "
          f"{len({s for d in weights.values() for s in d})} distinct variants")
    for d in sorted(weights):
        print(f"  {d:<14} {len(weights[d])}")


if __name__ == '__main__':
    main()
